"""学習ループ (Dense / MoE 共通)。

使い方:
  python -m training.train --config configs/dense_75m.yaml [--resume] [--stop-at "2026-12-06 12:50"] [key=value ...]
上書き例: train.max_steps=100 train.compile=false out_dir=workdir/runs/test

安全機構:
  - <out_dir>/STOP または $ROOT/STOP_ALL が存在するとチェックポイント保存後に終了
  - --stop-at の時刻を過ぎると保存して終了
  - GPU 温度が temp_pause 以上で一時停止、temp_abort 以上で保存して終了
  - ディスク空き容量が min_free_gb 未満なら保存せず警告して終了
  - train.stop_at_tokens に達したら保存して終了（max_steps＝LR スケジュールの計画長とは独立）
  - 勾配/損失が非有限のステップは更新をスキップ。max_bad_steps 回連続で保存して終了
  - CUDA OOM は保存して終了（重みは直前の optimizer step の状態）

トークン管理:
  - tokens: 学習済み（optimizer step に反映された）トークン数。スキップしたステップは含まない
  - tokens_ledger.json: 実際に GPU で処理したトークン数の累計（中断で失われ再計算した分・スキップ分を含む）
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import MixtureSampler, fixed_eval_batches, load_meta  # noqa: E402
from model import ModelConfig, Transformer, count_params, train_flops_per_token  # noqa: E402
from training.monitor import GpuMonitor  # noqa: E402
from training.runtime_utils import classify_slowdown, micro_sizes, spill_suspected, state_is_finite  # noqa: E402

ROOT = os.environ.get("MOE_DATA_ROOT", "workdir")

DEFAULT_TRAIN = dict(
    micro_batch=16, grad_accum=4, seq_len=1024, lr=3e-3, min_lr_ratio=0.1, warmup_steps=200,
    max_steps=2000, schedule="wsd", decay_frac=0.2, weight_decay=0.1, beta1=0.9, beta2=0.95,
    eps=1e-8, grad_clip=1.0, eval_every=250, eval_batches=8, log_every=10, ckpt_every=500,
    keep_ckpts=[], compile=False, grad_ckpt=False, seed=0, dtype="bfloat16", optimizer="adamw",
    temp_pause=86, temp_resume=78, temp_abort=92, min_free_gb=20,
    stop_at_tokens=None, max_bad_steps=3, decay_start=None, decay_steps=None, spill_warn_gb=15.0,
    slow_ratio=0.8, slow_patience=5, spill_shared_gb=0.5, winmem_interval=15.0,
)


def set_by_path(d: dict, key: str, val):
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    v = yaml.safe_load(val)
    if isinstance(v, str):
        try:
            v = float(v)  # PyYAML は "1e-3" を文字列扱いする
        except ValueError:
            pass
    d[parts[-1]] = v


def lr_at(step: int, tc: dict) -> float:
    peak, mn = tc["lr"], tc["lr"] * tc["min_lr_ratio"]
    W, T = tc["warmup_steps"], tc["max_steps"]
    if step < W:
        return peak * (step + 1) / W
    if tc["schedule"] == "cosine":
        p = (step - W) / max(1, T - W)
        return mn + 0.5 * (peak - mn) * (1 + math.cos(math.pi * min(1.0, p)))
    # WSD: 一定 -> 最後 decay_frac で (1-sqrt) 減衰
    # decay_start/decay_steps を明示した場合はその区間で減衰（一定区間の ckpt から分岐して減衰させる用途）
    if tc.get("decay_start") is not None:
        s0, D = int(tc["decay_start"]), int(tc["decay_steps"])
        if step < s0:
            return peak
        p = (step - s0) / max(1, D)
        return mn + (peak - mn) * (1 - math.sqrt(min(1.0, p)))
    D = int(T * tc["decay_frac"])
    if step < T - D:
        return peak
    p = (step - (T - D)) / max(1, D)
    return mn + (peak - mn) * (1 - math.sqrt(min(1.0, p)))


def build_optimizer(model, tc):
    if tc["optimizer"] == "muon":
        from training.muon import build_muon
        return build_muon(model, tc["lr"], tc["weight_decay"], (tc["beta1"], tc["beta2"]), tc["eps"])
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() < 2 else decay).append(p)
    groups = [{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    if tc["optimizer"] == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, lr=tc["lr"], betas=(tc["beta1"], tc["beta2"]), eps=tc["eps"])
    return torch.optim.AdamW(groups, lr=tc["lr"], betas=(tc["beta1"], tc["beta2"]), eps=tc["eps"], fused=True)


def git_commit() -> str:
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=root, stderr=subprocess.DEVNULL)
        return out.decode().strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(st):
    torch.set_rng_state(st["torch"].cpu())
    torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    for _ in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.5)


def save_ckpt(path, model, opt, step, tokens, cfg, extra):
    tmp = path + ".tmp"
    # 学習データ位置は (seed, step, micro) から決定的に再現できるので step の保存で足りる (DECISIONS D-004)
    torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step, "tokens": tokens,
                "config": cfg, "extra": extra, "rng": rng_state(), "format": "moe-llm-ckpt-v2"}, tmp)
    # Windows では読み取り中のファイルへの置換が PermissionError になる → リトライ
    for i in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(1.0)
    print(f"!! could not replace {path}; checkpoint left at {tmp}", flush=True)


@torch.no_grad()
def evaluate(model, eval_sets, dtype, meta):
    model.eval()
    res = {}
    for name, (batches, bpt) in eval_sets.items():
        tot, n = 0.0, 0
        for x, y in batches:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(x, y)
            tot += loss.item()
            n += 1
        l = tot / n
        res[name] = {"loss": l, "ppl": math.exp(min(l, 20)), "bpb": (l / math.log(2)) / bpt if bpt else None}
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-at", default=None, help="YYYY-MM-DD HH:MM (ローカル時刻) で保存して停止")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_intermixed_args()  # key=value 上書きとオプションの混在を許可

    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in a.overrides:
        k, v = ov.split("=", 1)
        set_by_path(cfg, k, v)
    tc = {**DEFAULT_TRAIN, **cfg.get("train", {})}
    cfg["train"] = tc
    out_dir = cfg.get("out_dir") or os.path.join(ROOT, "runs", cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    stop_at = dt.datetime.strptime(a.stop_at.replace("T", " "), "%Y-%m-%d %H:%M") if a.stop_at else None

    torch.manual_seed(tc["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[tc["dtype"]]

    mcfg = ModelConfig.from_dict(cfg["model"])
    mcfg.max_seq_len = max(mcfg.max_seq_len, tc["seq_len"])
    model = Transformer(mcfg).cuda()
    model.grad_checkpoint = tc["grad_ckpt"]
    pc = count_params(mcfg)
    fpt = train_flops_per_token(mcfg, tc["seq_len"])
    opt = build_optimizer(model, tc)

    # 実効バッチ（系列数）。未指定なら micro_batch * grad_accum。mb が割り切れない場合は端数マイクロバッチで合わせる
    if not tc.get("global_batch"):
        tc["global_batch"] = tc["micro_batch"] * tc["grad_accum"]
    sizes = micro_sizes(tc["global_batch"], tc["micro_batch"])
    tc["grad_accum"] = len(sizes)
    step, tokens = 0, 0
    ckpt_path = os.path.join(out_dir, "ckpt_latest.pt")
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        step, tokens = ck["step"], ck["tokens"]
        if "rng" in ck:
            set_rng_state(ck["rng"])
        ctr = ck["config"]["train"]
        old_tps = (ctr.get("global_batch") or ctr["micro_batch"] * ctr["grad_accum"]) * ctr["seq_len"]
        new_tps = tc["global_batch"] * tc["seq_len"]
        if old_tps != new_tps:
            print(f"!! tokens/step changed {old_tps} -> {new_tps} (データ順序の再現性は step 単位で保たれない)", flush=True)
        print(f"resumed from step {step} ({tokens:,} tokens)", flush=True)
        del ck
    elif cfg.get("init_from"):
        # 重みのみ初期化 (upcycling や継続学習用)。optimizer・step は新規
        ck = torch.load(cfg["init_from"], map_location="cuda", weights_only=False)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
        print(f"initialized weights from {cfg['init_from']}", flush=True)
    if tc["compile"]:
        # マイクロバッチ数の変更・端数（mb3 の 3x21+1）で形状が変わっても、動的形状化せず形状ごとに静的コンパイルする
        import torch._dynamo as _dynamo  # "import torch.x" は関数内で torch をローカル変数にしてしまう
        _dynamo.config.automatic_dynamic_shapes = False
        _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 16)
    fwd_model = torch.compile(model) if tc["compile"] else model
    # SDPA: Windows 版は flash 非搭載。実測で cuDNN が mem-efficient より 7% 速い (BENCHMARK.md)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    sdpa_ctx = sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                           set_priority=True)
    sdpa_ctx.__enter__()

    dc = cfg["data"]
    tok_dir = dc["tok_dir"]
    meta = load_meta(tok_dir)
    sampler = MixtureSampler(tok_dir, dc["mix"], "train", tc["seq_len"], seed=tc["seed"],
                             source_dirs=dc.get("source_dirs"))
    eval_sets = {}
    for name in dc.get("eval_sources", list(dc["mix"].keys())):
        sp = dc.get("eval_split", "val")
        try:
            # data.eval_tok_dir: 学習データの版と独立に評価データを固定する（c1 vs c2 の比較などで同一 eval set を使う）
            b = fixed_eval_batches(dc.get("eval_tok_dir") or dc.get("source_dirs", {}).get(name, tok_dir), name, sp, tc["seq_len"],
                                   tc["eval_batches"], tc.get("eval_batch_size") or tc["micro_batch"])
            emeta = load_meta(dc["eval_tok_dir"]) if dc.get("eval_tok_dir") else meta
            eval_sets[name] = (b, emeta.get(f"{name}.{sp}", {}).get("bytes_per_token"))
        except FileNotFoundError:
            pass

    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    run_info = {"git": git_commit(), "params": pc, "train_flops_per_token": fpt,
                "tokens_per_step": tc["global_batch"] * tc["seq_len"],
                "start": dt.datetime.now().isoformat(), "torch": torch.__version__}
    print(json.dumps(run_info, indent=1), flush=True)
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=1)
    logf = open(os.path.join(out_dir, "metrics.jsonl"), "a", encoding="utf-8")
    logf.write(json.dumps({"event": "start", "step": step, "tokens": tokens, "resume": bool(a.resume),
                           "git": run_info["git"], "time": run_info["start"]}) + "\n")
    ledger_path = os.path.join(out_dir, "tokens_ledger.json")
    ctrl_path = os.path.join(out_dir, "control.json")
    ledger = {"processed_tokens": 0, "skipped_steps": 0, "sessions": []}
    if os.path.exists(ledger_path):
        with open(ledger_path, encoding="utf-8") as f:
            ledger = json.load(f)
    ledger["sessions"].append({"start": run_info["start"], "start_step": step, "start_tokens": tokens})
    import psutil
    proc = psutil.Process()

    mon = GpuMonitor()
    from training.winmem import WinGpuMem
    wmem = WinGpuMem(interval=tc["winmem_interval"])  # 専用/共有 GPU メモリ（Windows カウンタ）
    tok_per_step = run_info["tokens_per_step"]
    is_moe = mcfg.moe is not None
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_last, tok_last = time.time(), tokens
    t_train0 = time.time()
    stop_reason = None
    start_step = step
    bad_streak = 0
    tps_hist: list[float] = []
    slow_streak = 0
    suspect_streak = 0
    loss_ema = None
    peak_run = 0.0
    data_t = 0.0          # ログ区間内のデータ取得時間
    t_prev_log = time.time()
    diag_base: dict = {}  # 速度低下の原因分類の基準（セッション初期の記録）
    psutil.cpu_percent(None)

    def checkpoint_now(tag=None):
        free = shutil.disk_usage(out_dir).free / 1e9
        if free < tc["min_free_gb"]:
            print(f"!! disk free {free:.1f}GB < {tc['min_free_gb']}GB: skip ckpt", flush=True)
            return False
        if not state_is_finite(model, opt):
            print("!! non-finite weights/optimizer state: checkpoint NOT saved (last good ckpt is kept)", flush=True)
            logf.write(json.dumps({"event": "ckpt_refused_nonfinite", "step": step}) + "\n")
            return False
        save_ckpt(ckpt_path, model, opt, step, tokens, cfg,
                  {"wall": time.time() - t_train0, "processed_tokens": ledger["processed_tokens"]})
        if tag:
            # 一時ファイルに複製してから置き換える（評価プロセスが書き込み途中の節目 ckpt を読まないように）
            dst = os.path.join(out_dir, f"ckpt_{tag}.pt")
            shutil.copyfile(ckpt_path, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        return True

    while step < tc["max_steps"]:
        # --- 安全チェック ---
        if os.path.exists(os.path.join(out_dir, "STOP")) or os.path.exists(os.path.join(ROOT, "STOP_ALL")):
            stop_reason = "stop_file"
            break
        if stop_at and dt.datetime.now() >= stop_at:
            stop_reason = "stop_at"
            break
        if tc.get("stop_at_tokens") and tokens >= float(tc["stop_at_tokens"]):
            stop_reason = "stop_at_tokens"
            break
        if tc.get("stop_after") and step - start_step >= tc["stop_after"]:
            stop_reason = "stop_after"  # 再開テスト用: このプロセスで N ステップ進んだら中断
            break
        if step % 20 == 0:
            g = mon.read()
            if g and g["temp"] >= tc["temp_abort"]:
                stop_reason = f"temp_abort {g['temp']}C"
                break
            if g and g["temp"] >= tc["temp_pause"]:
                print(f"GPU temp {g['temp']}C >= {tc['temp_pause']}: pausing", flush=True)
                while (g := mon.read()) and g["temp"] > tc["temp_resume"]:
                    time.sleep(10)

        # --- マイクロバッチの動的切り替え（<out_dir>/control.json: {"micro_batch": N}）---
        # 実効バッチ（micro_batch * grad_accum）は一定に保つので LR・optimizer への影響はない。
        # PC 使用中は小さく（VRAM に余裕）、使わない時間帯は大きく（速い）。compile は新しい形状で再コンパイルされる。
        if step % 10 == 0 and os.path.exists(ctrl_path):
            try:
                with open(ctrl_path, encoding="utf-8") as f:
                    want = int(json.load(f).get("micro_batch", tc["micro_batch"]))
            except Exception:
                want = tc["micro_batch"]
            glob_bs = tc["global_batch"]
            if want != tc["micro_batch"] and 0 < want <= glob_bs:
                sizes = micro_sizes(glob_bs, want)
                print(f"micro_batch {tc['micro_batch']} -> {want} (micro batches {sizes[0]} x {glob_bs // want}"
                      f"{' + ' + str(sizes[-1]) if len(sizes) * want != glob_bs else ''})", flush=True)
                logf.write(json.dumps({"event": "micro_batch", "step": step, "from": tc["micro_batch"], "to": want,
                                       "sizes": sizes}) + "\n")
                tc["micro_batch"], tc["grad_accum"] = want, len(sizes)
                torch.cuda.empty_cache()
                tps_hist.clear()  # 速度の基準を取り直す
                slow_streak = 0
        lr = lr_at(step, tc)
        for gr in opt.param_groups:
            gr["lr"] = lr
        loss_acc, aux_acc, z_acc = 0.0, 0.0, 0.0
        counts = None
        G = tc["global_batch"]
        try:
            for micro, nb in enumerate(sizes):
                td = time.time()
                x, y, _ = sampler.batch(step, micro, nb)
                data_t += time.time() - td
                wgt = nb / G
                with torch.autocast("cuda", dtype=dtype):
                    loss = fwd_model(x, y)
                    total = loss
                    if is_moe:
                        al, aux, z = model.aux_losses()
                        total = loss + al
                        aux_acc += aux.item() * wgt
                        z_acc += z.item() * wgt
                        c = torch.stack([m.last_counts for m in model.moe_layers()])
                        counts = c if counts is None else counts + c
                (total * wgt).backward()
                loss_acc += loss.detach() * wgt
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            stop_reason = "oom"
            break
        ledger["processed_tokens"] += tok_per_step
        loss_val = float(loss_acc)
        expert_gn = None
        if is_moe and (step + 1) % (tc["log_every"] * 10) == 0:
            expert_gn = [(m.w13.grad.float().pow(2).sum((1, 2)) + m.w2.grad.float().pow(2).sum((1, 2))).sqrt().tolist()
                         for m in model.moe_layers()]
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"]).item()
        if not (math.isfinite(loss_val) and math.isfinite(gn)):
            # 非有限: 重みを更新せずに、このバッチを飛ばす（step・tokens は進める＝データ位置は決定的に維持）
            opt.zero_grad(set_to_none=True)
            bad_streak += 1
            ledger["skipped_steps"] += 1
            print(f"!! non-finite loss/grad at step {step} (loss {loss_val}, gn {gn}); skip {bad_streak}/{tc['max_bad_steps']}",
                  flush=True)
            logf.write(json.dumps({"event": "bad_step", "step": step, "loss": loss_val, "grad_norm": gn}) + "\n")
            if bad_streak >= tc["max_bad_steps"]:
                stop_reason = "nan_loss"
                break
            step += 1  # 次のバッチへ進む（学習済みトークン tokens には数えない）
            continue
        bad_streak = 0
        if loss_ema is not None and loss_val > loss_ema + 1.0 and step > tc["warmup_steps"]:
            print(f"!! loss spike at step {step}: {loss_val:.3f} (ema {loss_ema:.3f})", flush=True)
            logf.write(json.dumps({"event": "loss_spike", "step": step, "loss": loss_val, "ema": loss_ema}) + "\n")
        loss_ema = loss_val if loss_ema is None else 0.98 * loss_ema + 0.02 * loss_val
        opt.step()
        opt.zero_grad(set_to_none=True)
        if is_moe:
            model.update_route_bias(counts)
        step += 1
        tokens += tok_per_step

        if step % tc["log_every"] == 0 or step == 1:
            torch.cuda.synchronize()
            now = time.time()
            tps = (tokens - tok_last) / (now - t_last)
            t_prev_log = t_last
            t_last, tok_last = now, tokens
            g = mon.read() or {}
            rec = {"step": step, "tokens": tokens, "processed_tokens": ledger["processed_tokens"], "loss": loss_val,
                   "lr": lr, "grad_norm": gn, "tok_s": tps,
                   "mfu_tflops": tps * fpt / 1e12, "mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "mem_alloc_gb": torch.cuda.memory_allocated() / 1e9,
                   "mem_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                   "rss_gb": proc.memory_info().rss / 1e9,
                   **({f"win_{k}_gb": round(v, 3) for k, v in wmem.latest.items() if k != "t"}
                      if wmem.latest else {}),
                   "gpu_temp": g.get("temp"), "gpu_power_w": g.get("power"), "gpu_util": g.get("util"),
                   "gpu_sm_clock": g.get("sm_clock"), "gpu_throttle": g.get("throttle"),
                   "data_frac": round(data_t / max(now - t_prev_log, 1e-6), 4),
                   "cpu_pct": psutil.cpu_percent(None),
                   "wall": now - t_train0}
            if wmem.latest:
                rec["other_vram_gb"] = round(max(0.0, wmem.latest.get("adapter_dedicated", 0)
                                                 - wmem.latest.get("proc_dedicated", 0)), 3)
            data_t, t_prev_log = 0.0, now
            if step <= start_step + 3 * tc["log_every"] or not diag_base:
                if step > start_step + tc["log_every"]:  # compile 直後の区間は除く
                    diag_base = dict(rec)
            if is_moe:
                frac = (counts.float() / counts.sum(1, keepdim=True)).cpu()
                E = frac.shape[1]
                rec.update({"aux": aux_acc, "z": z_acc,
                            "load_max": frac.max(1).values.mul(E).tolist(),  # 1.0 = 完全均等
                            "load_min": frac.min(1).values.mul(E).tolist(),
                            "router_entropy": [m.last_entropy.item() for m in model.moe_layers()]})
                if step % (tc["log_every"] * 10) == 0:
                    rec["expert_frac"] = frac.tolist()
            if expert_gn is not None:
                rec["expert_grad_norm"] = expert_gn
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            peak_run = max(peak_run, rec["mem_gb"])
            torch.cuda.reset_peak_memory_stats()  # mem_gb は直近 log 区間のピーク（区間ごとの変動を見る）
            write_json_atomic(ledger_path, {**ledger, "trained_tokens": tokens, "step": step})
            # --- 異常検知（警告のみ） ---
            # 共有 GPU メモリへの退避を直接検知: 2 回連続で閾値超え → 保存して終了（新プロセスで再開させる）
            if wmem.spilled(tc["spill_shared_gb"]):
                print(f"!! WDDM spill: process shared GPU memory {wmem.latest['proc_shared']:.2f}GB "
                      f"> {tc['spill_shared_gb']}GB", flush=True)
                stop_reason = "spill"
                if tc["micro_batch"] > 1:  # 自動で 1 段下げる（再開後の新プロセスが control.json を読む）
                    write_json_atomic(ctrl_path, {"micro_batch": tc["micro_batch"] // 2, "reason": "auto spill",
                                                  "time": dt.datetime.now().isoformat()})
            # 部分的な退避の兆候（使用率は高いが電力が半分未満, 予約が満杯近く）が 2 区間連続 → mb を 1 段下げる（プロセス内で切り替え）
            if diag_base and spill_suspected(rec, diag_base, tc.get("spill_suspect_reserved_gb", 14.5)):
                suspect_streak += 1
                if suspect_streak >= 2 and tc["micro_batch"] > 1:
                    new_mb = tc["micro_batch"] - 1
                    print(f"!! partial WDDM spill suspected (util {rec.get('gpu_util')}%, power {rec.get('gpu_power_w')}W, "
                          f"reserved {rec['mem_reserved_gb']:.1f}GB): micro_batch -> {new_mb} via control.json", flush=True)
                    logf.write(json.dumps({"event": "spill_suspected", "step": step, "tok_s": tps, "to_mb": new_mb}) + "\n")
                    write_json_atomic(ctrl_path, {"micro_batch": new_mb, "reason": "auto partial spill",
                                                  "time": dt.datetime.now().isoformat()})
                    suspect_streak = 0
            else:
                suspect_streak = 0
            if rec["mem_reserved_gb"] > tc["spill_warn_gb"]:
                print(f"!! reserved {rec['mem_reserved_gb']:.1f}GB > {tc['spill_warn_gb']}GB: WDDM 退避の恐れ", flush=True)
            if step > start_step + 2 * tc["log_every"]:
                tps_hist.append(tps)
                med = sorted(tps_hist[-50:])[len(tps_hist[-50:]) // 2]
                if len(tps_hist) >= 5 and tps < 0.6 * med:
                    cause = classify_slowdown(rec, diag_base, tc)
                    print(f"!! throughput drop {tps:,.0f} < 0.6 x median {med:,.0f}; cause: {', '.join(cause)}", flush=True)
                    logf.write(json.dumps({"event": "slow", "step": step, "tok_s": tps, "cause": cause}) + "\n")
                # WDDM 共有メモリ退避などによる持続的な速度低下: このセッション初期の速度 (先頭 10 区間の中央値) と比較し、
                # slow_patience 区間連続で slow_ratio 未満なら保存して終了 (スクリプト側が --resume で新しいプロセスとして再開)
                ref = sorted(tps_hist[:10])[len(tps_hist[:10]) // 2]
                if len(tps_hist) > 10 and tps < tc["slow_ratio"] * ref:
                    slow_streak += 1
                    cause = classify_slowdown(rec, diag_base, tc)
                    print(f"!! slow {tps:,.0f} < {tc['slow_ratio']} x session ref {ref:,.0f} ({slow_streak}/{tc['slow_patience']})"
                          f"; cause: {', '.join(cause)}", flush=True)
                    if slow_streak >= tc["slow_patience"]:
                        logf.write(json.dumps({"event": "slowdown_stop", "step": step, "tok_s": tps, "ref": ref,
                                               "cause": cause}) + "\n")
                    if slow_streak >= tc["slow_patience"]:
                        stop_reason = "slowdown"
                else:
                    slow_streak = 0
            if is_moe and step > tc["warmup_steps"] and max(rec["load_max"]) > 4.0:
                print(f"!! expert load imbalance: max load {max(rec['load_max']):.2f} x uniform", flush=True)
            if stop_reason in ("slowdown", "spill"):
                break
            extra = f" aux {aux_acc:.3f} maxload {max(rec['load_max']):.2f}" if is_moe else ""
            print(f"step {step} loss {loss_val:.4f} lr {lr:.2e} gn {gn:.2f} {tps:,.0f} tok/s "
                  f"{rec['mfu_tflops']:.1f} TFLOPs mem {rec['mem_gb']:.1f}GB T {g.get('temp')}C{extra}", flush=True)

        if step % tc["eval_every"] == 0 or step == tc["max_steps"]:
            ev = evaluate(model, eval_sets, dtype, meta)
            logf.write(json.dumps({"step": step, "tokens": tokens, "eval": ev}) + "\n")
            logf.flush()
            print("eval " + " ".join(f"{k}:{v['loss']:.3f}" for k, v in ev.items()), flush=True)
        if step % tc["ckpt_every"] == 0 or step == tc["max_steps"]:
            checkpoint_now(str(step) if step in tc["keep_ckpts"] else None)
        # 節目トークン（例 250M/500M/1B）を通過したステップで ckpt_<N>M.pt を保存（学習は継続）
        for ms in tc.get("milestone_tokens") or []:
            if tokens - tok_per_step < float(ms) <= tokens:
                tag = f"{float(ms) / 1e6:g}M"
                print(f"milestone {tag} tokens reached at step {step}", flush=True)
                checkpoint_now(tag)

    if stop_reason:
        print(f"stopping: {stop_reason} at step {step}", flush=True)
        if stop_reason in ("oom", "nan_loss"):
            # 不完全な勾配・optimizer 状態を保存しない。再開は最後の正常な ckpt_latest.pt から（失ったステップは再計算）
            print(f"!! {stop_reason}: checkpoint NOT saved; resume uses the last good checkpoint", flush=True)
            logf.write(json.dumps({"event": "no_save_on_abnormal_stop", "reason": stop_reason, "step": step}) + "\n")
        else:
            # トークン目標での停止は節目として別名でも保存する
            checkpoint_now(f"{round(tokens / 1e6)}M" if stop_reason == "stop_at_tokens" else None)
    write_json_atomic(ledger_path, {**ledger, "trained_tokens": tokens, "step": step})
    print(f"peak mem (run) {peak_run:.2f}GB, processed tokens {ledger['processed_tokens']:,}", flush=True)
    logf.write(json.dumps({"event": "end", "peak_mem_gb": peak_run, "step": step, "reason": stop_reason or "done",
                           "wall": time.time() - t_train0}) + "\n")
    logf.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
