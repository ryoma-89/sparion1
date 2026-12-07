"""PyTorch 参照推論 (KV キャッシュ, temperature/top-p, ストリーミング出力)。

python -m inference.generate --ckpt workdir/runs/dense_75m/ckpt_latest.pt --prompt "日本の首都は" [--device cpu]
計測: TTFT, decode tokens/s, KV キャッシュ容量を表示。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import KVCache, ModelConfig, Transformer  # noqa: E402


def load_model(ckpt_path: str, device: str = "cuda", dtype=torch.bfloat16):
    # 学習中のランの ckpt を直接開くと保存 (os.replace) を妨げるため、一旦メモリに読み込んですぐ閉じる
    import io
    import json
    if ckpt_path.endswith(".safetensors"):
        # 推論専用の重みファイル（inference/export_gguf.py --safetensors, bf16, optimizer なし）: 学習用 ckpt の約 1/3 の読み込みで済む
        # （学習中に評価するときのディスク競合を減らす）。戻り値の ck は互換のための最小限の dict。
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(ckpt_path, "pt") as f:
            meta = f.metadata()
        sd = load_file(ckpt_path)
        mcfg = ModelConfig.from_dict(json.loads(meta["config"]))
        model = Transformer(mcfg)
        model.load_state_dict({k: v.float() for k, v in sd.items()})
        model = model.to(device=device, dtype=dtype).eval()
        data_cfg = json.loads(meta["data"]) if "data" in meta else {"tok_dir": "workdir/tok/v1-c1"}
        ck = {"config": {"model": json.loads(meta["config"]), "data": data_cfg},
              "step": int(meta["step"]) if meta.get("step", "None") != "None" else None,
              "tokens": int(meta["tokens"]) if meta.get("tokens", "None") != "None" else None}
        return model, ck
    with open(ckpt_path, "rb") as f:
        buf = io.BytesIO(f.read())
    ck = torch.load(buf, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ck["config"]["model"])
    model = Transformer(mcfg)
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    model = model.to(device=device, dtype=dtype).eval()
    return model, ck


def plan_generation(n_prompt: int, max_new: int, max_seq_len: int, overflow: str = "error"):
    """入力長の検証と生成上限の決定（RoPE 表・KV キャッシュの長さ = max_seq_len を超えない）。

    戻り値: (keep_from, max_new_eff, info)
      keep_from: プロンプトの先頭から捨てるトークン数（overflow="truncate" で長すぎる場合のみ > 0）
      max_new_eff: 実際に生成できる最大トークン数（プロンプト + 生成 ≤ max_seq_len）
    overflow="error": プロンプトだけで max_seq_len 以上なら ValueError（生成の余地がない）
    overflow="truncate": プロンプトの末尾を残して切り詰め、生成用に min(max_new, max_seq_len // 2) を確保する
    """
    if n_prompt < 1:
        raise ValueError("prompt is empty (need at least 1 token)")
    if max_new < 0:
        raise ValueError(f"max_new must be >= 0 (got {max_new})")
    if overflow not in ("error", "truncate"):
        raise ValueError(f"overflow must be 'error' or 'truncate' (got {overflow!r})")
    info = {"prompt_tokens": n_prompt, "max_seq_len": max_seq_len, "truncated_prompt": 0, "capped_new": False}
    keep_from = 0
    if n_prompt >= max_seq_len or (overflow == "truncate" and n_prompt + max_new > max_seq_len):
        if overflow == "error":
            raise ValueError(f"prompt has {n_prompt} tokens but the model context is {max_seq_len}; "
                             f"no room to generate (use overflow='truncate' to keep the last tokens)")
        room = max(1, min(max_new, max_seq_len // 2))
        keep = max_seq_len - room
        if n_prompt > keep:
            keep_from = n_prompt - keep
            info["truncated_prompt"] = keep_from
    n_eff = n_prompt - keep_from
    max_new_eff = min(max_new, max_seq_len - n_eff)
    info["capped_new"] = max_new_eff < max_new
    info["max_new_eff"] = max_new_eff
    return keep_from, max_new_eff, info


@torch.no_grad()
def generate(model, ids, max_new=100, temperature=0.8, top_p=0.95, eos_id=0, stream=None, seed=0, overflow="error",
             repetition_penalty=1.0):
    cfg = model.cfg
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    g = torch.Generator(device=dev).manual_seed(seed)
    keep_from, max_new, plan = plan_generation(len(ids), max_new, cfg.max_seq_len, overflow)
    ids = list(ids[keep_from:])
    total = len(ids) + max_new
    caches = [KVCache(1, cfg.n_kv_heads, total, cfg.head_dim, dev, dtype) for _ in range(cfg.n_layers)]
    x = torch.tensor([ids], device=dev)
    t0 = time.time()
    if getattr(model, "digit_emb", None) is not None:
        logits = model(x, last_only=True)[0, -1]  # 全再計算モード (桁局所ヘッドのマスクを正しく適用)
    else:
        logits = model(x, kv_caches=caches, start_pos=0, last_only=True)[0, -1]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ttft = time.time() - t0
    out, pos = [], len(ids)
    stop = "max_new"
    t1 = time.time()
    while len(out) < max_new:
        if repetition_penalty != 1.0:
            # CTRL 型の反復抑制（比較実験用, 既定は無効）: 既出トークン（プロンプト + 生成）の logit を正なら割り・負なら掛ける
            seen = torch.tensor(sorted(set(ids + out)), device=dev)
            lv = logits[seen]
            logits = logits.clone()
            logits[seen] = torch.where(lv > 0, lv / repetition_penalty, lv * repetition_penalty)
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            p = torch.softmax(logits.float() / temperature, -1)
            sp, si = p.sort(descending=True)
            keep = sp.cumsum(-1) - sp < top_p
            sp = sp * keep
            nxt = int(si[torch.multinomial(sp / sp.sum(), 1, generator=g)])
        if nxt == eos_id:
            stop = "eos"
            break
        out.append(nxt)
        if stream:
            stream(out)
        if len(out) >= max_new:
            break  # 最後のトークンの後の forward は不要（キャッシュ長 total を超えないためにも）
        if getattr(model, "digit_emb", None) is not None:
            # 桁位置埋め込みは数字列全体を見る必要があるため KV キャッシュを使わず全体を再計算
            seq = torch.tensor([ids + out], device=dev)
            logits = model(seq, last_only=True)[0, -1]
        else:
            logits = model(torch.tensor([[nxt]], device=dev), kv_caches=caches, start_pos=pos)[0, -1]
        pos += 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dec = time.time() - t1
    stats = {"ttft_ms": ttft * 1e3, "decode_tok_s": len(out) / dec if dec > 0 else 0.0,
             "kv_cache_mb": sum(c.nbytes() for c in caches) / 1e6, "new_tokens": len(out),
             "stop": "context_full" if stop == "max_new" and plan["capped_new"] else stop,
             "truncated_prompt": plan["truncated_prompt"]}
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--overflow", default="truncate", choices=["truncate", "error"],
                    help="プロンプトが長すぎる場合: truncate=末尾を残して切り詰め（警告を表示）, error=エラー")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    dtype = getattr(torch, a.dtype)
    model, _ = load_model(a.ckpt, a.device, dtype)
    for p in a.prompt:
        ids = tok.encode(p).ids
        out, st = generate(model, ids, a.max_new, a.temperature, a.top_p, overflow=a.overflow)
        if st["truncated_prompt"]:
            print(f"[warn] prompt truncated: dropped first {st['truncated_prompt']} tokens (context {model.cfg.max_seq_len})")
        if st["stop"] == "context_full":
            print(f"[warn] generation stopped at the context limit ({model.cfg.max_seq_len} tokens)")
        print(f"### {p}\n{p}{tok.decode(out)}\n[{st}]\n", flush=True)


if __name__ == "__main__":
    main()
