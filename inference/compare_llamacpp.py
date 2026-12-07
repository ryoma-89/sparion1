"""PyTorch（学習時と同じ f32 重み）と llama.cpp（GGUF 各形式）の照合（CPU のみ）。

llama-server を 127.0.0.1 のみで起動し（外部公開しない）、プロンプトは **トークン ID 配列** で渡す（独自の事前分割の差を避ける）。
1. トークン化の一致: 本モデルのトークナイザーと llama.cpp の /tokenize を val テキストで比較（テキスト入力時の参考）
2. 次トークン分布: 各プロンプトの greedy 生成 N トークンについて、各位置の top-10 の確率を PyTorch と比較
   （llama.cpp 側の生成列を PyTorch で teacher forcing して同じ文脈で比べる → 生成が分岐しても位置ごとに比較できる）
   指標: top-1 一致率, top-10 確率の最大絶対差, llama.cpp top-10 上の KL 近似, greedy 列の一致長
3. サーバープロセスの最大ワーキングセット（メモリ使用量）
python -m inference.compare_llamacpp --gguf workdir/gguf/m1b_top1_1000M_f32.gguf --ref workdir/ckpt/m1b_top1_ckpt_1000M_f32.safetensors
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SERVER = os.path.join(os.environ.get("LLAMA_CPP_BIN", "llama.cpp/build/bin"), "llama-server" + (".exe" if os.name == "nt" else ""))


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(gguf, port, threads, ctx):
    p = subprocess.Popen([SERVER, "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-t", str(threads), "-c", str(ctx),
                          "-np", "1", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for _ in range(600):
        if p.poll() is not None:
            raise SystemExit(f"server exited: {p.stderr.read().decode(errors='replace')[-2000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except Exception:
            time.sleep(0.5)
    p.kill()
    raise SystemExit("server did not become ready")


def main():
    import numpy as np
    import psutil
    import torch
    from tokenizers import Tokenizer

    from data.loader import TokenSource
    from inference.generate import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ref", required=True, help="PyTorch 側の重み（f32 safetensors / ckpt）")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--prompts", default="evaluation/prompts/gen_v1.json")
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--n-tok-docs", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tokenizer)
    model, ck = load_model(a.ref, "cpu", torch.float32)
    prompts = json.load(open(a.prompts, encoding="utf-8"))["prompts"]
    srv = start_server(a.gguf, a.port, a.threads, 2048)
    base = f"http://127.0.0.1:{a.port}"
    res = {"gguf": a.gguf, "size_gb": round(os.path.getsize(a.gguf) / 1e9, 3), "ref": a.ref, "prompts": []}
    try:
        # 1. トークン化の一致（テキスト入力時の参考）
        tok_dir = ck["config"]["data"]["tok_dir"]
        same = tot = 0
        for name in ("fineweb2_ja", "fineweb_edu"):
            arr = np.asarray(TokenSource(os.path.join(tok_dir, f"{name}.val.bin")).data)
            eos = np.nonzero(arr == 0)[0][: a.n_tok_docs // 2 + 1]
            for s, e in zip(eos[:-1], eos[1:]):
                ids = arr[s + 1:e][:256].astype(np.int64).tolist()
                text = tok.decode(ids)
                ours = tok.encode(text).ids
                theirs = post(base + "/tokenize", {"content": text, "add_special": False})["tokens"]
                same += int(ours == theirs)
                tot += 1
        res["tokenize_exact_match"] = round(same / max(tot, 1), 3)
        res["tokenize_docs"] = tot
        # 2. 次トークン分布
        agree = maxdiff = kls = n = 0
        prefix_lens = []
        for p in prompts:
            ids = tok.encode(p["text"]).ids
            r = post(base + "/completion", {"prompt": ids, "n_predict": a.n_new, "temperature": -1, "n_probs": 10,
                                            "cache_prompt": False, "return_tokens": True, "samplers": ["top_k"], "top_k": 1})
            gen = r["tokens"]
            probs = r["completion_probabilities"]
            full = torch.tensor([ids + gen])
            with torch.no_grad():
                logits = model(full[:, :-1])[0]
            lp = logits.log_softmax(-1)
            # PyTorch の greedy（自分の文脈）との一致長
            cur = list(ids)
            pt_gen = []
            with torch.no_grad():
                for _ in range(a.n_new):
                    nxt = int(model(torch.tensor([cur]))[0][-1].argmax())
                    pt_gen.append(nxt)
                    cur.append(nxt)
            k = 0
            while k < len(gen) and k < len(pt_gen) and gen[k] == pt_gen[k]:
                k += 1
            prefix_lens.append(k)
            pd = []
            for i, pr in enumerate(probs):
                pos = len(ids) - 1 + i
                top = pr["top_logprobs"]
                ref = lp[pos]
                agree += int(int(ref.argmax()) == top[0]["id"])
                d = max(abs(math.exp(t["logprob"]) - float(ref[t["id"]].exp())) for t in top)
                maxdiff = max(maxdiff, d)
                kls += sum(math.exp(t["logprob"]) * (t["logprob"] - float(ref[t["id"]])) for t in top)
                pd.append(round(d, 5))
                n += 1
            res["prompts"].append({"id": p["id"], "greedy_match_len": k, "n_new": len(gen), "max_prob_diff": max(pd)})
        res["top1_agree"] = round(agree / n, 4)
        res["max_abs_prob_diff_top10"] = round(maxdiff, 5)
        res["kl_top10_mean"] = round(kls / n, 6)
        res["greedy_full_match"] = round(float(np.mean([x == a.n_new for x in prefix_lens])), 3)
        res["greedy_match_len_mean"] = round(float(np.mean(prefix_lens)), 2)
        res["server_peak_wset_gb"] = round(psutil.Process(srv.pid).memory_info().peak_wset / 1e9, 3)
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    print(json.dumps({k: v for k, v in res.items() if k != "prompts"}, ensure_ascii=False, indent=1))
    out = a.out or f"experiments/results/llamacpp_compare_{os.path.splitext(os.path.basename(a.gguf))[0]}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", out)


if __name__ == "__main__":
    main()
