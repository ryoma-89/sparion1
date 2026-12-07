"""チェックポイント → GGUF（llama.cpp の既存 DeepSeek-MoE（v1）形式）/ 推論専用 safetensors への変換。

本モデル（GQA, RoPE, RMSNorm, SwiGLU expert, 共有 expert 1 個, softmax router, top-k の確率をそのまま重みに使う, 埋め込み共有）は
llama.cpp の LLM_ARCH_DEEPSEEK でほぼそのまま表現できる。差異と対処:
- 共有 expert の幅は n_ff_exp × n_expert_shared に固定 → 共有 FFN（1024）を expert 幅（1536）までゼロ埋め（出力は厳密に同一, 計算は増える）。
- DeepSeek は RoPE が NORM（隣接ペア）型、本モデルは前半/後半ペア（NEOX）型 → q/k の重みの行を並べ替え（convert_hf_to_gguf の permute と同じ）。
- top-1 で norm_topk_prob は効かない（k=1 は確率そのまま）。top-k>1 で norm_topk_prob=True のモデルは expert_weights_norm が必要（未対応 → エラー）。
- Qwen2-MoE 形式は共有 expert の sigmoid ゲートを silu(x)/x で計算するため、ゲート重み 0 だと NaN になり使えない。
- トークナイザーはメタデータとして gpt2 型 BPE（語彙・マージ）を書く。本モデル独自の事前分割（正規表現）と同じものは llama.cpp に無いが、
  組み込みの pre 種類 "gpt-4o" がほぼ一致する（evaluation/tokenizer_compat: トークン一致率 ja/en 99.98–100%, code 100%, 2026-12-07）→ 既定値。
  残る差: 漢字とカタカナの境界（本モデルは分ける）、英単語内の大文字小文字の境界（gpt-4o は O'Doherty → O' D o を分ける）。
  厳密に学習時と同じトークン列が必要な場合は、外部のトークナイザーで ID 列にして llama-server の prompt に渡す。
- 桁位置埋め込み・桁局所ヘッド（算術実験用）は非対応（エラー）。

python -m inference.export_gguf --ckpt workdir/runs/m1b_top1/ckpt_250M.pt --out workdir/gguf/m1b_top1_250M_f32.gguf [--dtype f32|f16]
python -m inference.export_gguf --ckpt ... --safetensors workdir/gguf/m1b_top1_250M.safetensors  # 推論専用の重みのみ（bf16）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GGUF_PY = os.environ.get("GGUF_PY", "llama.cpp/gguf-py")  # llama.cpp 同梱の gguf-py（無ければ pip の gguf パッケージを使う）


def permute_rope(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """NEOX（前半/後半）→ NORM（隣接ペア）型 RoPE 用の行の並べ替え（HF→GGUF の llama permute と同じ）。"""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def load_sd(ckpt_path):
    import io
    if ckpt_path.endswith(".safetensors"):  # 公開用の重み（model.safetensors, 設定はメタデータ）
        from safetensors import safe_open
        with safe_open(ckpt_path, "pt") as f:
            meta = f.metadata()
            sd = {k: f.get_tensor(k).float() for k in f.keys()}
        return sd, {"config": {"model": json.loads(meta["config"]), "name": "Sparion1-1B-A200M"}}
    with open(ckpt_path, "rb") as f:
        ck = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)
    sd = {k.removeprefix("_orig_mod."): v.float() for k, v in ck["model"].items()}
    return sd, ck


def gguf_tensors(sd: dict, mc: dict):
    """(名前, numpy 配列) を順に返す。numpy の形は ggml の ne の逆順。"""
    d, L = mc["d_model"], mc["n_layers"]
    nh, nkv = mc["n_heads"], mc["n_kv_heads"]
    moe = mc["moe"]
    f, fs = moe["expert_ffn"], moe["shared_ffn"]
    assert moe.get("n_shared", 0) == 1 and fs <= f, "共有 expert は 1 個・幅 ≤ expert 幅のみ対応"
    assert moe["top_k"] == 1 or not moe.get("norm_topk_prob", True), "top-k>1 + norm_topk_prob は未対応"
    assert not mc.get("digit_pos_emb") and not mc.get("digit_local_heads"), "桁位置埋め込み・桁局所ヘッドは未対応"
    assert not mc.get("qk_norm"), "qk_norm は未対応"
    assert not moe.get("layer_overrides") and not moe.get("first_dense"), "層ごとの上書き・先頭 dense 層は未対応"
    assert mc.get("tie_embeddings", True), "埋め込み非共有は未対応（output.weight を追加すれば可）"
    yield "token_embd.weight", sd["embed.weight"]
    yield "output_norm.weight", sd["norm.weight"]
    for i in range(L):
        p = f"layers.{i}."
        yield f"blk.{i}.attn_norm.weight", sd[p + "attn_norm.weight"]
        yield f"blk.{i}.attn_q.weight", permute_rope(sd[p + "attn.wq.weight"], nh)
        yield f"blk.{i}.attn_k.weight", permute_rope(sd[p + "attn.wk.weight"], nkv)
        yield f"blk.{i}.attn_v.weight", sd[p + "attn.wv.weight"]
        yield f"blk.{i}.attn_output.weight", sd[p + "attn.wo.weight"]
        yield f"blk.{i}.ffn_norm.weight", sd[p + "ffn_norm.weight"]
        yield f"blk.{i}.ffn_gate_inp.weight", sd[p + "ffn.router.weight"]          # (E, d)
        w13 = sd[p + "ffn.w13"]                                                    # (E, d, 2f): [gate | up]
        yield f"blk.{i}.ffn_gate_exps.weight", w13[:, :, :f].transpose(1, 2).contiguous()  # (E, f, d)
        yield f"blk.{i}.ffn_up_exps.weight", w13[:, :, f:].transpose(1, 2).contiguous()
        yield f"blk.{i}.ffn_down_exps.weight", sd[p + "ffn.w2"].transpose(1, 2).contiguous()  # (E, d, f)
        g, u, dn = sd[p + "ffn.shared.w1.weight"], sd[p + "ffn.shared.w3.weight"], sd[p + "ffn.shared.w2.weight"]
        pad = f - fs
        yield f"blk.{i}.ffn_gate_shexp.weight", torch.cat([g, g.new_zeros(pad, d)], 0)   # (f, d)
        yield f"blk.{i}.ffn_up_shexp.weight", torch.cat([u, u.new_zeros(pad, d)], 0)
        yield f"blk.{i}.ffn_down_shexp.weight", torch.cat([dn, dn.new_zeros(d, pad)], 1)  # (d, f)


def write_gguf(sd, ck, out, dtype, tokenizer_path, pre="gpt-4o", vocab_only=False):
    sys.path.insert(0, GGUF_PY)
    import gguf
    mc = ck["config"]["model"]
    moe = mc["moe"]
    w = gguf.GGUFWriter(out, "deepseek")
    w.add_name(ck["config"].get("name", "moe-llm"))
    w.add_context_length(mc["max_seq_len"])
    w.add_embedding_length(mc["d_model"])
    w.add_block_count(mc["n_layers"])
    w.add_feed_forward_length(moe["expert_ffn"])
    w.add_head_count(mc["n_heads"])
    w.add_head_count_kv(mc["n_kv_heads"])
    w.add_rope_freq_base(mc.get("rope_theta", 10000.0))
    w.add_layer_norm_rms_eps(mc.get("norm_eps", 1e-5))
    w.add_rope_dimension_count(mc["d_model"] // mc["n_heads"])
    w.add_rope_scaling_type(gguf.RopeScalingType.NONE)
    w.add_leading_dense_block_count(0)
    w.add_vocab_size(mc["vocab_size"])
    w.add_expert_feed_forward_length(moe["expert_ffn"])
    w.add_expert_weights_scale(1.0)
    w.add_expert_count(moe["n_experts"])
    w.add_expert_used_count(moe["top_k"])
    w.add_expert_shared_count(1)
    w.add_file_type(gguf.LlamaFileType.ALL_F32 if dtype == "f32" else gguf.LlamaFileType.MOSTLY_F16)
    # トークナイザー（gpt2 型 BPE のメタデータ）
    tj = json.load(open(tokenizer_path, encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    toks = [None] * mc["vocab_size"]
    for t, i in vocab.items():
        if i < len(toks):
            toks[i] = t
    added = {a["id"]: a["content"] for a in tj.get("added_tokens", [])}
    types = []
    for i in range(len(toks)):
        if i in added:
            toks[i] = added[i]
            types.append(gguf.TokenType.CONTROL)
        elif toks[i] is None:
            toks[i] = f"[PAD{i}]"
            types.append(gguf.TokenType.UNUSED)
        else:
            types.append(gguf.TokenType.NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(0)
    w.add_eos_token_id(0)
    w.add_add_bos_token(False)
    n = 0
    for name, t in ([] if vocab_only else gguf_tensors(sd, mc)):
        arr = t.numpy().astype(np.float32)
        # 1 次元（norm）は f32 のまま、2 次元以上は指定精度
        if dtype == "f16" and arr.ndim >= 2:
            arr = arr.astype(np.float16)
        w.add_tensor(name, arr)
        n += arr.size
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({n / 1e6:.1f}M values incl. shared-expert padding, {os.path.getsize(out) / 1e9:.2f}GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16"])
    ap.add_argument("--safetensors", default=None, help="推論専用の重みファイル（bf16, optimizer 状態なし）も書く")
    ap.add_argument("--st-dtype", default="bf16", choices=["bf16", "f32"], help="f32 = 学習時の重みと完全一致（評価用）, bf16 = 半分の容量")
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--pre", default="gpt-4o", help="tokenizer.ggml.pre（llama.cpp の事前分割の種類）。--vocab-only ではカンマ区切りで複数可")
    ap.add_argument("--vocab-only", action="store_true", help="重みなし（トークナイザーのメタデータのみ）の GGUF を書く（llama-tokenize 用）")
    a = ap.parse_args()
    if a.vocab_only:
        from safetensors import safe_open
        with safe_open(a.ckpt, "pt") as fh:  # 推論用 safetensors のメタデータから設定だけ読む
            ck = {"config": {"model": json.loads(fh.metadata()["config"])}}
        for pre in a.pre.split(","):
            out = a.out.replace("{pre}", pre)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            write_gguf(None, ck, out, "f32", a.tokenizer, pre=pre, vocab_only=True)
        return
    sd, ck = load_sd(a.ckpt)
    if a.safetensors:
        from safetensors.torch import save_file
        os.makedirs(os.path.dirname(a.safetensors), exist_ok=True)
        save_file({k: (v.bfloat16() if a.st_dtype == "bf16" else v.float()).contiguous() for k, v in sd.items()}, a.safetensors,
                  metadata={"config": json.dumps(ck["config"]["model"]), "data": json.dumps(ck["config"].get("data", {})), "step": str(ck.get("step")), "tokens": str(ck.get("tokens"))})
        print(f"wrote {a.safetensors} ({os.path.getsize(a.safetensors) / 1e9:.2f}GB)")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        write_gguf(sd, ck, a.out, a.dtype, a.tokenizer, pre=a.pre)


if __name__ == "__main__":
    main()
