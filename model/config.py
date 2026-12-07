"""モデル設定。Dense と MoE を同一のデータクラスで表現する。

仕様は docs/SPEC_MODEL_CONFIG.md を参照。チェックポイントにはこの dict がそのまま保存される。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class MoEConfig:
    n_experts: int = 16           # routed expert 数
    top_k: int = 2                # 1 トークンあたりに選択する routed expert 数
    expert_ffn: int = 512         # 各 routed expert の SwiGLU 中間次元
    n_shared: int = 1             # shared expert 数 (0 可)
    shared_ffn: int = 1024        # shared expert の中間次元 (n_shared 個分の合計)
    aux_loss_coef: float = 0.01   # Switch 型負荷分散損失の係数
    z_loss_coef: float = 1e-3     # router logits の z-loss 係数
    router_jitter: float = 0.0    # 学習時の router 入力ノイズ (0 で無効)
    norm_topk_prob: bool = True   # 選択した top-k の確率を再正規化するか
    balance: str = "aux"          # "aux" (Switch 型損失) | "bias" (aux-loss-free: router バイアスを負荷で更新)
    bias_update_rate: float = 1e-3  # balance="bias" のバイアス更新幅 (sign 更新)
    moe_every: int = 1            # 何層ごとに MoE 層にするか (1=全層)
    first_dense: int = 0          # 先頭の何層を dense FFN のままにするか
    # 層ごとの上書き（次世代構成の比較用, E-015）: {層番号: {フィールド: 値}}。例 {0: {"top_k": 2}} / {0: {"shared_ffn": 2048}}
    # / {0: {"aux_loss_coef": 0.1}}。上書きできるのは LAYER_OVERRIDABLE のみ（expert 数・幅は全層共通）。
    layer_overrides: Optional[dict] = None


LAYER_OVERRIDABLE = {"top_k", "shared_ffn", "n_shared", "aux_loss_coef", "z_loss_coef", "router_jitter", "norm_topk_prob"}


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    d_model: int = 640
    n_layers: int = 12
    n_heads: int = 10
    n_kv_heads: int = 2
    ffn_dim: int = 1728           # dense FFN (SwiGLU) 中間次元
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    init_std: float = 0.02
    qk_norm: bool = False
    # 桁位置埋め込み (Abacus 型): 連続する数字トークンの中での位置 (1..digit_pos_max) を埋め込みに加算
    digit_pos_max: int = 0            # 0 で無効
    digit_pos_train_offset: int = 0   # 学習時に桁位置へ加えるランダムオフセットの最大値
    digit_token_ids: Optional[list] = None  # '0'..'9' のトークン ID
    # 桁局所ヘッド (別プロジェクト rllm E12 の移植, 実験用): 各層の先頭 k ヘッドは RoPE なし (NoPE) で、
    # 算術スパン (数字と演算記号の連続) 内のクエリに限り「同じスパン内で桁インデックス差 |δ|<=R の数字 + 自分」にのみ注意する。
    # 算術スパン外のクエリは通常の因果注意。δ ごとに学習可能バイアス (層・ヘッド別) を加える。digit_pos_max>0 が必要。
    digit_local_heads: int = 0
    digit_local_R: int = 2
    arith_sep_ids: Optional[list] = None    # 算術スパンを構成する記号 ('+','-','*','=',':') のトークン ID
    # 局所制約を掛けるクエリの範囲: "span" = 算術スパン内の全トークン / "eq" = スパン内で '=' 以降のトークンのみ
    # （日付 2026-12-06・時刻 12:30・電話番号など '=' を含まない数字列への誤適用を避ける）
    # "eq_op" = 同じスパン内で「演算子（+ - *）の後に現れた '='」以降のみ（x=10, id=123, a==10, y=-5 などを除外）
    digit_local_scope: str = "span"
    eq_id: Optional[int] = None
    arith_op_ids: Optional[list] = None     # eq_op の演算子。None なら arith_sep_ids から eq_id と ':' (57) を除いたもの
    moe: Optional[MoEConfig] = None

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def moe_for_layer(self, i: int) -> Optional[MoEConfig]:
        """層 i の MoE 設定（layer_overrides を適用したコピー）。MoE 層でなければ None。"""
        if not self.is_moe_layer(i):
            return None
        ov = (self.moe.layer_overrides or {})
        o = ov.get(i, ov.get(str(i)))
        if not o:
            return self.moe
        bad = set(o) - LAYER_OVERRIDABLE
        if bad:
            raise ValueError(f"layer_overrides[{i}] に上書きできないキー: {sorted(bad)}")
        import dataclasses
        return dataclasses.replace(self.moe, layer_overrides=None, **o)

    def is_moe_layer(self, i: int) -> bool:
        if self.moe is None:
            return False
        if i < self.moe.first_dense:
            return False
        return (i - self.moe.first_dense) % self.moe.moe_every == 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        moe = d.pop("moe", None)
        cfg = cls(**d)
        if moe is not None:
            cfg.moe = MoEConfig(**moe)
        return cfg

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def count_params(cfg: ModelConfig) -> dict:
    """解析的にパラメータ数（総・活性）と 1 トークンあたり前向き FLOPs を数える。

    FLOPs は行列積のみ (2*in*out)。attention の QK^T / AV は文脈長 T に依存するので別項目。
    """
    d, hd = cfg.d_model, cfg.head_dim
    emb = cfg.vocab_size * d
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    attn = d * (cfg.n_heads * hd) * 2 + d * (cfg.n_kv_heads * hd) * 2  # q,o,k,v
    attn += cfg.digit_local_heads * (2 * cfg.digit_local_R + 1)  # 桁局所ヘッドの相対バイアス
    norms_per_layer = 2 * d
    dense_ffn = 3 * d * cfg.ffn_dim

    emb += (cfg.digit_pos_max + 1) * d if cfg.digit_pos_max else 0
    total = emb + lm_head + d  # final norm
    active = emb + lm_head + d
    flops_matmul = 0  # per token forward
    for i in range(cfg.n_layers):
        total += attn + norms_per_layer
        active += attn + norms_per_layer
        flops_matmul += 2 * attn
        if cfg.is_moe_layer(i):
            m = cfg.moe_for_layer(i)
            router = d * m.n_experts
            routed = m.n_experts * 3 * d * m.expert_ffn
            shared = 3 * d * m.shared_ffn if m.n_shared > 0 else 0
            total += router + routed + shared
            act = router + m.top_k * 3 * d * m.expert_ffn + shared
            active += act
            flops_matmul += 2 * act
        else:
            total += dense_ffn
            active += dense_ffn
            flops_matmul += 2 * dense_ffn
    flops_matmul += 2 * cfg.vocab_size * d  # lm head (embedding lookup is free)
    # attention score FLOPs per token at context T (causal average ~T/2): 2*2*n_heads*hd*T/2
    attn_flops_per_ctx = 2 * cfg.n_layers * cfg.n_heads * hd  # x T (causal avg already folded)
    return {
        "total": total,
        "active": active,
        "embedding": emb,
        "active_non_embedding": active - emb - lm_head,
        "fwd_flops_per_token_matmul": flops_matmul,
        "fwd_attn_flops_per_token_per_ctx": attn_flops_per_ctx,
    }


def train_flops_per_token(cfg: ModelConfig, seq_len: int) -> float:
    c = count_params(cfg)
    return 3 * (c["fwd_flops_per_token_matmul"] + c["fwd_attn_flops_per_token_per_ctx"] * seq_len)
