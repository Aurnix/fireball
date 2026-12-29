"""Pure-Integer Weight-Space Arithmetic & Low-Rank Domain Task Vectors (.hftv).

Implements Ilharco-style task vectors (`DeltaW = W_ft - W_base`) compressed via
truncated SVD into tiny per-domain INT8 low-rank binaries (~120-200 KB each) and
merged back into `HFRWKVWeightsInt8` using 100% pure integer math:

    W_eff = W_0 + sum_k (alpha_k_q8 / 256) * (B_k @ A_k)

Supports:
  - Single-domain specialization (`alpha = +256`) at ZERO extra inference FLOPs
  - Multi-domain weight-space interpolation (`0.6*winlink + 0.4*prose`, `0.5*code + 0.5*prose`)
  - Task-vector negation (`alpha < 0`, e.g. `-0.3*prose` on pure JSON telemetry)
  - 100% bit-exact cross-platform determinism (zero floats at merge or inference time)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

from hf_ai_modem.l4_codec.rwkv_int8 import (
    HFRWKVLayerInt8,
    HFRWKVWeightsInt8,
    Q12_ONE,
    Q15_MAX,
    QuantLinear,
)

TV_MAGIC = b"HFTV"
TV_VERSION = 1


def _quantize_matrix_rows_i8_q16(mat_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization (offline export only)."""
    mat = np.asarray(mat_f32, dtype=np.float64)
    max_abs = np.max(np.abs(mat), axis=1)
    scale = np.maximum(max_abs / 127.0, 1.0 / 65536.0)
    scale_q16 = np.maximum(1, np.rint(scale * 65536.0).astype(np.int32))
    scale_eff = scale_q16.astype(np.float64) / 65536.0
    q = np.clip(np.rint(mat / scale_eff[:, None]), -127, 127).astype(np.int8)
    return q, scale_q16


def _requantize_q16_rows_pure_int(w_q16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """100% pure-integer symmetric per-row INT8 requantization from int64 Q16 matrix.

    Zero floating point: exact rounding via integer division so x86_64, ARM64,
    and X6100 ARMv7 Cortex-A7 produce bit-identical merged `.hfrwkv` weights!
    """
    w64 = np.asarray(w_q16, dtype=np.int64)
    max_abs = np.max(np.abs(w64), axis=1)  # (out,)
    # scale_q16 = ceil(max_abs / 127), min 1
    scale_q16 = np.maximum(1, (max_abs + 126) // 127).astype(np.int64)
    half = scale_q16[:, None] >> 1
    # Signed round-to-nearest integer division
    pos = (w64 + half) // scale_q16[:, None]
    neg = -((-w64 + half) // scale_q16[:, None])
    q = np.where(w64 >= 0, pos, neg)
    q_i8 = np.clip(q, -127, 127).astype(np.int8)
    return q_i8, np.clip(scale_q16, 1, (1 << 30) - 1).astype(np.int32)


@dataclass
class LowRankDeltaInt8:
    """INT8 rank-`r` factorized weight delta `DeltaW ≈ (B_i8 * B_s) @ (A_i8 * A_s)`."""

    b_i8: np.ndarray         # (out, r) int8
    b_scale_q16: np.ndarray  # (out,) int32
    a_i8: np.ndarray         # (r, in) int8
    a_scale_q16: np.ndarray  # (r,) int32

    @property
    def rank(self) -> int:
        return int(self.b_i8.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.b_i8.shape[0]), int(self.a_i8.shape[1]))

    @classmethod
    def from_delta_f32(cls, delta_f32: np.ndarray, rank: int) -> "LowRankDeltaInt8":
        """Offline truncated SVD factorization of `W_ft - W_base` into INT8 factors."""
        d = np.asarray(delta_f32, dtype=np.float64)
        out_dim, in_dim = d.shape
        r = min(rank, out_dim, in_dim)
        U, S, Vt = np.linalg.svd(d, full_matrices=False)
        sqrt_s = np.sqrt(np.maximum(S[:r], 0.0))
        B = U[:, :r] * sqrt_s[None, :]
        A = sqrt_s[:, None] * Vt[:r, :]
        b_i8, b_s = _quantize_matrix_rows_i8_q16(B)
        a_i8, a_s = _quantize_matrix_rows_i8_q16(A)
        return cls(b_i8=b_i8, b_scale_q16=b_s, a_i8=a_i8, a_scale_q16=a_s)

    def reconstruct_q16_pure_int(self) -> np.ndarray:
        """Reconstruct `DeltaW` in exact Q16 `int64` using pure integer arithmetic."""
        # B_q16: (out, r) int64; A_q16: (r, in) int64
        b_q16 = self.b_i8.astype(np.int64) * self.b_scale_q16[:, None].astype(np.int64)
        a_q16 = self.a_i8.astype(np.int64) * self.a_scale_q16[:, None].astype(np.int64)
        # (Q16 @ Q16) = Q32 -> shift right 16 -> Q16
        return (b_q16 @ a_q16) >> 16

    def nbytes_serialized(self) -> int:
        return self.b_i8.size + self.a_i8.size + 4 * (self.b_scale_q16.size + self.a_scale_q16.size)


@dataclass
class LayerTaskDeltaInt8:
    ln1_gamma_delta_q12: np.ndarray
    mu_time_delta_q15: np.ndarray
    w_a: LowRankDeltaInt8
    b_a_delta_q12: np.ndarray
    w_i: LowRankDeltaInt8
    b_i_delta_q12: np.ndarray
    w_g: LowRankDeltaInt8
    b_g_delta_q12: np.ndarray
    w_v: LowRankDeltaInt8
    b_v_delta_q12: np.ndarray
    w_o: LowRankDeltaInt8
    ln2_gamma_delta_q12: np.ndarray
    mu_chan_delta_q15: np.ndarray
    w_rc: LowRankDeltaInt8
    w_kc: LowRankDeltaInt8
    w_vc: LowRankDeltaInt8


@dataclass
class TaskVectorInt8:
    """Complete domain specialist task vector matching `HFRWKVWeightsInt8`."""

    name: str
    vocab_size: int
    d_model: int
    d_ff: int
    n_layers: int
    r_layer: int
    r_embed: int
    embed_delta: LowRankDeltaInt8
    ln_out_gamma_delta_q12: np.ndarray
    head_bias_delta_q12: np.ndarray
    layers: list[LayerTaskDeltaInt8]

    def save(self, path: str | Path) -> str:
        """Write deterministic binary `.hftv` file and return its SHA-256 hex digest."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        name_b = self.name.encode("utf-8")[:32]
        buf.extend(
            struct.pack(
                "<4sH6IB",
                TV_MAGIC,
                TV_VERSION,
                self.vocab_size,
                self.d_model,
                self.d_ff,
                self.n_layers,
                self.r_layer,
                self.r_embed,
                len(name_b),
            )
        )
        buf.extend(name_b)

        def _put_arr(arr: np.ndarray, dtype: str) -> None:
            buf.extend(np.ascontiguousarray(arr, dtype=dtype).tobytes())

        def _put_lr(lr: LowRankDeltaInt8) -> None:
            _put_arr(lr.b_i8, "<i1")
            _put_arr(lr.b_scale_q16, "<i4")
            _put_arr(lr.a_i8, "<i1")
            _put_arr(lr.a_scale_q16, "<i4")

        _put_lr(self.embed_delta)
        _put_arr(self.ln_out_gamma_delta_q12, "<i2")
        _put_arr(self.head_bias_delta_q12, "<i4")

        for ly in self.layers:
            _put_arr(ly.ln1_gamma_delta_q12, "<i2")
            _put_arr(ly.mu_time_delta_q15, "<i2")
            _put_lr(ly.w_a)
            _put_arr(ly.b_a_delta_q12, "<i4")
            _put_lr(ly.w_i)
            _put_arr(ly.b_i_delta_q12, "<i4")
            _put_lr(ly.w_g)
            _put_arr(ly.b_g_delta_q12, "<i4")
            _put_lr(ly.w_v)
            _put_arr(ly.b_v_delta_q12, "<i4")
            _put_lr(ly.w_o)
            _put_arr(ly.ln2_gamma_delta_q12, "<i2")
            _put_arr(ly.mu_chan_delta_q15, "<i2")
            _put_lr(ly.w_rc)
            _put_lr(ly.w_kc)
            _put_lr(ly.w_vc)

        raw = bytes(buf)
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> "TaskVectorInt8":
        raw = Path(path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and sha != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {path}: got {sha}, expected {expected_sha256}")

        hdr_fmt = "<4sH6IB"
        hdr_sz = struct.calcsize(hdr_fmt)
        magic, ver, vocab, d_model, d_ff, n_layers, r_layer, r_embed, name_len = struct.unpack(
            hdr_fmt, raw[:hdr_sz]
        )
        if magic != TV_MAGIC or ver != TV_VERSION:
            raise ValueError(f"Invalid HFTV file: magic={magic!r}, version={ver}")
        off = hdr_sz
        name = raw[off : off + name_len].decode("utf-8")
        off += name_len

        def _take(shape: tuple[int, ...], dtype: str) -> np.ndarray:
            nonlocal off
            dt = np.dtype(dtype)
            n = int(np.prod(shape))
            nbytes = n * dt.itemsize
            arr = np.frombuffer(raw, dtype=dt, count=n, offset=off).reshape(shape).copy()
            off += nbytes
            return arr

        def _take_lr(out_d: int, in_d: int, r: int) -> LowRankDeltaInt8:
            r_eff = min(r, out_d, in_d)
            return LowRankDeltaInt8(
                b_i8=_take((out_d, r_eff), "<i1"),
                b_scale_q16=_take((out_d,), "<i4"),
                a_i8=_take((r_eff, in_d), "<i1"),
                a_scale_q16=_take((r_eff,), "<i4"),
            )

        embed_delta = _take_lr(vocab, d_model, r_embed)
        ln_out_d = _take((d_model,), "<i2")
        head_b_d = _take((vocab,), "<i4")

        layers: list[LayerTaskDeltaInt8] = []
        for _ in range(n_layers):
            layers.append(
                LayerTaskDeltaInt8(
                    ln1_gamma_delta_q12=_take((d_model,), "<i2"),
                    mu_time_delta_q15=_take((d_model,), "<i2"),
                    w_a=_take_lr(d_model, d_model, r_layer),
                    b_a_delta_q12=_take((d_model,), "<i4"),
                    w_i=_take_lr(d_model, d_model, r_layer),
                    b_i_delta_q12=_take((d_model,), "<i4"),
                    w_g=_take_lr(d_model, d_model, r_layer),
                    b_g_delta_q12=_take((d_model,), "<i4"),
                    w_v=_take_lr(d_model, d_model, r_layer),
                    b_v_delta_q12=_take((d_model,), "<i4"),
                    w_o=_take_lr(d_model, d_model, r_layer),
                    ln2_gamma_delta_q12=_take((d_model,), "<i2"),
                    mu_chan_delta_q15=_take((d_model,), "<i2"),
                    w_rc=_take_lr(d_model, d_model, r_layer),
                    w_kc=_take_lr(d_ff, d_model, r_layer),
                    w_vc=_take_lr(d_model, d_ff, r_layer),
                )
            )
        if off != len(raw):
            raise ValueError(f"Trailing bytes in {path}: parsed {off} of {len(raw)}")

        return cls(
            name=name,
            vocab_size=vocab,
            d_model=d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            r_layer=r_layer,
            r_embed=r_embed,
            embed_delta=embed_delta,
            ln_out_gamma_delta_q12=ln_out_d,
            head_bias_delta_q12=head_b_d,
            layers=layers,
        )


def extract_task_vector_from_torch(
    base_model,
    ft_model,
    *,
    name: str,
    r_layer: int = 8,
    r_embed: int = 16,
) -> TaskVectorInt8:
    """Compute exact SVD-compressed INT8 task vector `DeltaW = W_ft - W_base`."""
    import torch

    def _np(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().float().numpy()

    def _d_q12_i2(ft: torch.Tensor, base: torch.Tensor) -> np.ndarray:
        return np.clip(np.rint((_np(ft) - _np(base)) * Q12_ONE), -32767, 32767).astype(np.int16)

    def _d_q12_i4(ft: torch.Tensor, base: torch.Tensor) -> np.ndarray:
        return np.rint((_np(ft) - _np(base)) * Q12_ONE).astype(np.int32)

    def _d_mu_q15(ft_logit: torch.Tensor, base_logit: torch.Tensor) -> np.ndarray:
        df = _np(torch.sigmoid(ft_logit)) - _np(torch.sigmoid(base_logit))
        return np.clip(np.rint(df * Q15_MAX), -32767, 32767).astype(np.int16)

    embed_delta = LowRankDeltaInt8.from_delta_f32(
        _np(ft_model.embed.weight) - _np(base_model.embed.weight), rank=r_embed
    )
    ln_out_d = _d_q12_i2(ft_model.ln_out.weight, base_model.ln_out.weight)
    head_b_d = _d_q12_i4(ft_model.head_bias, base_model.head_bias)

    layers: list[LayerTaskDeltaInt8] = []
    for bl, fl in zip(base_model.layers, ft_model.layers):
        layers.append(
            LayerTaskDeltaInt8(
                ln1_gamma_delta_q12=_d_q12_i2(fl.ln1.weight, bl.ln1.weight),
                mu_time_delta_q15=_d_mu_q15(fl.mu_time_logit, bl.mu_time_logit),
                w_a=LowRankDeltaInt8.from_delta_f32(_np(fl.w_a.weight) - _np(bl.w_a.weight), r_layer),
                b_a_delta_q12=_d_q12_i4(fl.w_a.bias, bl.w_a.bias),
                w_i=LowRankDeltaInt8.from_delta_f32(_np(fl.w_i.weight) - _np(bl.w_i.weight), r_layer),
                b_i_delta_q12=_d_q12_i4(fl.w_i.bias, bl.w_i.bias),
                w_g=LowRankDeltaInt8.from_delta_f32(_np(fl.w_g.weight) - _np(bl.w_g.weight), r_layer),
                b_g_delta_q12=_d_q12_i4(fl.w_g.bias, bl.w_g.bias),
                w_v=LowRankDeltaInt8.from_delta_f32(_np(fl.w_v.weight) - _np(bl.w_v.weight), r_layer),
                b_v_delta_q12=_d_q12_i4(fl.w_v.bias, bl.w_v.bias),
                w_o=LowRankDeltaInt8.from_delta_f32(_np(fl.w_o.weight) - _np(bl.w_o.weight), r_layer),
                ln2_gamma_delta_q12=_d_q12_i2(fl.ln2.weight, bl.ln2.weight),
                mu_chan_delta_q15=_d_mu_q15(fl.mu_chan_logit, bl.mu_chan_logit),
                w_rc=LowRankDeltaInt8.from_delta_f32(_np(fl.w_rc.weight) - _np(bl.w_rc.weight), r_layer),
                w_kc=LowRankDeltaInt8.from_delta_f32(_np(fl.w_kc.weight) - _np(bl.w_kc.weight), r_layer),
                w_vc=LowRankDeltaInt8.from_delta_f32(_np(fl.w_vc.weight) - _np(bl.w_vc.weight), r_layer),
            )
        )

    return TaskVectorInt8(
        name=name,
        vocab_size=base_model.vocab_size,
        d_model=base_model.d_model,
        d_ff=base_model.d_ff,
        n_layers=base_model.n_layers,
        r_layer=r_layer,
        r_embed=r_embed,
        embed_delta=embed_delta,
        ln_out_gamma_delta_q12=ln_out_d,
        head_bias_delta_q12=head_b_d,
        layers=layers,
    )


def merge_task_vectors_int8(
    base: HFRWKVWeightsInt8,
    weighted_tvs: Sequence[tuple[int, TaskVectorInt8]],
) -> HFRWKVWeightsInt8:
    """Pure-integer weight-space arithmetic: `W_eff = W_0 + sum_k (alpha_q8 / 256) * TV_k`.

    `alpha_q8` is signed Q8 integer (`256 = +1.0`, `128 = +0.5`, `-77 = -0.3` negation).
    Zero floating-point ops — bit-identical across x86_64, ARM64, and X6100 ARMv7!
    """
    if not weighted_tvs:
        return base

    for _a, tv in weighted_tvs:
        if (tv.vocab_size, tv.d_model, tv.d_ff, tv.n_layers) != (
            base.vocab_size,
            base.d_model,
            base.d_ff,
            base.n_layers,
        ):
            raise ValueError(f"TaskVector {tv.name!r} shape mismatch with base weights")

    def _merge_mat(
        w0_i8: np.ndarray,
        s0_q16: np.ndarray,
        deltas: list[tuple[int, LowRankDeltaInt8]],
    ) -> tuple[np.ndarray, np.ndarray]:
        d_acc = np.zeros(w0_i8.shape, dtype=np.int64)
        for a_q8, lr in deltas:
            if a_q8 != 0:
                d_acc += lr.reconstruct_q16_pure_int() * int(a_q8)
        if not np.any(d_acc):
            return w0_i8.copy(), s0_q16.copy()
        acc = w0_i8.astype(np.int64) * s0_q16[:, None].astype(np.int64) + (d_acc >> 8)
        return _requantize_q16_rows_pure_int(acc)

    def _merge_vec_i2(
        v0: np.ndarray,
        deltas: list[tuple[int, np.ndarray]],
        lo: int,
        hi: int,
    ) -> np.ndarray:
        d_acc = np.zeros(v0.shape, dtype=np.int64)
        for a_q8, dv in deltas:
            if a_q8 != 0:
                d_acc += dv.astype(np.int64) * int(a_q8)
        return np.clip(v0.astype(np.int64) + (d_acc >> 8), lo, hi).astype(np.int16)

    def _merge_vec_i4(v0: np.ndarray | None, deltas: list[tuple[int, np.ndarray]]) -> np.ndarray | None:
        if v0 is None:
            return None
        d_acc = np.zeros(v0.shape, dtype=np.int64)
        for a_q8, dv in deltas:
            if a_q8 != 0:
                d_acc += dv.astype(np.int64) * int(a_q8)
        return np.clip(v0.astype(np.int64) + (d_acc >> 8), -(1 << 30), (1 << 30) - 1).astype(np.int32)

    def _merge_ql(
        ql: QuantLinear,
        w_deltas: list[tuple[int, LowRankDeltaInt8]],
        b_deltas: list[tuple[int, np.ndarray]] | None = None,
    ) -> QuantLinear:
        wi8, sq16 = _merge_mat(ql.weight_i8, ql.scale_q16, w_deltas)
        bq12 = _merge_vec_i4(ql.bias_q12, b_deltas) if (b_deltas is not None and ql.bias_q12 is not None) else ql.bias_q12
        return QuantLinear(weight_i8=wi8, scale_q16=sq16, bias_q12=bq12)

    emb_i8, emb_s = _merge_mat(
        base.embed_i8, base.embed_scale_q16, [(a, tv.embed_delta) for a, tv in weighted_tvs]
    )
    ln_out = _merge_vec_i2(
        base.ln_out_gamma_q12,
        [(a, tv.ln_out_gamma_delta_q12) for a, tv in weighted_tvs],
        -32767,
        32767,
    )
    head_b = _merge_vec_i4(
        base.head_bias_q12,
        [(a, tv.head_bias_delta_q12) for a, tv in weighted_tvs],
    )
    assert head_b is not None

    merged_layers: list[HFRWKVLayerInt8] = []
    for li, bly in enumerate(base.layers):
        merged_layers.append(
            HFRWKVLayerInt8(
                ln1_gamma_q12=_merge_vec_i2(
                    bly.ln1_gamma_q12, [(a, tv.layers[li].ln1_gamma_delta_q12) for a, tv in weighted_tvs], -32767, 32767
                ),
                mu_time_q15=_merge_vec_i2(
                    bly.mu_time_q15, [(a, tv.layers[li].mu_time_delta_q15) for a, tv in weighted_tvs], 0, Q15_MAX
                ),
                w_a=_merge_ql(
                    bly.w_a,
                    [(a, tv.layers[li].w_a) for a, tv in weighted_tvs],
                    [(a, tv.layers[li].b_a_delta_q12) for a, tv in weighted_tvs],
                ),
                w_i=_merge_ql(
                    bly.w_i,
                    [(a, tv.layers[li].w_i) for a, tv in weighted_tvs],
                    [(a, tv.layers[li].b_i_delta_q12) for a, tv in weighted_tvs],
                ),
                w_g=_merge_ql(
                    bly.w_g,
                    [(a, tv.layers[li].w_g) for a, tv in weighted_tvs],
                    [(a, tv.layers[li].b_g_delta_q12) for a, tv in weighted_tvs],
                ),
                w_v=_merge_ql(
                    bly.w_v,
                    [(a, tv.layers[li].w_v) for a, tv in weighted_tvs],
                    [(a, tv.layers[li].b_v_delta_q12) for a, tv in weighted_tvs],
                ),
                w_o=_merge_ql(bly.w_o, [(a, tv.layers[li].w_o) for a, tv in weighted_tvs]),
                ln2_gamma_q12=_merge_vec_i2(
                    bly.ln2_gamma_q12, [(a, tv.layers[li].ln2_gamma_delta_q12) for a, tv in weighted_tvs], -32767, 32767
                ),
                mu_chan_q15=_merge_vec_i2(
                    bly.mu_chan_q15, [(a, tv.layers[li].mu_chan_delta_q15) for a, tv in weighted_tvs], 0, Q15_MAX
                ),
                w_rc=_merge_ql(bly.w_rc, [(a, tv.layers[li].w_rc) for a, tv in weighted_tvs]),
                w_kc=_merge_ql(bly.w_kc, [(a, tv.layers[li].w_kc) for a, tv in weighted_tvs]),
                w_vc=_merge_ql(bly.w_vc, [(a, tv.layers[li].w_vc) for a, tv in weighted_tvs]),
            )
        )

    return HFRWKVWeightsInt8(
        vocab_size=base.vocab_size,
        d_model=base.d_model,
        d_ff=base.d_ff,
        n_layers=base.n_layers,
        embed_i8=emb_i8,
        embed_scale_q16=emb_s,
        ln_out_gamma_q12=ln_out,
        head_bias_q12=head_b,
        layers=merged_layers,
    )
