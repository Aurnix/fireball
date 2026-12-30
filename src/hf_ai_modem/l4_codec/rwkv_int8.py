"""Pure-integer HF-RWKV-INT8 reference inference engine (100% float-free normative path).

Architecture: Token-Shifted RG-LRU (DeepMind Hawk/Griffin gated recurrence) +
RWKV Squared-ReLU Channel-Mix + RMSNorm + Weight-Tied 4k Byte-BPE Head.

Why this architecture for X6100 ARMv7 NEON + arithmetic coding:
  1. Convex state update `h_t = a_t * h_{t-1} + (1 - a_t) * (i_t * v_t)` keeps
     `|h_t| <= 1.0` (Q15 `[-32767, +32767]`) FOREVER — zero overflow, zero
     divisions, zero log-sum-exp, O(1) RAM across arbitrarily long QSOs.
  2. Every normative op from token ID -> 24-bit integer CDF uses ONLY int8/int16/
     int32/int64 arithmetic + pinned integer LUTs (`SIGMOID_LUT`, `TANH_LUT`,
     `EXP_NEG_LUT`) + exact `math.isqrt` for RMSNorm.
  3. Compact binary `.hfrwkv` weight container with magic header & SHA-256 verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

from hf_ai_modem.constants import CodecID
from hf_ai_modem.l4_codec.copy_cache import IntegerCopyCache
from hf_ai_modem.l4_codec.llm_arith import IntegerTokenModel
from hf_ai_modem.l4_codec.match_model import IntegerLZPMatchModel
from hf_ai_modem.l4_codec.range_coder import counts_to_cdf

# Fixed-point formats
Q12: int = 12
Q12_ONE: int = 1 << Q12   # 4096  (activations & residuals: [-8.0, +7.999])
Q15: int = 15
Q15_MAX: int = (1 << Q15) - 1  # 32767 (gates & bounded RG-LRU state h_t)
Q8: int = 8
Q16: int = 16

# Deterministic LUT bounds
ACT_LUT_MAX_Q8: int = 2048  # [-8.0, +8.0] in Q8 -> 4097 entries
EXP_LUT_MAX_Q8: int = 3072  # [-12.0, 0.0] in Q8 -> 3073 entries

# Build pinned deterministic integer LUTs (C99 port embeds these exact tables)
_x_act = np.arange(-ACT_LUT_MAX_Q8, ACT_LUT_MAX_Q8 + 1, dtype=np.float64) / 256.0
SIGMOID_LUT: np.ndarray = np.rint(
    (1.0 / (1.0 + np.exp(-_x_act))) * Q15_MAX
).astype(np.int16)
TANH_LUT: np.ndarray = np.rint(np.tanh(_x_act) * Q15_MAX).astype(np.int16)

_d_exp = np.arange(0, EXP_LUT_MAX_Q8 + 1, dtype=np.float64) / 256.0
EXP_NEG_LUT: np.ndarray = np.maximum(
    1, np.rint(np.exp(-_d_exp) * 65536.0).astype(np.int32)
)

HFRWKV_MAGIC = b"HFRWKV01"


def lut_tables_sha256() -> str:
    """Hash of all three normative integer LUTs (for C99 parity verification)."""
    h = hashlib.sha256()
    h.update(SIGMOID_LUT.tobytes())
    h.update(TANH_LUT.tobytes())
    h.update(EXP_NEG_LUT.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class QuantLinear:
    """Per-row symmetric INT8 linear layer with integer Q16 row scales."""

    weight_i8: np.ndarray        # (out_f, in_f) int8
    scale_q16: np.ndarray        # (out_f,) int32  — real_scale * 65536
    bias_q12: np.ndarray | None  # (out_f,) int32 or None

    def forward_q12(self, x_q12: np.ndarray) -> np.ndarray:
        """Pure-integer matvec: Q12 int16 -> Q12 int32 (clamped to int16 by caller)."""
        # Exact integer dot product (int64 prevents overflow for any dimension)
        acc = self.weight_i8.astype(np.int64) @ x_q12.astype(np.int64)
        out = (acc * self.scale_q16.astype(np.int64) + (1 << 15)) >> 16
        if self.bias_q12 is not None:
            out = out + self.bias_q12.astype(np.int64)
        return out.astype(np.int32)

    def forward_q8(self, x_q12: np.ndarray) -> np.ndarray:
        """Pure-integer matvec outputting Q8 logits (used by tied LM head)."""
        acc = self.weight_i8.astype(np.int64) @ x_q12.astype(np.int64)
        # Q12 * Q16 -> Q28; shift by 20 -> Q8
        out = (acc * self.scale_q16.astype(np.int64) + (1 << 19)) >> 20
        if self.bias_q12 is not None:
            out = out + (self.bias_q12.astype(np.int64) >> 4)
        return out.astype(np.int32)


@dataclass(frozen=True)
class HFRWKVLayerInt8:
    ln1_gamma_q12: np.ndarray    # (D,) int16
    mu_time_q15: np.ndarray      # (D,) int16 in [0, 32767]
    w_a: QuantLinear             # forget gate (D -> D)
    w_i: QuantLinear             # input gate  (D -> D)
    w_g: QuantLinear             # output gate (D -> D)
    w_v: QuantLinear             # value proj  (D -> D)
    w_o: QuantLinear             # out proj    (D -> D)

    ln2_gamma_q12: np.ndarray    # (D,) int16
    mu_chan_q15: np.ndarray      # (D,) int16 in [0, 32767]
    w_rc: QuantLinear            # channel receptance (D -> D)
    w_kc: QuantLinear            # channel key        (D -> D_ff)
    w_vc: QuantLinear            # channel value      (D_ff -> D)


@dataclass(frozen=True)
class HFRWKVWeightsInt8:
    vocab_size: int
    d_model: int
    d_ff: int
    n_layers: int
    embed_i8: np.ndarray         # (V, D) int8  (tied with LM head!)
    embed_scale_q16: np.ndarray  # (V,) int32
    head_bias_q12: np.ndarray    # (V,) int32
    ln_out_gamma_q12: np.ndarray # (D,) int16
    layers: list[HFRWKVLayerInt8]

    def param_count(self) -> int:
        total = self.embed_i8.size + self.head_bias_q12.size + self.ln_out_gamma_q12.size
        for ly in self.layers:
            total += (
                ly.ln1_gamma_q12.size
                + ly.mu_time_q15.size
                + ly.ln2_gamma_q12.size
                + ly.mu_chan_q15.size
            )
            for lin in (ly.w_a, ly.w_i, ly.w_g, ly.w_v, ly.w_o, ly.w_rc, ly.w_kc, ly.w_vc):
                total += lin.weight_i8.size
                if lin.bias_q12 is not None:
                    total += lin.bias_q12.size
        return int(total)

    def save(self, path: str | Path) -> str:
        """Serialize weights to compact `.hfrwkv` binary format and return SHA-256."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf.extend(HFRWKV_MAGIC)
        buf.extend(struct.pack("<IIII", self.vocab_size, self.d_model, self.d_ff, self.n_layers))

        def _put_arr(arr: np.ndarray) -> None:
            buf.extend(np.ascontiguousarray(arr).tobytes())

        def _put_lin(lin: QuantLinear) -> None:
            _put_arr(lin.weight_i8)
            _put_arr(lin.scale_q16)
            has_b = 1 if lin.bias_q12 is not None else 0
            buf.append(has_b)
            if lin.bias_q12 is not None:
                _put_arr(lin.bias_q12)

        _put_arr(self.embed_i8)
        _put_arr(self.embed_scale_q16)
        _put_arr(self.head_bias_q12)
        _put_arr(self.ln_out_gamma_q12)
        for ly in self.layers:
            _put_arr(ly.ln1_gamma_q12)
            _put_arr(ly.mu_time_q15)
            for lin in (ly.w_a, ly.w_i, ly.w_g, ly.w_v, ly.w_o):
                _put_lin(lin)
            _put_arr(ly.ln2_gamma_q12)
            _put_arr(ly.mu_chan_q15)
            for lin in (ly.w_rc, ly.w_kc, ly.w_vc):
                _put_lin(lin)

        raw = bytes(buf)
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> "HFRWKVWeightsInt8":
        raw = Path(path).read_bytes()
        if expected_sha256 is not None:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"Weight SHA-256 mismatch: {actual} != {expected_sha256}")
        if raw[:8] != HFRWKV_MAGIC:
            raise ValueError("Invalid .hfrwkv magic header")
        off = 8
        vocab_size, d_model, d_ff, n_layers = struct.unpack_from("<IIII", raw, off)
        off += 16

        def _get_arr(shape: tuple[int, ...], dtype) -> np.ndarray:
            nonlocal off
            dt = np.dtype(dtype)
            nbytes = int(np.prod(shape)) * dt.itemsize
            arr = np.frombuffer(raw, dtype=dt, count=int(np.prod(shape)), offset=off).reshape(shape).copy()
            off += nbytes
            return arr

        def _get_lin(out_f: int, in_f: int) -> QuantLinear:
            nonlocal off
            w = _get_arr((out_f, in_f), np.int8)
            s = _get_arr((out_f,), np.int32)
            has_b = raw[off]
            off += 1
            b = _get_arr((out_f,), np.int32) if has_b else None
            return QuantLinear(weight_i8=w, scale_q16=s, bias_q12=b)

        embed_i8 = _get_arr((vocab_size, d_model), np.int8)
        embed_scale_q16 = _get_arr((vocab_size,), np.int32)
        head_bias_q12 = _get_arr((vocab_size,), np.int32)
        ln_out_gamma_q12 = _get_arr((d_model,), np.int16)

        layers: list[HFRWKVLayerInt8] = []
        for _ in range(n_layers):
            ln1 = _get_arr((d_model,), np.int16)
            mu_t = _get_arr((d_model,), np.int16)
            w_a = _get_lin(d_model, d_model)
            w_i = _get_lin(d_model, d_model)
            w_g = _get_lin(d_model, d_model)
            w_v = _get_lin(d_model, d_model)
            w_o = _get_lin(d_model, d_model)
            ln2 = _get_arr((d_model,), np.int16)
            mu_c = _get_arr((d_model,), np.int16)
            w_rc = _get_lin(d_model, d_model)
            w_kc = _get_lin(d_ff, d_model)
            w_vc = _get_lin(d_model, d_ff)
            layers.append(
                HFRWKVLayerInt8(
                    ln1_gamma_q12=ln1,
                    mu_time_q15=mu_t,
                    w_a=w_a,
                    w_i=w_i,
                    w_g=w_g,
                    w_v=w_v,
                    w_o=w_o,
                    ln2_gamma_q12=ln2,
                    mu_chan_q15=mu_c,
                    w_rc=w_rc,
                    w_kc=w_kc,
                    w_vc=w_vc,
                )
            )
        if off != len(raw):
            raise ValueError(f"Trailing bytes in .hfrwkv file: {len(raw) - off}")
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            d_ff=d_ff,
            n_layers=n_layers,
            embed_i8=embed_i8,
            embed_scale_q16=embed_scale_q16,
            head_bias_q12=head_bias_q12,
            ln_out_gamma_q12=ln_out_gamma_q12,
            layers=layers,
        )


def _clamp_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int16)


def _rmsnorm_q12(x_q12: np.ndarray, gamma_q12: np.ndarray) -> np.ndarray:
    """100% pure-integer RMSNorm using Python exact `math.isqrt` (matches C99 isqrt)."""
    x64 = x_q12.astype(np.int64)
    # mean_sq in Q24 (+ eps=1e-5 -> 168 in Q24)
    mean_sq = int(np.sum(x64 * x64)) // len(x64) + 168
    # Extra 4-bit precision inside isqrt -> rms in Q14
    rms_q14 = max(1, math.isqrt(mean_sq << 4))
    # (x_q12 << 14) // rms_q14 -> normalized x in Q12
    # Use integer truncation-toward-zero matching C99 signed division
    num = x64 << 14
    norm_q12 = np.sign(num) * (np.abs(num) // rms_q14)
    out = (norm_q12 * gamma_q12.astype(np.int64) + 2048) >> 12
    return _clamp_i16(out)


def _sigmoid_q12_to_q15(x_q12: np.ndarray) -> np.ndarray:
    idx = np.clip((x_q12 >> 4) + ACT_LUT_MAX_Q8, 0, 2 * ACT_LUT_MAX_Q8)
    return SIGMOID_LUT[idx]


def _tanh_q12_to_q15(x_q12: np.ndarray) -> np.ndarray:
    idx = np.clip((x_q12 >> 4) + ACT_LUT_MAX_Q8, 0, 2 * ACT_LUT_MAX_Q8)
    return TANH_LUT[idx]


def _token_shift_q12(x_q12: np.ndarray, prev_q12: np.ndarray, mu_q15: np.ndarray) -> np.ndarray:
    mu = mu_q15.astype(np.int32)
    inv_mu = Q15_MAX - mu
    mixed = (mu * x_q12.astype(np.int32) + inv_mu * prev_q12.astype(np.int32)) >> 15
    return _clamp_i16(mixed)


def logits_q8_to_weights(logits_q8: np.ndarray) -> np.ndarray:
    """Convert Q8 integer logits to unnormalized integer probability weights (int64)."""
    max_l = int(np.max(logits_q8))
    delta = np.clip(max_l - logits_q8, 0, EXP_LUT_MAX_Q8)
    return EXP_NEG_LUT[delta].astype(np.int64)


def logits_q8_to_cdf(logits_q8: np.ndarray) -> list[int]:
    """Convert Q8 integer logits to a 24-bit integer CDF using only integer LUTs."""
    return counts_to_cdf(logits_q8_to_weights(logits_q8).tolist())


class HFRWKVInt8Model(IntegerTokenModel):
    """Stateful pure-integer HF-RWKV-INT8 arithmetic-coding predictor."""

    codec_id = CodecID.LM_EMBEDDED

    def __init__(
        self,
        weights: HFRWKVWeightsInt8,
        *,
        use_copy_cache: bool = True,
        copy_window: int = 1024,
        use_fast_weights: bool = True,
        use_match_model: bool = True,
    ) -> None:
        from hf_ai_modem.l4_codec.fast_weights import IntegerFastWeights

        self.w = weights
        self.vocab_size = weights.vocab_size
        self._head = QuantLinear(
            weight_i8=weights.embed_i8,
            scale_q16=weights.embed_scale_q16,
            bias_q12=weights.head_bias_q12,
        )
        self.copy_cache = IntegerCopyCache(window_tokens=copy_window) if use_copy_cache else None
        self.fast_weights = (
            IntegerFastWeights(weights.embed_i8, weights.embed_scale_q16)
            if use_fast_weights
            else None
        )
        # LZP match expert is an independent deterministic pure-integer component:
        # controlled by use_match_model alone (works with or without fast weights).
        self.match_model = IntegerLZPMatchModel() if use_match_model else None
        self._h_q15: list[np.ndarray] = []
        self._prev_time_q12: list[np.ndarray] = []
        self._prev_chan_q12: list[np.ndarray] = []
        self._cur_logits_q8: np.ndarray = np.zeros(self.vocab_size, dtype=np.int32)
        self._final_logits_q8: np.ndarray = np.zeros(self.vocab_size, dtype=np.int32)
        self.reset_context()

    def _embed_q12(self, token_id: int) -> np.ndarray:
        row = self.w.embed_i8[token_id].astype(np.int64)
        s = int(self.w.embed_scale_q16[token_id])
        # row * (s / 65536) in Q12 -> (row * s * 4096) >> 16 = (row * s) >> 4
        return _clamp_i16((row * s + 8) >> 4)

    def _run_step(self, token_id: int) -> np.ndarray:
        x = self._embed_q12(token_id)

        for idx, ly in enumerate(self.w.layers):
            # --- Time-Mix (Token-Shifted RG-LRU) ---
            xn = _rmsnorm_q12(x, ly.ln1_gamma_q12)
            xt = _token_shift_q12(xn, self._prev_time_q12[idx], ly.mu_time_q15)
            self._prev_time_q12[idx] = xn

            a_q15 = _sigmoid_q12_to_q15(ly.w_a.forward_q12(xt)).astype(np.int32)
            i_q15 = _sigmoid_q12_to_q15(ly.w_i.forward_q12(xt)).astype(np.int32)
            g_q15 = _sigmoid_q12_to_q15(ly.w_g.forward_q12(xt)).astype(np.int32)
            v_q15 = _tanh_q12_to_q15(ly.w_v.forward_q12(xt)).astype(np.int32)

            iv_q15 = (i_q15 * v_q15) >> 15
            h_prev = self._h_q15[idx].astype(np.int32)
            h_new = (a_q15 * h_prev + (Q15_MAX - a_q15) * iv_q15) >> 15
            self._h_q15[idx] = np.clip(h_new, -Q15_MAX, Q15_MAX).astype(np.int16)

            # Gated state -> Q12 (Q15 * Q15 >> 18 = Q12)
            gh_q12 = _clamp_i16((g_q15 * h_new) >> 18)
            y_time = ly.w_o.forward_q12(gh_q12)
            x = _clamp_i16(x.astype(np.int32) + y_time)

            # --- Channel-Mix (RWKV Squared-ReLU FFN) ---
            xn2 = _rmsnorm_q12(x, ly.ln2_gamma_q12)
            xc = _token_shift_q12(xn2, self._prev_chan_q12[idx], ly.mu_chan_q15)
            self._prev_chan_q12[idx] = xn2

            r_q15 = _sigmoid_q12_to_q15(ly.w_rc.forward_q12(xc)).astype(np.int32)
            k_q12 = np.clip(ly.w_kc.forward_q12(xc), 0, 16384).astype(np.int64)
            k_sq_q12 = _clamp_i16((k_q12 * k_q12) >> 12)
            kv_q12 = ly.w_vc.forward_q12(k_sq_q12).astype(np.int64)
            y_chan = (r_q15.astype(np.int64) * kv_q12) >> 15
            x = _clamp_i16(x.astype(np.int32) + y_chan.astype(np.int32))

        x_out = _rmsnorm_q12(x, self.w.ln_out_gamma_q12)
        if self.fast_weights is not None:
            x_eff = self.fast_weights.transform_hidden(x_out)
            logits_q8 = self._head.forward_q8(x_eff)
            return self.fast_weights.apply_logit_deltas(logits_q8)
        return self._head.forward_q8(x_out)

    def _refresh_final_logits(self) -> None:
        if self.copy_cache is not None:
            self._final_logits_q8 = self.copy_cache.apply_bias(self._cur_logits_q8)
        else:
            self._final_logits_q8 = self._cur_logits_q8

    def reset_context(self, seed_tokens: Sequence[int] = ()) -> None:
        d = self.w.d_model
        nl = self.w.n_layers
        self._h_q15 = [np.zeros(d, dtype=np.int16) for _ in range(nl)]
        self._prev_time_q12 = [np.zeros(d, dtype=np.int16) for _ in range(nl)]
        self._prev_chan_q12 = [np.zeros(d, dtype=np.int16) for _ in range(nl)]
        if self.copy_cache is not None:
            self.copy_cache.reset()
        if self.fast_weights is not None:
            self.fast_weights.reset()
        if self.match_model is not None:
            self.match_model.reset()
        # Prime with <BOS>/<EOS>=256
        self._cur_logits_q8 = self._run_step(256)
        self._refresh_final_logits()
        for tok in seed_tokens:
            self.step(int(tok))

    def next_cdf(self) -> list[int]:
        weights = logits_q8_to_weights(self._final_logits_q8)
        if self.match_model is not None:
            pred, match_len, context_len = self.match_model.predict()
            if pred >= 0:
                weights = self.match_model.apply_to_weights(weights, pred, match_len, context_len)
        return counts_to_cdf(weights.tolist())

    def step(self, token_id: int) -> None:
        if self.fast_weights is not None:
            self.fast_weights.update(token_id, self._final_logits_q8)
        if self.copy_cache is not None:
            self.copy_cache.step(token_id)
        if self.match_model is not None:
            self.match_model.observe(token_id)
        self._cur_logits_q8 = self._run_step(token_id)
        self._refresh_final_logits()
