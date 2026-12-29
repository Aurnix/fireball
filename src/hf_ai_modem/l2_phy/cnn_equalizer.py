"""Phase 4 Stage 2: INT8 2D-CNN Turbo Equalizer & BCE-Calibrated LLR Refiner (< 120k params).

Design:
  - Operates on the 2D time-symbol resource grid `(n_blocks, 84)` of each UW-SC-FDE subframe.
  - Combines physics-based Soft-ISI Cancellation (on Turbo iterations >= 1, when LDPC extrinsic
    LLRs are fed back after a CRC failure) with a lightweight depthwise-separable 2D-CNN
    (`~36k` params, `< 40 KB` INT8) predicting calibrated residual soft LLRs.
  - Zero-initialized residual output head guarantees step-0 parity with our strong Phase 3
    noise-whitened MMSE baseline, and BCE loss directly maximizes LDPC mutual information.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn as nn

from hf_ai_modem.constants import SCFDE_BLOCK_SYMS, SCFDE_DATA_SYMS
from hf_ai_modem.l2_phy.sc_fde_tx import (
    apsk_constellation,
    cp_chu_unique_word,
    demap_symbols_to_llrs,
)

HFCNN2_MAGIC = b"HFCNN2D1"
MAX_BITS_PER_SYM = 4  # Covers BPSK (1), QPSK (2), 8PSK (3), 16-APSK (4)


def soft_expected_symbols(
    ext_llrs: np.ndarray,
    modulation: str,
    n_syms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert LDPC extrinsic bit LLRs (+ => bit 0) into soft expected complex symbols & variances.

    Returns `(s_mean, s_var)` each of shape `(n_syms,)` — used for physics Soft-ISI
    Cancellation on Turbo iterations 1..K!
    """
    key = modulation.lower()
    pts = apsk_constellation(modulation)
    m = len(pts)
    m_bits = int(round(np.log2(m)))
    needed = n_syms * m_bits
    llrs = np.zeros(needed, dtype=np.float64)
    take = min(len(ext_llrs), needed)
    llrs[:take] = np.clip(ext_llrs[:take], -18.0, 18.0)
    bit_l = llrs.reshape(n_syms, m_bits)

    # Exact bit probabilities: P(b=0) = sigmoid(L), P(b=1) = sigmoid(-L)
    p0 = 1.0 / (1.0 + np.exp(-bit_l))
    p1 = 1.0 - p0

    # Symbol probabilities across the M constellation points: (n_syms, M)
    labels = np.arange(m, dtype=np.int32)
    sym_p = np.ones((n_syms, m), dtype=np.float64)
    for bp in range(m_bits):
        shift = m_bits - 1 - bp
        is0 = ((labels >> shift) & 1) == 0
        sym_p *= np.where(is0[None, :], p0[:, bp : bp + 1], p1[:, bp : bp + 1])

    s_mean = (sym_p @ pts.astype(np.complex128)).astype(np.complex64)
    s_pow = (sym_p @ (np.abs(pts) ** 2)).astype(np.float32)
    s_var = np.maximum(0.0, s_pow - (np.abs(s_mean) ** 2)).astype(np.float32)

    # Re-apply TX phase rotation (pi/2-BPSK or pi/4-QPSK) so s_mean lives in transmitted domain!
    if key == "pi/2-bpsk":
        s_mean = (s_mean * np.exp(1j * (np.pi / 2.0) * np.arange(n_syms))).astype(np.complex64)
    elif key == "pi/4-qpsk":
        s_mean = (s_mean * np.exp(1j * (np.pi / 4.0) * np.arange(n_syms))).astype(np.complex64)
    return s_mean, s_var


def soft_ic_mmse_turbo_block(
    rx_blk: np.ndarray,
    h_freq: np.ndarray,
    noise_psd: np.ndarray,
    s_prior_data: np.ndarray,
    s_var_data: np.ndarray,
    *,
    uw_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Physics Soft-Interference-Cancellation MMSE FDE for one UW-SC-FDE block!

    Subtracts the known multipath echo of already-confident symbols (`s_prior_data` +
    known trailing UW) in frequency domain, equalizes the residual using the reduced
    posterior symbol variance `v_bar`, and restores the exact extrinsic symbol estimate
    `s_ext = s_prior + (x_eq_res / mu)`.
    """
    uw = cp_chu_unique_word() if uw_ref is None else uw_ref
    n_data = len(s_prior_data)
    s_prior = np.concatenate([s_prior_data, uw]).astype(np.complex64)
    # Average residual data symbol variance across block (UW variance == 0!)
    v_bar = max(float(np.mean(s_var_data)), 0.02)

    Y = np.fft.fft(rx_blk)
    S_p = np.fft.fft(s_prior)
    # Residual received signal after cancelling soft-known ISI
    Y_res = Y - h_freq * S_p

    h2 = (np.abs(h_freq) ** 2).astype(np.float64)
    denom = v_bar * h2 + np.maximum(noise_psd, 1e-9)
    W = np.conj(h_freq) / denom
    mu = max(float(np.mean(h2 / denom)), 0.05)

    res_eq = np.fft.ifft(Y_res * W).astype(np.complex64)
    # Extrinsic soft-IC symbol estimate (unbiased: E[s_ext | s_k] = s_k!)
    s_ext = (s_prior[:n_data] + res_eq[:n_data] / np.float32(mu)).astype(np.complex64)
    # Effective post-SIC noise variance strictly shrinks as v_bar -> 0!
    eff_nv = max((1.0 - v_bar * mu) / max(mu, 1e-4), 1e-3)
    return s_ext, float(eff_nv)


def build_equalizer_grid_features(
    eq_syms: np.ndarray,
    rx_data_syms: np.ndarray,
    h_time_grid: np.ndarray,
    eff_nv_blocks: np.ndarray,
    base_llrs_grid: np.ndarray,
    prior_llrs_grid: np.ndarray | None,
    *,
    n_blocks: int,
    m_bits: int,
) -> np.ndarray:
    """Build 14-channel 2D resource-grid feature tensor `(14, n_blocks, 84)`.

    Channels:
      0..1  : Re/Im of equalized symbol (MMSE or Soft-IC MMSE)
      2..3  : Re/Im of raw received symbol
      4..5  : Re/Im of dominant channel tap h[0] and secondary multipath energy |h[1:]|
      6     : log(eff_nv) per block
      7     : normalized modulation order (m_bits / 4.0)
      8..11 : scaled classical/SIC base LLRs (tanh(L / 6), padded to 4 channels)
      12..13: mean confidence & turbo-active indicator (0 on iter 0, 1 on turbo iters)
    """
    eq_2d = eq_syms.reshape(n_blocks, SCFDE_DATA_SYMS)
    rx_2d = rx_data_syms.reshape(n_blocks, SCFDE_DATA_SYMS)

    h0 = h_time_grid[:, 0]  # (n_blocks,)
    h_mp = np.sqrt(np.sum(np.abs(h_time_grid[:, 1:]) ** 2, axis=1) + 1e-9).astype(np.float32)

    feats = np.zeros((14, n_blocks, SCFDE_DATA_SYMS), dtype=np.float32)
    feats[0] = np.clip(eq_2d.real, -4.0, 4.0)
    feats[1] = np.clip(eq_2d.imag, -4.0, 4.0)
    feats[2] = np.clip(rx_2d.real, -4.0, 4.0)
    feats[3] = np.clip(rx_2d.imag, -4.0, 4.0)
    feats[4] = np.clip(np.abs(h0), 0.0, 4.0)[:, None]
    feats[5] = np.clip(h_mp, 0.0, 4.0)[:, None]
    feats[6] = np.clip(np.log(np.maximum(eff_nv_blocks, 1e-4)), -6.0, 4.0)[:, None]
    feats[7] = float(m_bits) / 4.0

    # Base LLRs padded to 4 channels
    for bp in range(min(m_bits, MAX_BITS_PER_SYM)):
        feats[8 + bp] = np.tanh(base_llrs_grid[:, :, bp] / 6.0)

    if prior_llrs_grid is not None:
        feats[12] = np.mean(np.tanh(np.abs(prior_llrs_grid) / 6.0), axis=2)
        feats[13] = 1.0
    return feats


class _DSResBlock2D(nn.Module):
    def __init__(self, channels: int, dil_t: int = 1, dil_s: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=(dil_t, dil_s),
            dilation=(dil_t, dil_s),
            groups=channels,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.act(self.dw(x)))


class TurboEqualizer2DCNNTorch(nn.Module):
    """Lightweight depthwise-separable 2D-CNN residual LLR refiner (~24k params, <120k budget)."""

    def __init__(
        self,
        in_channels: int = 14,
        channels: int = 48,
        dilations: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 2), (1, 4)),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.dilations = dilations
        self.stem = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        self.stem_act = nn.ReLU6(inplace=True)
        self.blocks = nn.ModuleList([_DSResBlock2D(channels, dt, ds) for dt, ds in dilations])
        self.head = nn.Conv2d(channels, MAX_BITS_PER_SYM, kernel_size=1)
        # Learnable global LLR calibration scale (starts at 1.0; head starts at 0.0)
        self.llr_scale = nn.Parameter(torch.ones(MAX_BITS_PER_SYM))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, feats: torch.Tensor, base_llrs: torch.Tensor) -> torch.Tensor:
        """Args: feats `(B, 14, H, W)`, base_llrs `(B, 4, H, W)` -> calibrated LLRs `(B, 4, H, W)`."""
        h = self.stem_act(self.stem(feats))
        for blk in self.blocks:
            h = blk(h)
        delta = self.head(h)
        scale = self.llr_scale.view(1, MAX_BITS_PER_SYM, 1, 1)
        return scale * base_llrs + delta


def _quantize_conv2d(mod: nn.Conv2d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = mod.weight.detach().cpu().float().numpy()  # (oc, ic/g, kh, kw)
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.max(np.abs(flat), axis=1) / 127.0, 1e-7).astype(np.float32)
    w_i8 = np.clip(np.rint(w / scale[:, None, None, None]), -127, 127).astype(np.int8)
    b = (
        mod.bias.detach().cpu().float().numpy().astype(np.float32)
        if mod.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    return w_i8, scale, b


def _conv2d_np(
    x: np.ndarray,
    w_i8: np.ndarray,
    scale: np.ndarray,
    bias: np.ndarray,
    *,
    dil_t: int = 1,
    dil_s: int = 1,
    groups: int = 1,
) -> np.ndarray:
    """Fast vectorized INT8-weight Conv2D in NumPy (zero PyTorch dependency at runtime)."""
    w = w_i8.astype(np.float32) * scale[:, None, None, None]
    oc, icg, kh, kw = w.shape
    _, h, wd = x.shape
    if kh == 1 and kw == 1 and groups == 1:
        # 1x1 pointwise -> single BLAS GEMM!
        y = (w[:, :, 0, 0] @ x.reshape(icg, h * wd)).reshape(oc, h, wd)
        return y + bias[:, None, None]

    pt = ((kh - 1) * dil_t) // 2
    ps = ((kw - 1) * dil_s) // 2
    xp = np.pad(x, ((0, 0), (pt, pt), (ps, ps)), mode="constant")
    out = np.broadcast_to(bias[:, None, None], (oc, h, wd)).copy()
    if groups == oc and icg == 1:
        for i in range(kh):
            ot = i * dil_t
            for j in range(kw):
                os_ = j * dil_s
                out += w[:, 0, i, j][:, None, None] * xp[:, ot : ot + h, os_ : os_ + wd]
        return out

    # Small 3x3 stem conv
    for i in range(kh):
        ot = i * dil_t
        for j in range(kw):
            os_ = j * dil_s
            sl = xp[:, ot : ot + h, os_ : os_ + wd].reshape(icg, h * wd)
            out += (w[:, :, i, j] @ sl).reshape(oc, h, wd)
    return out


@dataclass
class _QuantConv2DLayer:
    w_i8: np.ndarray
    scale: np.ndarray
    bias: np.ndarray
    dil_t: int
    dil_s: int
    groups: int


class TurboEqualizer2DCNN:
    """INT8-quantized Stage 2 2D-CNN Turbo Equalizer & LLR Refiner."""

    max_params: int = 120_000

    def __init__(
        self,
        in_channels: int,
        channels: int,
        dilations: tuple[tuple[int, int], ...],
        stem: _QuantConv2DLayer,
        blocks: list[tuple[_QuantConv2DLayer, _QuantConv2DLayer]],
        head: _QuantConv2DLayer,
        llr_scale: np.ndarray,
    ) -> None:
        self.in_channels = in_channels
        self.channels = channels
        self.dilations = dilations
        self.stem = stem
        self.blocks = blocks
        self.head = head
        self.llr_scale = llr_scale.astype(np.float32)

    def param_count(self) -> int:
        tot = (
            self.stem.w_i8.size
            + self.stem.bias.size
            + self.head.w_i8.size
            + self.head.bias.size
            + self.llr_scale.size
        )
        for dw, pw in self.blocks:
            tot += dw.w_i8.size + dw.bias.size + pw.w_i8.size + pw.bias.size
        return int(tot)

    @classmethod
    def from_torch(cls, model: TurboEqualizer2DCNNTorch) -> "TurboEqualizer2DCNN":
        sw, ss, sb = _quantize_conv2d(model.stem)
        stem = _QuantConv2DLayer(sw, ss, sb, dil_t=1, dil_s=1, groups=1)
        blocks: list[tuple[_QuantConv2DLayer, _QuantConv2DLayer]] = []
        for blk, (dt, ds) in zip(model.blocks, model.dilations):
            dww, dws, dwb = _quantize_conv2d(blk.dw)
            pww, pws, pwb = _quantize_conv2d(blk.pw)
            blocks.append(
                (
                    _QuantConv2DLayer(dww, dws, dwb, dil_t=dt, dil_s=ds, groups=model.channels),
                    _QuantConv2DLayer(pww, pws, pwb, dil_t=1, dil_s=1, groups=1),
                )
            )
        hw, hs, hb = _quantize_conv2d(model.head)
        head = _QuantConv2DLayer(hw, hs, hb, dil_t=1, dil_s=1, groups=1)
        lscale = model.llr_scale.detach().cpu().float().numpy().copy()
        return cls(model.in_channels, model.channels, model.dilations, stem, blocks, head, lscale)

    def save(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf.extend(HFCNN2_MAGIC)
        buf.extend(struct.pack("<III", self.in_channels, self.channels, len(self.dilations)))
        for dt, ds in self.dilations:
            buf.extend(struct.pack("<II", dt, ds))
        buf.extend(np.ascontiguousarray(self.llr_scale).tobytes())

        def _put(ly: _QuantConv2DLayer) -> None:
            buf.extend(struct.pack("<IIIIIII", *ly.w_i8.shape, ly.dil_t, ly.dil_s, ly.groups))
            buf.extend(np.ascontiguousarray(ly.w_i8).tobytes())
            buf.extend(np.ascontiguousarray(ly.scale).tobytes())
            buf.extend(np.ascontiguousarray(ly.bias).tobytes())

        _put(self.stem)
        for dw, pw in self.blocks:
            _put(dw)
            _put(pw)
        _put(self.head)

        raw = bytes(buf)
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> "TurboEqualizer2DCNN":
        raw = Path(path).read_bytes()
        if expected_sha256 is not None:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"2D-CNN SHA-256 mismatch: {actual} != {expected_sha256}")
        if raw[:8] != HFCNN2_MAGIC:
            raise ValueError("Invalid 2D-CNN .hfcnn magic header")
        off = 8
        in_c, ch, n_blk = struct.unpack_from("<III", raw, off)
        off += 12
        dils = []
        for _ in range(n_blk):
            dils.append(struct.unpack_from("<II", raw, off))
            off += 8
        llr_scale = np.frombuffer(raw, dtype=np.float32, count=MAX_BITS_PER_SYM, offset=off).copy()
        off += 4 * MAX_BITS_PER_SYM

        def _get() -> _QuantConv2DLayer:
            nonlocal off
            oc, ic, kh, kw, dt, ds, grp = struct.unpack_from("<IIIIIII", raw, off)
            off += 28
            w_cnt = oc * ic * kh * kw
            w_i8 = np.frombuffer(raw, dtype=np.int8, count=w_cnt, offset=off).reshape(oc, ic, kh, kw).copy()
            off += w_cnt
            scale = np.frombuffer(raw, dtype=np.float32, count=oc, offset=off).copy()
            off += 4 * oc
            bias = np.frombuffer(raw, dtype=np.float32, count=oc, offset=off).copy()
            off += 4 * oc
            return _QuantConv2DLayer(w_i8, scale, bias, dil_t=dt, dil_s=ds, groups=grp)

        stem = _get()
        blocks = [(_get(), _get()) for _ in range(n_blk)]
        head = _get()
        return cls(in_c, ch, tuple(dils), stem, blocks, head, llr_scale)

    def refine_llrs(
        self,
        eq_syms: np.ndarray,
        rx_data_syms: np.ndarray,
        h_time_grid: np.ndarray,
        eff_nv_blocks: np.ndarray,
        base_llrs: np.ndarray,
        *,
        n_blocks: int,
        m_bits: int,
        n_coded_bits: int,
        prior_llrs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run INT8 2D-CNN to produce BCE-calibrated refined soft LLRs."""
        if m_bits > MAX_BITS_PER_SYM:
            return base_llrs
        total_grid_bits = n_blocks * SCFDE_DATA_SYMS * m_bits
        b_pad = np.zeros(total_grid_bits, dtype=np.float32)
        take = min(len(base_llrs), total_grid_bits)
        b_pad[:take] = base_llrs[:take]
        base_grid = b_pad.reshape(n_blocks, SCFDE_DATA_SYMS, m_bits)

        if prior_llrs is not None:
            p_pad = np.zeros(total_grid_bits, dtype=np.float32)
            ptake = min(len(prior_llrs), total_grid_bits)
            p_pad[:ptake] = prior_llrs[:ptake]
            prior_grid = p_pad.reshape(n_blocks, SCFDE_DATA_SYMS, m_bits)
        else:
            prior_grid = None

        feats = build_equalizer_grid_features(
            eq_syms,
            rx_data_syms,
            h_time_grid,
            eff_nv_blocks,
            base_grid,
            prior_grid,
            n_blocks=n_blocks,
            m_bits=m_bits,
        )

        h = np.clip(
            _conv2d_np(feats, self.stem.w_i8, self.stem.scale, self.stem.bias), 0.0, 6.0
        )
        for dw, pw in self.blocks:
            y = np.clip(
                _conv2d_np(
                    h,
                    dw.w_i8,
                    dw.scale,
                    dw.bias,
                    dil_t=dw.dil_t,
                    dil_s=dw.dil_s,
                    groups=dw.groups,
                ),
                0.0,
                6.0,
            )
            y = _conv2d_np(y, pw.w_i8, pw.scale, pw.bias)
            h = h + y
        delta = _conv2d_np(h, self.head.w_i8, self.head.scale, self.head.bias)  # (4, H, W)

        out_grid = np.empty((n_blocks, SCFDE_DATA_SYMS, m_bits), dtype=np.float32)
        for bp in range(m_bits):
            out_grid[:, :, bp] = self.llr_scale[bp] * base_grid[:, :, bp] + delta[bp]

        return np.clip(out_grid.reshape(-1)[:n_coded_bits], -35.0, 35.0)
