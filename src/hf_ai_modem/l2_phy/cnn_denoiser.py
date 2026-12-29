"""Phase 4 Stage 1: INT8 Depthwise-Separable 1D-CNN QRN/QRM Exciser (< 60k params).

Operates on raw 9.6 kHz complex baseband IQ *prior* to RRC matched filtering and
sync. Uses MAD-normalized scale-invariant features + Cauchy blanker prior so the
residual network starts at classical Cauchy performance and learns to excise
correlated atmospheric lightning bursts and real off-air FT8/CW/SSB QRM.

Architecture mirrors `siglab_cnn.c` on the X6100 (depthwise-separable Conv +
ReLU6 + symmetric per-channel INT8 weights) for direct ARMv7 NEON portability.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hf_ai_modem.l2_phy.classical_rx import cauchy_qrn_blanker

HFCNN1_MAGIC = b"HFCNN1D1"


def build_denoiser_features(iq: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Build 4-channel AGC-invariant feature tensor `(4, N)` from raw baseband IQ.

    Returns `(features_4xN, mad_sigma, cauchy_iq_norm)`.
    """
    mag = np.abs(iq).astype(np.float64)
    med = float(np.median(mag))
    sigma = max(med / 1.1774100225154747, 1e-6)

    iq_norm = (iq / np.float32(sigma)).astype(np.complex64)
    cauchy_iq, c_weights = cauchy_qrn_blanker(iq, return_weights=True)
    cauchy_norm = (cauchy_iq / np.float32(sigma)).astype(np.complex64)

    # Clamp raw normalized I/Q to [-12, 12] so +30 dB lightning spikes don't saturate ReLU6
    re_c = np.clip(iq_norm.real, -12.0, 12.0).astype(np.float32)
    im_c = np.clip(iq_norm.imag, -12.0, 12.0).astype(np.float32)
    log_env = np.log1p(np.abs(iq_norm)).astype(np.float32)
    feats = np.stack([re_c, im_c, log_env, c_weights.astype(np.float32)], axis=0)
    return feats, float(sigma), cauchy_norm


class _DSResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dw = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=channels
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.dw(x))
        y = self.pw(y)
        return x + y


class QRNExciser1DCNNTorch(nn.Module):
    """Lightweight residual dilated depthwise-separable 1D-CNN (~19k params, <60k budget).

    Receptive field with dilations (1, 2, 4, 8, 16) and k=7 is 193 samples (~20 ms @ 9.6 kHz),
    wide enough to separate keyed CW dits, FT8 tone walls, SSB voice formants, and correlated
    lightning bursts from the wideband 2.4 kHz UW-SC-FDE waveform.
    """

    def __init__(self, channels: int = 48, dilations: tuple[int, ...] = (1, 2, 4, 8, 16)) -> None:
        super().__init__()
        self.channels = channels
        self.dilations = dilations
        self.stem = nn.Conv1d(4, channels, kernel_size=5, padding=2)
        self.stem_act = nn.ReLU6(inplace=True)
        self.blocks = nn.ModuleList([_DSResBlock1D(channels, kernel_size=7, dilation=d) for d in dilations])
        self.head = nn.Conv1d(channels, 2, kernel_size=1)
        # Zero-init head so at step 0 output == Cauchy blanker baseline!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, feats: torch.Tensor, cauchy_ri: torch.Tensor) -> torch.Tensor:
        """Args: feats `(B, 4, N)`, cauchy_ri `(B, 2, N)` -> denoised `(B, 2, N)`."""
        h = self.stem_act(self.stem(feats))
        for blk in self.blocks:
            h = blk(h)
        # Predict residual correction on top of MAD-normalized Cauchy-blanked IQ
        return cauchy_ri + self.head(h)


def _quantize_conv_weights(mod: nn.Conv1d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = mod.weight.detach().cpu().float().numpy()  # (out_c, in_c/g, k)
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.max(np.abs(flat), axis=1) / 127.0, 1e-7).astype(np.float32)
    w_i8 = np.clip(np.rint(w / scale[:, None, None]), -127, 127).astype(np.int8)
    b = (
        mod.bias.detach().cpu().float().numpy().astype(np.float32)
        if mod.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    return w_i8, scale, b


def _conv1d_np(
    x: np.ndarray,
    w_i8: np.ndarray,
    scale: np.ndarray,
    bias: np.ndarray,
    *,
    dilation: int = 1,
    groups: int = 1,
) -> np.ndarray:
    """Fast vectorized INT8-weight Conv1D in NumPy (matches PyTorch `Conv1d` + dequant)."""
    w = (w_i8.astype(np.float32) * scale[:, None, None])
    out_c, in_cg, k = w.shape
    _, n = x.shape
    if k == 1 and groups == 1:
        # Pointwise 1x1 conv -> single BLAS GEMM!
        return (w[:, :, 0] @ x) + bias[:, None]

    pad = ((k - 1) * dilation) // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    out = np.broadcast_to(bias[:, None], (out_c, n)).copy()
    if groups == out_c and in_cg == 1:
        # Depthwise conv: O(C * k * N) vectorized slice-accumulate
        for tap in range(k):
            off = tap * dilation
            out += w[:, 0, tap : tap + 1] * xp[:, off : off + n]
        return out

    # General small stem conv (4 -> C, k=5)
    for tap in range(k):
        off = tap * dilation
        out += w[:, :, tap] @ xp[:, off : off + n]
    return out


@dataclass
class _QuantConv1DLayer:
    w_i8: np.ndarray
    scale: np.ndarray
    bias: np.ndarray
    dilation: int
    groups: int


class QRNExciser1DCNN:
    """INT8-quantized Stage 1 1D-CNN QRN/QRM exciser (zero PyTorch runtime dependency)."""

    max_params: int = 60_000

    def __init__(
        self,
        channels: int,
        dilations: tuple[int, ...],
        stem: _QuantConv1DLayer,
        blocks: list[tuple[_QuantConv1DLayer, _QuantConv1DLayer]],
        head: _QuantConv1DLayer,
    ) -> None:
        self.channels = channels
        self.dilations = dilations
        self.stem = stem
        self.blocks = blocks
        self.head = head

    def param_count(self) -> int:
        tot = self.stem.w_i8.size + self.stem.bias.size + self.head.w_i8.size + self.head.bias.size
        for dw, pw in self.blocks:
            tot += dw.w_i8.size + dw.bias.size + pw.w_i8.size + pw.bias.size
        return int(tot)

    @classmethod
    def from_torch(cls, model: QRNExciser1DCNNTorch) -> "QRNExciser1DCNN":
        sw, ss, sb = _quantize_conv_weights(model.stem)
        stem = _QuantConv1DLayer(sw, ss, sb, dilation=1, groups=1)
        blocks: list[tuple[_QuantConv1DLayer, _QuantConv1DLayer]] = []
        for blk, dil in zip(model.blocks, model.dilations):
            dw_w, dw_s, dw_b = _quantize_conv_weights(blk.dw)
            pw_w, pw_s, pw_b = _quantize_conv_weights(blk.pw)
            blocks.append(
                (
                    _QuantConv1DLayer(dw_w, dw_s, dw_b, dilation=dil, groups=model.channels),
                    _QuantConv1DLayer(pw_w, pw_s, pw_b, dilation=1, groups=1),
                )
            )
        hw, hs, hb = _quantize_conv_weights(model.head)
        head = _QuantConv1DLayer(hw, hs, hb, dilation=1, groups=1)
        return cls(model.channels, model.dilations, stem, blocks, head)

    def save(self, path: str | Path) -> str:
        """Save INT8 weights to compact `.hfcnn` binary format and return SHA-256 hex."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf.extend(HFCNN1_MAGIC)
        buf.extend(struct.pack("<II", self.channels, len(self.dilations)))
        for d in self.dilations:
            buf.extend(struct.pack("<I", d))

        def _put(ly: _QuantConv1DLayer) -> None:
            buf.extend(struct.pack("<IIIII", *ly.w_i8.shape, ly.dilation, ly.groups))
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
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> "QRNExciser1DCNN":
        raw = Path(path).read_bytes()
        if expected_sha256 is not None:
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"1D-CNN SHA-256 mismatch: {actual} != {expected_sha256}")
        if raw[:8] != HFCNN1_MAGIC:
            raise ValueError("Invalid 1D-CNN .hfcnn magic header")
        off = 8
        channels, n_blk = struct.unpack_from("<II", raw, off)
        off += 8
        dilations = tuple(struct.unpack_from(f"<{n_blk}I", raw, off))
        off += 4 * n_blk

        def _get() -> _QuantConv1DLayer:
            nonlocal off
            oc, ic, k, dil, grp = struct.unpack_from("<IIIII", raw, off)
            off += 20
            w_cnt = oc * ic * k
            w_i8 = np.frombuffer(raw, dtype=np.int8, count=w_cnt, offset=off).reshape(oc, ic, k).copy()
            off += w_cnt
            scale = np.frombuffer(raw, dtype=np.float32, count=oc, offset=off).copy()
            off += 4 * oc
            bias = np.frombuffer(raw, dtype=np.float32, count=oc, offset=off).copy()
            off += 4 * oc
            return _QuantConv1DLayer(w_i8, scale, bias, dilation=dil, groups=grp)

        stem = _get()
        blocks = [(_get(), _get()) for _ in range(n_blk)]
        head = _get()
        return cls(channels, dilations, stem, blocks, head)

    def denoise(self, iq: np.ndarray) -> np.ndarray:
        """Denoise raw complex baseband IQ `(N,)` using INT8 depthwise-separable 1D-CNN."""
        feats, sigma, cauchy_norm = build_denoiser_features(iq)
        h = np.clip(
            _conv1d_np(feats, self.stem.w_i8, self.stem.scale, self.stem.bias), 0.0, 6.0
        )
        for dw, pw in self.blocks:
            y = np.clip(
                _conv1d_np(h, dw.w_i8, dw.scale, dw.bias, dilation=dw.dilation, groups=dw.groups),
                0.0,
                6.0,
            )
            y = _conv1d_np(y, pw.w_i8, pw.scale, pw.bias)
            h = h + y
        delta = _conv1d_np(h, self.head.w_i8, self.head.scale, self.head.bias)
        out_re = (cauchy_norm.real + delta[0]) * np.float32(sigma)
        out_im = (cauchy_norm.imag + delta[1]) * np.float32(sigma)
        return (out_re + 1j * out_im).astype(np.complex64)
