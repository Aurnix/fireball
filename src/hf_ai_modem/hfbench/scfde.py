"""Experimental 2.7 kHz UW-SC-FDE for self-contained 9.6 kHz bench recordings.

Both modes have the same duration. The operator selects the mode at both
ends. scan() needs neither the transmit payload nor the channel settings.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import interpolate, signal

from ..constants import BASEBAND_FS_HZ as FS
from ..l2_phy.sc_fde_tx import (
    build_sync_preamble, chu_unique_word, pulse_shape, rrc_taps, soft_clip_papr,
)
from .sc_code import MODES, capacity, code, decode, decode_soft, map_bytes, posterior, unmap_llrs
from .sc_sequence import refine

__all__ = ["MODES", "capacity", "samples", "encode", "scan"]

_SPS = 4
_SPAN = 40
_ALPHA = 0.125
_BLOCK = 256
_NBLOCKS = 10
_PILOT = 16
_UW = 32
_PAYLOAD = _BLOCK - _UW
_SYNC = 128
_RRC_DELAY = _SPAN * _SPS // 2
_START = _RRC_DELAY + _SYNC * _SPS
_SIZE = (_SYNC + _NBLOCKS * _BLOCK + _UW + _SPAN) * _SPS
_SYNC_WORD = build_sync_preamble(half_len=_SYNC // 2, cp_len=0)
_CHU = chu_unique_word(_PILOT)
_WORD = np.r_[_CHU[-8:], _CHU, _CHU[:8]]


def samples(mode: str) -> int:
    """Total baseband samples per independent frame, including filter tails."""
    capacity(mode)
    return _SIZE


def encode(payload: bytes, mode: str) -> np.ndarray:
    """Turn exactly one full frame of user bytes into complex baseband."""
    size = capacity(mode)
    if not isinstance(payload, bytes) or len(payload) != size:
        raise ValueError(f"Expected exactly {size} bytes in {mode}.")
    data = map_bytes(payload, code(mode)).reshape(_NBLOCKS, _PAYLOAD)
    stream = np.concatenate((np.broadcast_to(_WORD, (_NBLOCKS, _UW)), data), axis=1)
    iq = pulse_shape(np.r_[_SYNC_WORD, stream.ravel(), _WORD], sps=_SPS,
                     alpha=_ALPHA, span_symbols=_SPAN)
    iq = soft_clip_papr(iq, target_papr_db=7.0, max_bw_hz=2700.0)
    return iq / np.sqrt(np.mean(np.abs(iq) ** 2))


@lru_cache(maxsize=1)
def _templates():
    # Copy a cyclic section to keep the two halves identical at both edges.
    s = pulse_shape(np.tile(_SYNC_WORD, 2), sps=_SPS, span_symbols=_SPAN, alpha=_ALPHA)
    p = s[_START:_START + _SYNC * _SPS // 2].astype(np.complex128)
    t = np.arange(len(p)) / FS
    return [(f, p * np.exp(2j * np.pi * f * t) / np.linalg.norm(p))
            for f in range(-80, 81, 20)]


def _find(x: np.ndarray):
    """Locate two correlated preamble halves and refine oscillator offsets."""
    half = _SYNC * _SPS // 2
    # Normalize each time position by its own received energy. Long quiet
    # stretches in a WAV must not swamp weaker arrivals elsewhere in it.
    pwr = np.cumsum(np.r_[0.0, np.abs(x) ** 2], dtype=np.float64)
    energy = pwr[2 * half:] - pwr[:-2 * half]
    best = np.zeros_like(energy)
    freq = np.zeros_like(energy)
    for f, p in _templates():
        y = signal.correlate(x, p, mode="valid", method="fft")
        a, b = y[:-half], y[half:]
        # A single matching half preceded by silence also has high
        # normalized energy. Require coherent energy in both halves.
        power = 2.0 * np.abs(a) * np.abs(b)
        keep = power > best
        best[keep] = power[keep]
        radians = 2 * np.pi * half / FS
        phase = b[keep] * a[keep].conj() * np.exp(-1j * f * radians)
        freq[keep] = f + np.angle(phase) / radians
    score = best / np.maximum(energy, np.max(energy) * 1e-10 + 1e-25)
    peaks = signal.find_peaks(score, height=0.18, distance=_SIZE * 0.7)[0]
    for i in peaks:
        yield int(i) - _RRC_DELAY, float(freq[i]), float(score[i])


@lru_cache(maxsize=1)
def _geometry():
    # The central 16 symbols in a UW are surrounded by a cyclic extension.
    # A 64-point FFT yields 17 useful frequency observations, including
    # separate estimates at +/-1200 Hz. Fit a smooth delay response using
    # the known pulse shape instead of folding the rolloff bands together.
    taps = rrc_taps(_SPS, _SPAN, _ALPHA).astype(np.float64) * np.sqrt(_SPS)
    n = _BLOCK * _SPS
    pulse = np.fft.fft(np.roll(np.pad(taps, (0, n - len(taps))), -_RRC_DELAY))
    f = np.fft.fftfreq(n) * _SPS
    delay = np.arange(-7, 8) * 0.8
    basis = np.exp(-2j * np.pi * f[:, None] * delay) * pulse[:, None]
    tones = np.arange(-8, 9)
    G = basis[tones * (_BLOCK // _PILOT)]
    penalty = 0.003 * np.diag(1 + (delay / 1.5) ** 4)
    interp = basis @ np.linalg.solve(G.conj().T @ G + penalty, G.conj().T)
    interp /= np.fft.fft(_CHU)[tones]
    # Retain the 2.7 kHz baseband. All other bins are outside the pulse.
    bins = np.flatnonzero(np.abs(f) <= 0.5625)
    return interp[bins], tones, bins


def _pilots(frame: np.ndarray):
    _, tones, _ = _geometry()
    offset = _START + (_UW - _PILOT) // 2 * _SPS
    points = (offset + np.arange(_NBLOCKS + 1)[:, None] * _BLOCK * _SPS
              + np.arange(_PILOT * _SPS))
    return np.fft.fft(frame[points])[:, tones]


@lru_cache(maxsize=1)
def _time_basis() -> np.ndarray:
    """Orthonormal trends across the eleven channel observations."""
    grid = np.linspace(-1, 1, _NBLOCKS + 1)
    return np.linalg.qr(np.polynomial.legendre.legvander(grid, _NBLOCKS))[0]


def _channel(frame: np.ndarray):
    interp, _, bins = _geometry()
    z = _pilots(frame)
    # Measure variation in successive orthogonal trends. Use the fastest
    # trends as a noise floor. Smooth the response more on static channels
    # while retaining faster changes on paths with significant Doppler.
    basis = _time_basis()
    coeff = basis.T @ z
    energy = (np.abs(coeff) ** 2).mean(axis=1)
    floor = np.mean(energy[-4:])
    weights = np.maximum(0, 1 - 1.4 * floor / np.maximum(1e-12, energy))
    weights[0] = 1
    smooth = basis @ (coeff * weights[:, None])
    nvar = max(float(floor / (_PILOT * _SPS)), 1e-8)
    h = smooth @ interp.T
    grid = np.arange(_NBLOCKS + 1)
    spline = interpolate.CubicSpline(grid, h, axis=0)
    middle = grid[:-1] + 0.5
    # Split each local quadratic into average, slope and zero-mean curvature.
    curve = spline(middle, 2) / 2
    center = spline(middle) + curve / 12
    slope = spline(middle, 1)
    t0 = _START + _SPS * (_UW // 2)
    blocks = frame[t0:t0 + _NBLOCKS * _BLOCK * _SPS].reshape(_NBLOCKS, -1)
    return np.fft.fft(blocks)[:, bins], center, slope, curve, nvar * _SPS


def _combine(a):
    """Combine the spectral replicas on both sides of the pulse rolloff."""
    half = a.shape[1] // 2
    q = np.zeros((_NBLOCKS, _BLOCK), dtype=a.dtype)
    q[:, :half + 1] = a[:, :half + 1]
    q[:, -half:] += a[:, -half:]
    return q


def _cancel(y, x, slope, curve, bins):
    """Remove intercarrier leakage from within-block channel variation."""
    n = _SPS * _BLOCK
    delta = np.zeros((_NBLOCKS, n), np.complex128)
    t = np.arange(n) / n - 0.5
    delta[:, bins] = x * slope
    distorted = np.fft.ifft(delta) * t
    delta[:, bins] = x * curve
    distorted += np.fft.ifft(delta) * (t**2 - 1 / 12)
    return y - np.fft.fft(distorted)[:, bins]


def _fde(y, center, slope, curve, noise):
    _, _, bins = _geometry()
    k = bins % _BLOCK
    power = _combine(np.abs(center) ** 2)
    denom = power + noise
    matched = _combine(y * center.conj())
    for _ in range(2):
        x = (matched / denom)[:, k]
        matched = _combine(_cancel(y, x, slope, curve, bins) * center.conj())

    loss = (noise / denom).mean(axis=1, keepdims=True)
    gain = np.maximum(0.1, 1 - loss)
    points = np.fft.ifft(matched / denom) / gain
    return points[:, _UW // 2:-_UW // 2], loss / gain, power, matched


@lru_cache(maxsize=1)
def _feedback_basis():
    # Restrict decision-directed corrections to smooth changes. Use the
    # twelve best-observed delay components and a quadratic in time.
    u, _, _ = np.linalg.svd(_geometry()[0], full_matrices=False)
    t = np.linalg.qr(_time_basis()[:-1, :3])[0]
    return u[:, :12], t @ t.T


def _feedback(channel, symbols, variance, c):
    """Iteratively exchange soft evidence between the LDPC and MMSE stages."""
    y, center, slope, curve, noise = channel
    _, _, bins = _geometry()
    freq, time = _feedback_basis()
    edge = _UW // 2
    block = np.empty((_NBLOCKS, _BLOCK), np.complex128)
    block[:, :edge] = _WORD[edge:]
    block[:, -edge:] = _WORD[:edge]
    total = 0
    for i in range(7):
        # Allow for channel-estimation error beyond the pilot noise floor.
        v = np.maximum(variance * 1.25, 1e-5)
        llrs = unmap_llrs(symbols, v, c)
        payload, it, ext = decode_soft(llrs, c, 5 if i < 6 else 24)
        total += it
        if payload is not None or i == 6:
            return payload, symbols, total
        post, postvar = posterior(symbols, v, ext, c)

        # Fit the residual after subtracting the expected transmitted
        # symbols. Always reference the original pilot estimate to avoid
        # accumulating a biased correction across passes.
        block[:, edge:-edge] = post
        x = np.fft.fft(block)[:, bins % _BLOCK]
        clean = _cancel(y, x, slope, curve, bins)
        cross = (clean - center * x) * x.conj() / _BLOCK
        h = center + 0.95 * (time @ (cross @ freq.conj())) @ freq.T
        power = _combine(np.abs(h) ** 2)
        matched = _combine(clean * h.conj())

        # Remove the previous equalizer observation from the posterior
        # Gaussian before returning the prior to that same equalizer.
        pv = postvar.mean(axis=1, keepdims=True)
        ratio = np.clip(pv / v, 0, 0.8)
        prior = (post - ratio * symbols) / (1 - ratio)
        pv = np.maximum(pv / (1 - ratio), 1e-4)
        block[:, edge:-edge] = prior
        coeff = 1 / (power + noise / pv)
        gain = np.maximum((power * coeff).mean(axis=1, keepdims=True), 1e-8)
        delta = np.fft.ifft((matched - power * np.fft.fft(block)) * coeff / gain)
        symbols = prior + delta[:, edge:-edge]
        variance = pv * (1 / gain - 1)


def _demod(frame: np.ndarray, mode: str, cfo: float):
    t = np.arange(len(frame)) / FS
    y = frame * np.exp(-2j * np.pi * cfo * t)
    pilots = _pilots(y)
    a = np.vdot(pilots[:-1], pilots[1:])
    correction = np.angle(a) * FS / (2 * np.pi * _SPS * _BLOCK)
    y *= np.exp(-2j * np.pi * correction * t)
    channel = _channel(y)
    noise = channel[-1]
    symbols, variance, power, matched = _fde(*channel)
    c = code(mode)
    payload, its = decode(unmap_llrs(symbols, variance, c), c)
    # Only invest in iterative re-equalization if the pilot estimate
    # suggests enough information per QAM point to carry the frame.
    turbo = (payload is None and mode == "sc256" and
             np.log2(1 + power / noise).mean() >= c.fec.k_bits / symbols.size)
    if turbo:
        payload, points, extra = _feedback(channel, symbols, variance, c)
        its += extra
        if payload is not None:
            symbols = points
    # Avoid lengthy sequence searches on recordings with almost no signal.
    use_feedback = payload is None and float(np.median(variance)) < 0.25
    if use_feedback:
        symbols, variance = refine(power, matched, noise, _WORD, c.levels)
        payload, extra = decode(unmap_llrs(symbols, variance, c), c)
        its += extra
    evm = None
    if payload is not None:
        ref = map_bytes(payload, c)
        evm = 100 * np.sqrt(np.mean(np.abs(symbols.ravel() - ref) ** 2) / np.mean(np.abs(ref) ** 2))
    return dict(payload=payload, cfo_hz=float(cfo + correction), sequence_used=use_feedback,
                turbo_used=bool(turbo),
                evm_pct=None if evm is None else float(evm), iterations=its)


def scan(iq: np.ndarray, mode: str) -> list[dict]:
    """Locate transmissions in an arbitrary recording and check their CRCs.

    start is the apparent start sample, including any delay in the sound
    path. No bytes leave this decoder when CRC verification fails.
    """
    size = samples(mode)
    x = np.asarray(iq, np.complex128)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite one-dimensional baseband signal.")
    if len(x) < _SYNC * _SPS + 1:
        return []
    scale = np.max(np.abs(x))
    if not scale:
        return []
    x = x / scale
    out = []
    for start, freq, score in _find(x):
        d = dict(start=max(0, start), payload=None, cfo_hz=freq, evm_pct=None, sync=score)
        if start >= -_RRC_DELAY and start + size <= len(x) + _RRC_DELAY:
            y = x[max(start, 0):start + size]
            pad = (max(0, -start), max(0, start + size - len(x)))
            d.update(_demod(np.pad(y, pad), mode, freq))
        out.append(d)
    return out
