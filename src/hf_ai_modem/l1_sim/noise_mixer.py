"""Phase 2: Standardized SNR_2500Hz AWGN, Middleton Class-A QRN, CW QRM & X6100 WAV loader."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np
from scipy import signal

from hf_ai_modem.constants import BASEBAND_FS_HZ, PASSBAND_CENTER_HZ, SNR_REF_BW_HZ


def add_awgn_snr2500(
    iq: np.ndarray,
    snr_2500_db: float,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Add complex circular AWGN calibrated to SNR in 2500 Hz noise bandwidth.

    Returns `(noisy_iq, per_sample_noise_var)` where `per_sample_noise_var`
    is the total complex noise power `E[|n|^2]` at sample rate `fs_hz`.
    """
    gen = rng if rng is not None else np.random.default_rng()
    sig_power = float(np.mean(np.abs(iq) ** 2))
    if sig_power <= 0.0:
        raise ValueError("Signal power must be positive")

    snr_lin = 10.0 ** (snr_2500_db / 10.0)
    noise_var = (sig_power / snr_lin) * (fs_hz / SNR_REF_BW_HZ)
    std_1d = np.sqrt(noise_var / 2.0)
    noise = (
        gen.normal(0.0, std_1d, size=len(iq)) + 1j * gen.normal(0.0, std_1d, size=len(iq))
    ).astype(np.complex64)
    return (iq + noise).astype(np.complex64), float(noise_var)


def add_middleton_qrn(
    iq: np.ndarray,
    *,
    impulse_prob: float = 0.002,
    impulse_ratio_db: float = 24.0,
    burst_len: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Layer heavy-tailed synthetic lightning/QRN impulses (single-sample or correlated bursts)."""
    gen = rng if rng is not None else np.random.default_rng()
    base_power = max(float(np.mean(np.abs(iq) ** 2)), 1e-9)
    imp_std = np.sqrt(base_power * (10.0 ** (impulse_ratio_db / 10.0)) / 2.0)

    n = len(iq)
    out = iq.astype(np.complex64, copy=True)
    if burst_len <= 1:
        mask = gen.random(n) < impulse_prob
        n_imp = int(np.sum(mask))
        if n_imp > 0:
            spikes = (
                gen.normal(0.0, imp_std, size=n_imp) + 1j * gen.normal(0.0, imp_std, size=n_imp)
            ).astype(np.complex64)
            out[mask] += spikes
        return out

    # Correlated multi-sample lightning bursts (realistic HF QRN)
    n_bursts = max(1, int(round(n * impulse_prob / burst_len)))
    starts = gen.integers(0, max(1, n - burst_len), size=n_bursts)
    env = np.hanning(burst_len + 2)[1:-1].astype(np.float32)
    for st in starts:
        spikes = (
            gen.normal(0.0, imp_std, size=burst_len)
            + 1j * gen.normal(0.0, imp_std, size=burst_len)
        ).astype(np.complex64)
        out[st : st + burst_len] += spikes * env
    return out


def add_cw_qrm(
    iq: np.ndarray,
    *,
    offset_hz: float = -380.0,
    sir_db: float = -12.0,
    duty_cycle: float = 0.65,
    wpm: float = 18.0,
    fs_hz: int = BASEBAND_FS_HZ,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Inject a realistic narrowband in-band CW interferer at `offset_hz`.

    `sir_db` is Signal-to-Interference Ratio in dB (e.g. `-12.0` means the CW
    carrier is +12 dB stronger than the desired signal!).
    """
    gen = rng if rng is not None else np.random.default_rng()
    n = len(iq)
    sig_power = max(float(np.mean(np.abs(iq) ** 2)), 1e-12)
    qrm_power = sig_power * (10.0 ** (-sir_db / 10.0))

    # Build smooth-ramped CW keying envelope (dit duration = 1.2 / wpm)
    dit_s = 1.2 / max(wpm, 5.0)
    dit_samp = max(8, int(round(dit_s * fs_hz)))
    n_dits = int(np.ceil(n / dit_samp))
    key = (gen.random(n_dits) < duty_cycle).astype(np.float32)
    env = np.repeat(key, dit_samp)[:n]
    # 5 ms raised-cosine key-click shaping
    ramp = max(4, int(round(0.005 * fs_hz)))
    kern = np.hanning(ramp * 2 + 1).astype(np.float32)
    kern /= np.sum(kern)
    env = np.convolve(env, kern, mode="same")
    # Scale so average QRM power over active periods matches qrm_power
    env_rms = float(np.sqrt(np.mean(env * env) + 1e-9))
    amp = np.sqrt(qrm_power) / env_rms

    t = np.arange(n, dtype=np.float64) / fs_hz
    ph0 = gen.uniform(0.0, 2.0 * np.pi)
    tone = (amp * env * np.exp(1j * (2.0 * np.pi * offset_hz * t + ph0))).astype(np.complex64)
    return (iq + tone).astype(np.complex64)


def load_x6100_wav_capture(
    wav_path: str | Path,
    *,
    target_fs_hz: int = BASEBAND_FS_HZ,
    ssb_center_hz: float = PASSBAND_CENTER_HZ,
) -> np.ndarray:
    """Load real 16-bit mono/stereo X6100 audio WAV and downconvert 300-2700 Hz to complex baseband."""
    with wave.open(str(wav_path), "rb") as wf:
        fs_in = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch)[:, 0]

    # Analytic signal via Hilbert transform -> shift ssb_center_hz to DC -> resample to target_fs_hz
    analytic = signal.hilbert(pcm)
    t = np.arange(len(analytic), dtype=np.float64) / fs_in
    bb = analytic * np.exp(-1j * 2.0 * np.pi * ssb_center_hz * t)
    if fs_in != target_fs_hz:
        g = int(np.gcd(fs_in, target_fs_hz))
        bb = signal.resample_poly(bb, target_fs_hz // g, fs_in // g)
    return bb.astype(np.complex64)
