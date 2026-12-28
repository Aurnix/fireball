"""Standardized SNR_2500Hz AWGN + Middleton Class-A impulsive QRN mixer."""

from __future__ import annotations

import numpy as np

from hf_ai_modem.constants import BASEBAND_FS_HZ, SNR_REF_BW_HZ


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
    # Noise power inside 2500 Hz = sig_power / snr_lin; scale to complex bandwidth fs_hz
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
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Layer heavy-tailed synthetic lightning/QRN impulses onto baseband IQ."""
    gen = rng if rng is not None else np.random.default_rng()
    base_power = max(float(np.mean(np.abs(iq) ** 2)), 1e-9)
    imp_std = np.sqrt(base_power * (10.0 ** (impulse_ratio_db / 10.0)) / 2.0)

    mask = gen.random(len(iq)) < impulse_prob
    out = iq.astype(np.complex64, copy=True)
    n_imp = int(np.sum(mask))
    if n_imp > 0:
        spikes = (
            gen.normal(0.0, imp_std, size=n_imp) + 1j * gen.normal(0.0, imp_std, size=n_imp)
        ).astype(np.complex64)
        out[mask] += spikes
    return out
