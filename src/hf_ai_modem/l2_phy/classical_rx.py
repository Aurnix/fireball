"""Strong classical RX baseline: Cauchy QRN blanker + noise-whitened sparse MMSE FDE.

Per SPEC.md Rule #5: Phase 4 neural RX models MUST beat this baseline on real
off-air X6100 QRN/QRM captures — never compare against raw un-blanked MMSE.
"""

from __future__ import annotations

import numpy as np


def cauchy_qrn_blanker(
    iq: np.ndarray,
    *,
    thresh_sigma: float = 4.2,
    return_weights: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Middleton Class-A / Cauchy heavy-tail impulse blanker (MAD-scaled).

    Mirrors `td_qrn_blank_buffer()` from OpenX6X00 Turbo Deep FT8:
    estimates robust noise scale via Median Absolute Deviation, then applies
    smooth Cauchy down-weighting `1 / (1 + (|x| / (thresh * sigma))^2)` above
    threshold so lightning spikes are excised without ringing.
    """
    mag = np.abs(iq).astype(np.float64)
    # For complex circular Gaussian, median(|x|) = sigma_1d * sqrt(2 * ln 2)
    med = float(np.median(mag))
    sigma = max(med / 1.1774100225154747, 1e-9)
    limit = thresh_sigma * sigma

    weights = np.ones_like(mag, dtype=np.float32)
    over = mag > limit
    if np.any(over):
        ratio = mag[over] / limit
        weights[over] = (1.0 / (1.0 + ratio * ratio)).astype(np.float32)

    cleaned = (iq * weights).astype(np.complex64)
    if return_weights:
        return cleaned, weights
    return cleaned


def noise_whitened_mmse_fde(
    rx_block: np.ndarray,
    h_freq: np.ndarray,
    noise_psd_freq: np.ndarray,
) -> np.ndarray:
    """Per-bin noise-whitened MMSE frequency-domain equalizer.

    Automatically carves a surgical notch over narrowband in-band CW/FT8/RTTY
    interferers whose power shows up in `noise_psd_freq`.
    """
    y_f = np.fft.fft(rx_block)
    denom = (np.abs(h_freq) ** 2) + np.maximum(noise_psd_freq, 1e-9)
    w_f = np.conj(h_freq) / denom
    return np.fft.ifft(y_f * w_f).astype(np.complex64)
