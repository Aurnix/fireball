"""ITU-R F.1487 Watterson HF channel profiles, SSB filter tilt, and CFO/SFO drift."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from hf_ai_modem.constants import BASEBAND_FS_HZ


@dataclass(frozen=True)
class WattersonProfile:
    name: str
    num_paths: int
    delay_spread_ms: float
    doppler_spread_hz: float


WATTERSON_PROFILES: dict[str, WattersonProfile] = {
    "awgn": WattersonProfile("awgn", 1, 0.0, 0.0),
    "good": WattersonProfile("good", 2, 0.5, 0.1),
    "moderate": WattersonProfile("moderate", 2, 1.0, 0.5),
    "poor": WattersonProfile("poor", 2, 2.0, 1.0),
}


def apply_cfo_sfo(
    iq: np.ndarray,
    *,
    cfo_hz: float = 0.0,
    sfo_ppm: float = 0.0,
    fs_hz: int = BASEBAND_FS_HZ,
) -> np.ndarray:
    """Apply carrier frequency offset (Hz) and sample-clock offset (ppm) to complex IQ."""
    n = len(iq)
    if sfo_ppm != 0.0:
        src_t = np.arange(n, dtype=np.float64)
        dst_t = src_t * (1.0 + sfo_ppm * 1e-6)
        real = np.interp(dst_t, src_t, iq.real, left=0.0, right=0.0)
        imag = np.interp(dst_t, src_t, iq.imag, left=0.0, right=0.0)
        out = (real + 1j * imag).astype(np.complex64)
    else:
        out = iq.astype(np.complex64, copy=True)

    if cfo_hz != 0.0:
        t = np.arange(n, dtype=np.float64) / fs_hz
        rot = np.exp(1j * 2.0 * np.pi * cfo_hz * t).astype(np.complex64)
        out = (out * rot).astype(np.complex64)
    return out
