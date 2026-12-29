"""Phase 2: ITU-R F.1487 time-varying Watterson HF channel, SSB filter tilt/GD & CFO/SFO."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal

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


def _fractional_delay(iq: np.ndarray, delay_samples: float) -> np.ndarray:
    """Exact FFT-based fractional-sample delay (zero integer rounding error)."""
    if abs(delay_samples) < 1e-9:
        return iq.astype(np.complex64, copy=True)
    n = len(iq)
    pad = int(np.ceil(delay_samples)) + 32
    nfft = 1 << int(np.ceil(np.log2(n + pad)))
    freqs = np.fft.fftfreq(nfft)
    X = np.fft.fft(iq.astype(np.complex128), n=nfft)
    phase = np.exp(-1j * 2.0 * np.pi * freqs * delay_samples)
    y = np.fft.ifft(X * phase)[:n]
    return y.astype(np.complex64)


def _generate_gaussian_doppler_tap(
    n_samples: int,
    doppler_spread_hz: float,
    fs_hz: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate unit-average-power complex Rayleigh tap with ITU-R F.1487 Gaussian Doppler PSD.

    Per ITU-R F.1487, `doppler_spread_hz` is 2*sigma, so S(f) ~ exp(-2 * f^2 / f_D^2).
    """
    if doppler_spread_hz <= 0.0:
        # Static random unit-magnitude complex phase
        ph = rng.uniform(0.0, 2.0 * np.pi)
        return np.full(n_samples, np.exp(1j * ph), dtype=np.complex64)

    # Generate at decimated tap rate (at least 64 Hz, >> 2 * f_D) then cubic-interpolate
    f_tap = max(64.0, doppler_spread_hz * 32.0)
    decim = max(1, int(round(fs_hz / f_tap)))
    f_tap_actual = fs_hz / decim
    n_coarse = max(64, int(np.ceil(n_samples / decim)) + 8)
    nfft = 1 << int(np.ceil(np.log2(n_coarse * 2)))

    w = rng.normal(0.0, 1.0, size=nfft) + 1j * rng.normal(0.0, 1.0, size=nfft)
    W = np.fft.fft(w)
    freqs = np.fft.fftfreq(nfft, d=1.0 / f_tap_actual)
    # Amplitude mask = sqrt(S(f)) = exp(-f^2 / f_D^2)
    mask = np.exp(-((freqs / doppler_spread_hz) ** 2))
    tap_coarse = np.fft.ifft(W * mask)[:n_coarse]
    # Normalize E[|c(t)|^2] = 1.0
    rms = np.sqrt(np.mean(np.abs(tap_coarse) ** 2) + 1e-12)
    tap_coarse = tap_coarse / rms

    t_coarse = np.arange(n_coarse, dtype=np.float64) * decim
    t_fine = np.arange(n_samples, dtype=np.float64)
    real = np.interp(t_fine, t_coarse, tap_coarse.real)
    imag = np.interp(t_fine, t_coarse, tap_coarse.imag)
    tap = (real + 1j * imag).astype(np.complex64)
    # Preserve exact unit average power on this burst
    tap /= np.sqrt(float(np.mean(np.abs(tap) ** 2)) + 1e-12)
    return tap


def apply_watterson_channel(
    iq: np.ndarray,
    profile: str | WattersonProfile = "moderate",
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply ITU-R F.1487 time-varying Watterson multipath fading to complex baseband IQ."""
    prof = WATTERSON_PROFILES[profile] if isinstance(profile, str) else profile
    if prof.num_paths <= 1 and prof.doppler_spread_hz == 0.0:
        return iq.astype(np.complex64, copy=True)

    gen = rng if rng is not None else np.random.default_rng()
    n = len(iq)
    c0 = _generate_gaussian_doppler_tap(n, prof.doppler_spread_hz, fs_hz, gen)
    if prof.num_paths == 1:
        return (iq * c0).astype(np.complex64)

    delay_samples = (prof.delay_spread_ms * 1e-3) * fs_hz
    c1 = _generate_gaussian_doppler_tap(n, prof.doppler_spread_hz, fs_hz, gen)
    iq_delayed = _fractional_delay(iq, delay_samples)
    # Equal-power two-path ITU-R F.1487 model normalized to unit total average gain
    out = (c0 * iq + c1 * iq_delayed) * np.float32(1.0 / np.sqrt(2.0))
    return out.astype(np.complex64)


def apply_ssb_filter(
    iq: np.ndarray,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    half_bw_hz: float = 1180.0,
    ripple_db: float = 0.4,
    order: int = 6,
) -> np.ndarray:
    """Simulate realistic TX+RX 300-2700 Hz SSB transceiver filter (amplitude droop + edge group delay).

    Complex baseband centered at 1500 Hz maps 300..2700 Hz -> -1200..+1200 Hz.
    Uses causal IIR Chebyshev-I filtering (NOT zero-phase filtfilt!) so realistic
    non-linear group delay at the filter skirts is preserved.
    """
    nyq = 0.5 * fs_hz
    wn = min(0.95, half_bw_hz / nyq)
    sos = signal.cheby1(order, ripple_db, wn, btype="low", output="sos")
    # Apply causal IIR to complex signal (symmetric around 1500 Hz center)
    y_re = signal.sosfilt(sos, iq.real.astype(np.float64))
    y_im = signal.sosfilt(sos, iq.imag.astype(np.float64))
    out = (y_re + 1j * y_im).astype(np.complex64)
    # Normalize passband gain to preserve input RMS energy
    in_rms = float(np.sqrt(np.mean(np.abs(iq) ** 2) + 1e-12))
    out_rms = float(np.sqrt(np.mean(np.abs(out) ** 2) + 1e-12))
    return (out * np.float32(in_rms / out_rms)).astype(np.complex64)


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
        from scipy.interpolate import CubicSpline

        src_t = np.arange(n, dtype=np.float64)
        dst_t = src_t * (1.0 + sfo_ppm * 1e-6)
        valid = (dst_t >= 0.0) & (dst_t <= n - 1)
        out_re = np.zeros(n, dtype=np.float64)
        out_im = np.zeros(n, dtype=np.float64)
        cs_re = CubicSpline(src_t, iq.real.astype(np.float64), extrapolate=False)
        cs_im = CubicSpline(src_t, iq.imag.astype(np.float64), extrapolate=False)
        out_re[valid] = cs_re(dst_t[valid])
        out_im[valid] = cs_im(dst_t[valid])
        out = (out_re + 1j * out_im).astype(np.complex64)
    else:
        out = iq.astype(np.complex64, copy=True)

    if cfo_hz != 0.0:
        t = np.arange(n, dtype=np.float64) / fs_hz
        rot = np.exp(1j * 2.0 * np.pi * cfo_hz * t).astype(np.complex64)
        out = (out * rot).astype(np.complex64)
    return out


def apply_hf_channel(
    iq: np.ndarray,
    *,
    profile: str | WattersonProfile = "awgn",
    ssb_filter: bool = False,
    cfo_hz: float = 0.0,
    sfo_ppm: float = 0.0,
    fs_hz: int = BASEBAND_FS_HZ,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Composite Phase 2 RF impairment chain: Watterson -> SSB filter -> CFO/SFO."""
    y = apply_watterson_channel(iq, profile=profile, fs_hz=fs_hz, rng=rng)
    if ssb_filter:
        y = apply_ssb_filter(y, fs_hz=fs_hz)
    if cfo_hz != 0.0 or sfo_ppm != 0.0:
        y = apply_cfo_sfo(y, cfo_hz=cfo_hz, sfo_ppm=sfo_ppm, fs_hz=fs_hz)
    return y
