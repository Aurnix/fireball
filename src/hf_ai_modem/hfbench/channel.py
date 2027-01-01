"""Seeded continuous-time propagation and radio impairments for the HF bench.

Use one call per continuous leg, including the guards. Reuse the seed and set
start_s to elapsed link time so fades, carrier phase and clock errors persist.
See docs/HF_CHANNEL.md for the reference levels and profile assumptions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math
from numbers import Real

import numpy as np
from scipy import interpolate, ndimage, signal

from hf_ai_modem.constants import BASEBAND_FS_HZ as FS, SNR_REF_BW_HZ


@dataclass(frozen=True)
class Profile:
    delay_ms: float = 0.0
    spread_hz: float = 0.0  # full two-sigma width of the Doppler spectrum
    echo_db: float | None = None  # mean power relative to the first path
    scattered_first_path: bool = False
    cfo_hz: float = 0.0  # absolute value before adding wander
    wander_hz: float = 0.0
    wander_period_s: float = 0.0
    clock_ppm: float = 0.0
    tilt_db: float = 0.0  # RX filter tilt across the central 2400 Hz
    pa_headroom_db: float | None = None


PROFILES = {
    "awgn": Profile(),
    "stable": Profile(0.20, 0.10, -20, cfo_hz=3, wander_hz=0.5, wander_period_s=100,
                      clock_ppm=10, tilt_db=0.7, pa_headroom_db=12),
    "drift": Profile(0.50, 0.50, -12, cfo_hz=12, wander_hz=2, wander_period_s=60,
                     clock_ppm=30, tilt_db=1.4, pa_headroom_db=11),
    # ITU-R F.1487 Annex 3, mid-latitude quiet, moderate and disturbed.
    "good": Profile(0.5, 0.1, 0, scattered_first_path=True),
    "moderate": Profile(1.0, 0.5, 0, scattered_first_path=True),
    "poor": Profile(2.0, 1.0, 0, scattered_first_path=True),
}
PROFILES["skywave"] = replace(PROFILES["stable"], delay_ms=0.5, echo_db=0, scattered_first_path=True)


def _profile(name: str) -> Profile:
    if not isinstance(name, str) or name not in PROFILES:
        raise ValueError(f"Unknown HF channel. Choose from {', '.join(PROFILES)}.")
    return PROFILES[name]


def describe(name: str) -> dict:
    """Return nominal settings. Signs, timing and initial phase depend on seed."""
    p = _profile(name)
    return dict(name=name, fs_hz=FS, snr_reference_hz=SNR_REF_BW_HZ,
                radio_filter=bool(p.tilt_db), **asdict(p))


def _rng(seed: int, stream: int, offset: int = 0) -> np.random.Generator:
    # Independent streams with indexed 64-bit draws. Restarting on a later
    # sample has the same cost whatever the elapsed time or idle interval.
    bits = np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(stream,)))
    return np.random.Generator(bits.advance(offset))


def _gaussian(seed: int, stream: int, index: int, count: int) -> np.ndarray:
    """Complex white noise, E|x|² = 1, two uniform draws per sample."""
    u, v = _rng(seed, stream, 2 * index).random((count, 2)).T
    return np.sqrt(-np.log1p(-u)) * np.exp((2j * np.pi) * v)


def _tap(seed: int, stream: int, spread_hz: float, start_s: float, n: int,
         *, sample_rate: float = FS) -> np.ndarray:
    """Sample a stationary circular Gaussian process over an arbitrary time span."""
    # A Gaussian impulse response exp(-(pi D t)²) gives a power spectrum
    # proportional to exp(-2(f/D)²). Normalize the kernel, never the draw.
    rate = 24 * spread_hz
    grid = np.arange(-48, 49) / 24
    pulse = np.exp(-np.square(np.pi * grid))
    pulse /= np.linalg.norm(pulse)
    u = start_s * rate
    index = math.floor(u)
    frac = u - index
    count = math.floor(frac + (n - 1) * rate / sample_rate) + 4
    # The first grid point represents time (index - 1) / rate. Generating
    # the preceding and following samples avoids a transient at either edge.
    z = _gaussian(seed, stream, index, count + len(pulse) - 1)
    y = np.convolve(z, pulse, mode="valid")
    curve = interpolate.CubicHermiteSpline(
        np.arange(count - 2), y[1:-1], (y[2:] - y[:-2]) * 0.5,
    )
    return curve(frac + np.arange(n) * (rate / sample_rate))


@lru_cache(maxsize=8)
def _delay_kernel(delay_ms: float) -> np.ndarray:
    # Symmetric support follows the delayed peak, with enough zero taps to
    # let "same" crop away only the common FIR latency.
    samples = FS * delay_ms / 1000
    offset = round(samples)
    x = np.arange(-12, 13) + (offset - samples)
    h = np.sinc(x) * np.kaiser(25, 8.0)
    return np.pad(h / h.sum(), (2 * offset, 0))


def _paths(x: np.ndarray, p: Profile, seed: int, start_s: float) -> np.ndarray:
    if p.echo_db is None:
        return x
    ratio = 10 ** (p.echo_db / 10)
    if p.scattered_first_path:
        x0 = _tap(seed, 1, p.spread_hz, start_s, len(x)) * x
    else:
        x0 = x
    delayed = signal.convolve(x, _delay_kernel(p.delay_ms), mode="same")
    x1 = _tap(seed, 2, p.spread_hz, start_s, len(x)) * delayed
    return (x0 + math.sqrt(ratio) * x1) / math.sqrt(1 + ratio)


def _pa(x: np.ndarray, power: float, headroom_db: float) -> np.ndarray:
    """Memoryless Rapp AM/AM, p=3, unity small-signal gain."""
    peak_power = power * 10 ** (headroom_db / 10)
    return x * (1 + (np.abs(x) ** 2 / peak_power) ** 3) ** (-1 / 6)


@lru_cache(maxsize=4)
def _passband(tilt_db: float) -> np.ndarray:
    # Linear phase DSP receive filter. A first difference tilts the response
    # across the passband while keeping unity gain at DC.
    h = signal.firwin(121, 1380, fs=FS, window=("kaiser", 7.0))
    ratio = 10 ** (tilt_db / 20)
    a = (ratio - 1) / (ratio + 1) / np.sin(2 * np.pi * 1200 / FS)
    return np.convolve(h, [0.5j * a, 1.0, -0.5j * a])


def _oscillator(seed: int, p: Profile, start_s: float, n: int, *,
                reverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = _rng(seed, 3)
    freq = rng.choice([-1, 1]) * p.cfo_hz
    clock = rng.choice([-1, 1]) * p.clock_ppm * 1e-6
    initial, phi = rng.uniform(-np.pi, np.pi, 2)
    offset = rng.uniform(-0.5, 0.5)
    t = start_s + np.arange(n) / FS
    # Integrate the frequency wander analytically, retaining phase over gaps.
    cycles = t * freq - p.wander_hz * p.wander_period_s / (2 * np.pi) * np.cos(
        2 * np.pi * t / p.wander_period_s + phi
    )
    # Swap the two stations' clock references. If u = (1+e)t + d in
    # one direction, the reciprocal map is t = (u-d)/(1+e).
    slip = offset + clock * FS * t
    samples = np.arange(n) + (-slip / (1 + clock) if reverse else slip)
    carrier = np.exp(1j * (2 * np.pi * cycles + initial))
    return (carrier.conj() if reverse else carrier), samples


def _number(value: Real, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return float(value)


def apply(
    iq: np.ndarray,
    profile: str,
    snr_db: float,
    seed: int,
    *,
    start_s: float = 0.0,
    reference_power: float | None = None,
    impulses_per_s: float = 0.0,
    impulse_db: float = 15.0,
    reverse: bool = False,
    burst_capture: bool = False,
) -> np.ndarray:
    """Return 9600 sample/s complex64 IQ of the same length.

    The SNR is for the nominal, unfaded signal in 2500 Hz. Pass its mean
    power explicitly for silence, long guards or partitioned comparisons.
    With the radio profiles allow guards at both ends for clock slip,
    filter tails, propagation delays and fractional timing. Use reverse=True
    on return legs with the same seed and elapsed clock. Only the electronics
    change direction. The common fading paths continue with independent noise.
    With burst_capture, move the local recording epoch in whole 40 ms buffers
    to retain long sessions in a 50 ms guard. Sample skew and phase persist.
    """
    p = _profile(profile)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Use a nonnegative integer seed.")
    if not isinstance(reverse, (bool, np.bool_)):
        raise ValueError("Expected a boolean for reverse.")
    start_s = _number(start_s, "Starting time in seconds", 0, 1e9)
    snr_db = _number(snr_db, "Signal-to-noise ratio in dB", -150, 180)
    impulses_per_s = _number(impulses_per_s, "Impulse rate", 0, FS)
    impulse_db = _number(impulse_db, "Impulse power in dB", -150, 150)
    x = np.asarray(iq, dtype=np.complex128)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Expected a finite, nonempty 1-D IQ array.")
    power = (_number(reference_power, "Reference power", 0, 1e50)
             if reference_power is not None else float(np.mean(np.abs(x) ** 2)))
    if not 0 < power <= 1e50:
        raise ValueError("Supply a positive nominal reference power.")
    n = len(x)
    index = round(start_s * FS)
    if p.pa_headroom_db is not None:
        x = _pa(x, power, p.pa_headroom_db)
    y = _paths(x, p, seed, start_s)
    if p.tilt_db:
        carrier, samples = _oscillator(seed, p, start_s, n, reverse=reverse)
        y = y * carrier
    noise_stream = 12 if reverse else 4
    noise_var = power * (FS / SNR_REF_BW_HZ) * 10 ** (-snr_db / 10)
    y = y + math.sqrt(noise_var) * _gaussian(seed, noise_stream, index, n)
    if impulses_per_s > 0:
        mask = _rng(seed, noise_stream + 1, index).random(n) < impulses_per_s / FS
        impulses = _gaussian(seed, noise_stream + 2, index, n)
        y[mask] += math.sqrt(power * 10 ** (impulse_db / 10)) * impulses[mask]
    if p.tilt_db:
        if burst_capture:
            # The listening station records a separate leg after each switch.
            # Move only the integer buffer origin. Do not resample away the
            # clock error or provide the modem with the offset.
            step = FS // 25
            # samples is expressed on the transmitter grid. A whole buffer
            # at the receiver covers a slightly different number of samples
            # there. Preserve the fractional phase of the receiver clock.
            stride = (samples[-1]-samples[0])/(len(samples)-1) if len(samples) > 1 else 1.
            span = step*stride
            samples = samples - span * round(samples[0] / span)
        y = signal.convolve(y, _passband(p.tilt_db), mode="same")
        y = ndimage.map_coordinates(y, [samples], order=3, mode="grid-constant")
    return y.astype(np.complex64)
