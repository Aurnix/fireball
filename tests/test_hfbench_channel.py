"""Calibration checks for the 2.7 kHz bench, independent of receiver logic."""
import json

import numpy as np
import pytest
from scipy import signal

from hf_ai_modem.hfbench import channel as c


def test_nominal_awgn_and_scale():
    # Measure in the specified 2500 Hz, not the entire 9.6 kHz IQ sample band.
    x = np.ones(10 * c.FS, dtype=np.complex64) * (1.0 - 2.0j)
    y = c.apply(x, "awgn", 25, 109)
    assert y.shape == x.shape and y.dtype == np.complex64
    noise = y - x
    bins = np.fft.fftfreq(len(x), 1 / c.FS)
    psd = np.abs(np.fft.fft(noise)) ** 2 / len(x) ** 2
    snr = 10 * np.log10(5 / psd[abs(bins) < 1250].sum())
    assert snr == pytest.approx(25, abs=0.1)
    assert np.mean(abs(noise) ** 2) == pytest.approx(5 * 3.84 * 10 ** -2.5, rel=0.02)
    np.testing.assert_array_equal(c.apply(x * 2, "awgn", 25, 109), y * 2)
    assert not np.array_equal(c.apply(x, "awgn", 25, 110), y)


@pytest.mark.parametrize("name", c.PROFILES)
def test_coherence_at_random_access_offsets(name):
    # Split a leg and leave a gap. Compare after allowing filter transients,
    # clock slip and fractional delay near the two new artificial edges.
    rng = np.random.default_rng(731)
    x = rng.normal(size=43210) + 1j * rng.normal(size=43210)
    first, last = 13492, 38107
    opts = dict(profile=name, snr_db=22, seed=144, reference_power=2, impulses_per_s=15)
    y = c.apply(x, **opts, start_s=24.5)
    mid = c.apply(x[first:last], **opts, start_s=24.5 + first / c.FS)
    np.testing.assert_allclose(mid[200:-200], y[first + 200:last - 200], rtol=0, atol=2e-6)
    np.testing.assert_array_equal(y, c.apply(x, **opts, start_s=24.5))
    assert json.loads(json.dumps(c.describe(name), allow_nan=False))["name"] == name


@pytest.mark.parametrize("profile,spread,delay", [
    ("good", 0.1, 0.5), ("moderate", 0.5, 1.0), ("poor", 1.0, 2.0),
])
def test_midlatitude_statistics(profile, spread, delay):
    p = c.PROFILES[profile]
    assert p.scattered_first_path and p.echo_db == 0.0
    assert (p.spread_hz, p.delay_ms) == (spread, delay)
    # Sample the same scatter process at a low rate to observe 3000 / D
    # seconds. A short renormalized FFT realization would fail this test.
    rate = 24 * spread
    z, w = (c._tap(42, stream, spread, 0.037, 72000, sample_rate=rate) for stream in (1, 2))
    assert abs(np.mean(z)) < 0.05
    assert np.mean(abs(z) ** 2) == pytest.approx(1.0, abs=0.04)
    assert np.var(z.real) == pytest.approx(0.5, abs=0.035)
    assert np.var(z.imag) == pytest.approx(0.5, abs=0.035)
    assert abs(np.mean(z * w.conj())) < 0.05
    assert np.mean(abs(z) ** 2 < 0.1) == pytest.approx(1 - np.exp(-0.1), abs=0.01)
    # The Fourier transform of the Gaussian PSD at lag 0.5 / D.
    assert abs(np.mean(z[12:] * z[:-12].conj()) - np.exp(-np.pi ** 2 / 8)) < 0.05
    f, psd = signal.periodogram(z, fs=rate, window="hann", detrend=False, return_onesided=False)
    measured = 2 * np.sqrt(np.sum(psd * f ** 2) / np.sum(psd))
    assert measured == pytest.approx(spread, rel=0.03)


def test_skywave_shares_quiet_path_and_stable_radio():
    quiet, stable, sky = (c.PROFILES[name] for name in ("good", "stable", "skywave"))
    x = np.ones(6000)
    np.testing.assert_array_equal(c._paths(x, quiet, 91, 4.2), c._paths(x, sky, 91, 4.2))
    assert sky.tilt_db == stable.tilt_db and sky.pa_headroom_db == stable.pa_headroom_db
    for a, b in zip(c._oscillator(91, sky, 4.2, len(x)), c._oscillator(91, stable, 4.2, len(x))):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(c.apply(x, "good", 32, 91), c.apply(x, "skywave", 32, 91))


def test_reverse_shares_fades_but_not_noise():
    n = 4 * c.FS
    x = np.ones(n)
    args = dict(profile="good", seed=6, start_s=12., reference_power=1)
    # With the clocks and noise effectively absent, the same-time impulse
    # response is reciprocal. A later reply encounters the evolved path.
    y = c.apply(x, snr_db=180, **args)
    z = c.apply(x, snr_db=180, reverse=True, **args)
    np.testing.assert_allclose(y, z, rtol=0, atol=3e-7)
    later = c.apply(x, snr_db=180, reverse=True, **{**args, "start_s": 12.5})
    np.testing.assert_allclose(y[c.FS//2+64:-64], later[64:-c.FS//2-64], rtol=0, atol=3e-7)
    a = c.apply(x * 0, snr_db=0, **args)
    b = c.apply(x * 0, snr_db=0, reverse=True, **args)
    np.testing.assert_array_equal(b, c.apply(x * 0, snr_db=0, reverse=True, **args))
    assert abs(np.vdot(a, b)) < .03 * np.linalg.norm(a) * np.linalg.norm(b)
    forward = c.apply(x * 0, snr_db=0, impulses_per_s=120, **args) != a
    back = c.apply(x * 0, snr_db=0, impulses_per_s=120, reverse=True, **args) != b
    assert (forward != back).sum() > 600


@pytest.mark.parametrize("profile", ["stable", "drift", "skywave"])
def test_swapped_radio_reverses_wander_and_clock(profile):
    p = c.PROFILES[profile]
    a, u = c._oscillator(43, p, 44., c.FS)
    b, v = c._oscillator(43, p, 44., c.FS, reverse=True)
    np.testing.assert_allclose(a * b, 1, atol=1e-12, rtol=0)
    ratio = (u[-1] - u[0]) / (c.FS - 1)
    np.testing.assert_allclose(v * ratio + u[0], np.arange(c.FS), atol=1e-9, rtol=0)
    # Also exercise the public signal path, not just the oscillators.
    tone = np.ones(c.FS)
    forward = c.apply(tone, profile, 120, 43, start_s=44.)
    reverse = c.apply(tone, profile, 120, 43, start_s=44., reverse=True)
    def frequency(y):
        return np.angle(np.vdot(y[160:-161], y[161:-160])) * c.FS / (2*np.pi)
    assert frequency(forward) * frequency(reverse) < 0


def test_short_fades_do_not_get_normalized_away():
    x = np.ones(c.FS, dtype=np.complex64)
    tx = c.apply(x, "good", 180, 42)
    assert np.std(np.abs(tx[100:-100])) > 0.004  # evolves within a second
    # Noise stays at its nominal level through a deep fade.
    faded = c.apply(x, "good", 27, 42)
    thermal = c.apply(np.zeros_like(x), "good", 27, 42, reference_power=1)
    np.testing.assert_allclose(faded - tx, thermal, atol=3e-7)
    power = [abs(c.apply(x[:160], "good", 150, seed)[80]) ** 2 for seed in range(128)]
    assert np.mean(power) == pytest.approx(1, abs=0.2)
    assert np.std(power) > 0.7


@pytest.mark.parametrize("delay", [0.20, 0.50, 1.0, 2.0])
def test_fractional_delays(delay):
    kernel = c._delay_kernel(delay)
    frequencies = np.linspace(-1350, 1350, 81)
    response = signal.freqz(kernel, worN=frequencies, fs=c.FS)[1]
    advance = np.exp(2j * np.pi * frequencies * (delay / 1000 + len(kernel) // 2 / c.FS))
    np.testing.assert_allclose(response * advance, 1, rtol=0, atol=3e-5)


@pytest.mark.parametrize("name", ["stable", "drift"])
def test_impaired_radio_profiles(name):
    p = c.PROFILES[name]
    assert p.echo_db < 0 and not p.scattered_first_path
    assert p.delay_ms > 0 and p.spread_hz > 0
    a, t = c._oscillator(42, p, 10.0, 3 * c.FS)
    cfo = np.angle(a[1:] * a[:-1].conj()) * c.FS / (2 * np.pi)
    assert np.all(np.abs(abs(cfo) - p.cfo_hz) <= p.wander_hz + 1e-6)
    assert np.ptp(cfo) > 0.03
    assert abs(np.mean(np.diff(t) - 1) * 1e6) == pytest.approx(p.clock_ppm)
    a2, t2 = c._oscillator(42, p, 90.0, 32)
    assert abs(t2[0] - t[0]) == pytest.approx(c.FS * 80 * p.clock_ppm / 1e6)
    assert not np.allclose(a2, a[:32])
    response = signal.freqz(c._passband(p.tilt_db), worN=np.array([-1200, 1200, 1600]), fs=c.FS)[1]
    assert 20 * np.log10(abs(response[0] / response[1])) == pytest.approx(p.tilt_db)
    assert abs(response[2]) < 0.001
    x = np.array([0.1j, 1j, 4j, 1000j])
    y = c._pa(x, 1, p.pa_headroom_db)
    assert y[0] == pytest.approx(x[0])
    assert abs(y[-1]) ** 2 == pytest.approx(10 ** (p.pa_headroom_db / 10))
    assert (np.diff(abs(y)) > 0).all() and (np.diff(abs(y / x)) < 0).all()


def test_impulse_rate_and_silence():
    x = np.zeros(10 * c.FS, dtype=np.complex64)
    dark = c.apply(x, "awgn", 35, 8, reference_power=1)
    qrn = c.apply(x, "awgn", 35, 8, reference_power=1, impulses_per_s=100, impulse_db=10)
    impulses = qrn[qrn != dark] - dark[qrn != dark]
    assert 875 <= len(impulses) <= 1125
    assert np.mean(abs(impulses) ** 2) == pytest.approx(10, abs=1.5)


@pytest.mark.parametrize("extra", [
    {"seed": -1}, {"seed": True}, {"seed": 1.5}, {"start_s": float("nan")},
    {"snr_db": float("-inf")}, {"reference_power": 0}, {"impulses_per_s": -1},
    {"profile": "unknown"}, {"iq": []}, {"iq": [[0.1]]}, {"iq": [np.nan]}, {"iq": [0j]},
    {"reverse": "false"},
])
def test_bad_settings(extra):
    with pytest.raises(ValueError):
        c.apply(**dict(dict(iq=[1j], profile="awgn", snr_db=27, seed=42), **extra))
