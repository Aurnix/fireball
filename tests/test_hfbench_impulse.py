"""Receiver-only cancellation on blind audio and independent synthetic pulses."""
import numpy as np
import pytest
from scipy import signal

from hf_ai_modem.hfbench import FS, frames, link, ofdm


def _frame(mode="ofdm256"):
    payload = np.random.default_rng(5601).bytes(ofdm.capacity(mode))
    burst = ofdm.shape(np.pad(ofdm.encode(payload, mode), (481, 612))).astype(np.complex128)
    return payload, burst


def _add_pulses(x, symbols):
    # Independent voice filter and fractional delay. Neither the kernel nor
    # the disturbance positions are passed to acquisition or cancellation.
    kernel = signal.firwin(103, 1390, fs=FS, window=("kaiser", 6.5))
    for i, slot in enumerate(symbols):
        pos = 481 + slot*ofdm._STEP + ofdm._CP + 93 + 23*i
        pulse = .65*kernel + .35*np.roll(kernel, 1)
        x[pos-51:pos+52] += 7.1*np.exp(1.4j*i)*pulse


@pytest.mark.parametrize("mode", ["ofdm256", "ofdm64", "ack"])
def test_impulse_repair_bypasses_verified_frames(monkeypatch, mode):
    def unexpected(*args, **kwargs):
        pytest.fail("Cancellation attempted on a CRC-valid frame")

    payload, x = _frame(mode)
    monkeypatch.setattr(ofdm, "_impulse_fft", unexpected)
    clean, = ofdm.scan(x, mode)
    assert clean["payload"] == payload
    assert ofdm.scan(x, mode, impulse_repair=True) == [clean]


def test_filtered_pulses_recover_unknown_data_and_gain():
    payload, x = _frame()
    _add_pulses(x, [3, 5, 8, 10, 14, 16])
    rng = np.random.default_rng(775)
    x += .09*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))/np.sqrt(2)
    x *= .048*np.exp(1j*(1.27 + 2*np.pi*11.3*np.arange(len(x))/FS))
    standard, = ofdm.scan(x, "ofdm256")
    assert standard["payload"] is None and "impulse_repaired" not in standard
    assert [standard] == ofdm.scan(x, "ofdm256", impulse_repair=False)
    recovered, = ofdm.scan(x, "ofdm256", impulse_repair=True)
    assert recovered["payload"] == payload and recovered["impulse_repaired"] is True
    assert recovered["start"] == standard["start"] == 481
    assert recovered["cfo_hz"] == pytest.approx(11.3, abs=.15)


@pytest.mark.parametrize("symbol", [0, 1, 7])
def test_projection_removes_corruption_from_training_and_data(symbol):
    payload, x = _frame()
    active = slice(481, 481 + ofdm.samples("ofdm256") - ofdm._W)
    # Compare to the constellation before peak limiting. A clipped OFDM
    # crest itself produces a broadband error that can also be recovered.
    ideal = ofdm._fft(ofdm.encode(payload, "ofdm256")[:-ofdm._W], 0.)
    _add_pulses(x, [symbol])
    noisy = ofdm._fft(x[active], 0.)
    fixed = ofdm._impulse_fft(x[active], 0., require_evidence=True)
    assert fixed is not None
    assert np.linalg.norm(fixed-ideal) < .45*np.linalg.norm(noisy-ideal)
    assert np.linalg.norm(fixed[symbol]-ideal[symbol]) < .25*np.linalg.norm(noisy[symbol]-ideal[symbol])


def test_second_attempt_never_releases_unverified_bytes():
    _, x = _frame()
    _add_pulses(x, [1, 4])
    x[len(x)//3:] = 0
    standard, = ofdm.scan(x, "ofdm256")
    assert standard["payload"] is None
    assert ofdm.scan(x, "ofdm256", impulse_repair=True) == [standard]
    assert ofdm.scan(x[:1600], "ofdm256", partials=True, impulse_repair=True) == (
        ofdm.scan(x[:1600], "ofdm256", partials=True)
    )


def test_independent_pcm_capture_preserves_verified_frames():
    mode = "ofdm256"
    data = frames.source(mode, 12, 750)
    samples = frames.render(data, mode, list(range(12)))
    rx = link._path(samples, "skywave", 32, 750, 0., impulses_per_s=2.)
    before = ofdm.scan(rx, mode)
    after = ofdm.scan(rx, mode, impulse_repair=True)
    assert len(before) == len(after)
    assert any(d.get("impulse_repaired") for d in after)
    for old, new in zip(before, after):
        if old["payload"] is not None:
            assert old == new
        if new["payload"] is not None:
            tag, count, seq, _, _, part = frames.unpack(new["payload"], mode)
            assert tag == frames.tag(data) and count == 12
            assert part == data[seq*frames.size(mode):(seq+1)*frames.size(mode)]
