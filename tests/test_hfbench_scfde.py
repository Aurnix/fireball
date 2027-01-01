"""Offline tests through the independent 2.7 kHz single-carrier scanner."""
from __future__ import annotations

import zlib

import numpy as np
import pytest
from scipy import signal

from hf_ai_modem.hfbench import FS, audio, channel, sc_code, scfde
from hf_ai_modem.l1_sim.watterson import apply_cfo_sfo, apply_ssb_filter


def _pattern(mode):
    return (bytes(range(256)) * 8)[:scfde.capacity(mode)]


@pytest.mark.parametrize("mode, length, fingerprint", [
    ("sc256", 1746, 0xC8F207D9),
    ("sc64", 1196, 0xFC7E3650),
])
def test_wire_vector_fec_and_crc(mode, length, fingerprint):
    assert scfde.capacity(mode) == length
    assert scfde.samples(mode) == 11040
    p = _pattern(mode)
    codec = sc_code.code(mode)
    symbols = sc_code.map_bytes(p, codec)
    # A pinned ordered sequence of QAM labels catches coordinated TX/RX
    # changes to the CRC, interleaving, whitening or LDPC rate matching.
    labels = np.argmin(abs(symbols[:, None] - codec.mapper), axis=1).astype("u1")
    assert zlib.crc32(labels.tobytes()) == fingerprint
    llr = sc_code.unmap_llrs(symbols, np.full(len(symbols), .001), codec)
    assert sc_code.decode(llr, codec) == (p, 0)
    llr[:32] *= -0.05
    assert sc_code.decode(llr, codec, iterations=0)[0] is None
    recovered, iterations = sc_code.decode(llr, codec)
    assert recovered == p and iterations > 0
    with pytest.raises(ValueError):
        sc_code.decode(llr[1:], codec)
    llr[7] = np.nan
    with pytest.raises(ValueError):
        sc_code.decode(llr, codec)


@pytest.mark.parametrize("mode", scfde.MODES)
def test_framing_back_to_back_with_unknown_start_scale_and_phase(mode):
    n = scfde.capacity(mode)
    data = [bytes(n), _pattern(mode), b"\xff" * n, np.random.default_rng(48).bytes(n)]
    frames = [scfde.encode(packet, mode) for packet in data]
    for x in frames:
        assert x.dtype == np.complex64
        assert np.mean(abs(x)**2) == pytest.approx(1, abs=2e-6)
        assert np.max(abs(x)) < 2.8
    x = np.pad(np.concatenate(frames) * .002 * np.exp(2.8j), (3713, 7))
    found = scfde.scan(x, mode)
    assert [d["payload"] for d in found] == data
    assert [d["start"] for d in found] == [3713 + i * len(frames[0]) for i in range(len(data))]
    assert all(d["evm_pct"] < 2.0 for d in found)


@pytest.mark.parametrize("mode", scfde.MODES)
@pytest.mark.parametrize("direction", [-1, 1])
def test_fractional_clock_drift_frequency_offset_and_causal_ssb_filter(mode, direction):
    rng = np.random.default_rng(21)
    data = [rng.bytes(scfde.capacity(mode)) for _ in range(4)]
    x = np.pad(np.concatenate([scfde.encode(p, mode) for p in data]), (1234, 1103))
    y = apply_cfo_sfo(x, cfo_hz=80 * direction, sfo_ppm=125 * direction)
    y = apply_ssb_filter(y, half_bw_hz=1350, ripple_db=.25, order=6)
    y = channel.apply(y, "awgn", 32, 42, reference_power=1)
    # A real WAV reader will generally have no shared sample clock with
    # the transmitter. Round-trip a second, independent audio sample rate.
    pcm = audio.to_pcm(y)
    mic = np.rint(signal.resample_poly(pcm.astype(np.float64), 147, 160)).astype("<i2")
    found = scfde.scan(audio.from_pcm(mic, 44100), mode)
    assert [d["payload"] for d in found] == data
    for d in found:
        assert d["cfo_hz"] == pytest.approx(80 * direction, abs=.25)
        assert d["evm_pct"] < 5


@pytest.mark.parametrize("mode, snr", [("sc256", 35), ("sc64", 27)])
def test_feedback_detector_recovers_equal_strength_echo(mode, snr):
    payload = _pattern(mode)
    x = np.pad(scfde.encode(payload, mode), 256)
    # The zero padding exceeds the echo delay. The equal-amplitude paths
    # produce spectral nulls that defeat the first linear MMSE pass.
    echo = np.exp(.76j) * np.roll(x, 9)
    y = channel.apply((x + echo) / np.sqrt(2), "awgn", snr, 56, reference_power=1)
    rec, = scfde.scan(y, mode)
    assert rec["payload"] == payload
    assert rec["turbo_used"] if mode == "sc256" else rec["sequence_used"]
    assert rec["iterations"] >= 24


def test_ldpc_guided_equalization_in_a_slow_selective_fade():
    mode = "sc256"
    payload = _pattern(mode)
    tx = np.pad(scfde.encode(payload, mode), 256)
    # A reproducible equal-power link whose linear and bidirectional
    # sequence estimates alone both fail to recover the codeword.
    rx = channel.apply(tx, "skywave", 30, 13, reference_power=1)
    rec, = scfde.scan(rx, mode)
    assert rec["payload"] == payload
    assert rec["turbo_used"] and not rec["sequence_used"]
    assert 24 < rec["iterations"] <= 24 + 6 * 5 + 24
    assert 0 < rec["evm_pct"] < 12


def test_unusable_data_symbols_skip_iterative_channel_fit():
    mode = "sc256"
    tx = scfde.encode(_pattern(mode), mode)
    rx = tx.copy()
    rx[scfde._START:] = 0
    rec, = scfde.scan(rx, mode)
    assert rec["payload"] is None
    assert not rec["turbo_used"] and not rec["sequence_used"]


@pytest.mark.parametrize("profile, snr", [("stable", 27), ("drift", 30)])
def test_long_uncued_16bit_audio_with_radio_impairments(profile, snr):
    rng = np.random.default_rng(7137)
    packets = [rng.bytes(scfde.capacity("sc256")) for _ in range(8)]
    tx = np.pad(np.concatenate([scfde.encode(p, "sc256") for p in packets]), (252, 386))
    pcm = audio.to_pcm(tx)
    lv = audio.Levels()
    lv.add(pcm)
    meter = lv.report()
    assert 2300 < meter["occupied_99_hz"] <= 2700
    assert meter["clip_pct"] == 0
    y = channel.apply(audio.from_pcm(pcm) / .16, profile, snr, 912,
                      start_s=58.9, reference_power=1)
    rx = audio.from_pcm(audio.to_pcm(y, gain=.08))
    found = scfde.scan(rx, "sc256")
    assert [r["payload"] for r in found] == packets
    assert sum(len(v) * 8 for v in packets) * FS / len(tx) > 11000


@pytest.mark.parametrize("mode", scfde.MODES)
def test_no_output_from_wrong_mode_corruption_truncation_and_noise(mode):
    tx = scfde.encode(_pattern(mode), mode)
    other = "sc64" if mode == "sc256" else "sc256"
    bad = tx.copy()
    bad[900:7400] = 0
    for rx, selected in [(tx, other), (bad, mode), (tx[:-420], mode)]:
        obs, = scfde.scan(rx, selected)
        assert obs["payload"] is None
        assert obs["evm_pct"] is None
    z = np.zeros(3 * FS, dtype=np.complex64)
    noise = channel.apply(z, "awgn", 5, 9, reference_power=1)
    for rx in ([], z[:45], z, noise):
        assert not scfde.scan(rx, mode)


def test_strict_wire_contract():
    for fn in (scfde.samples, scfde.capacity):
        with pytest.raises(ValueError):
            fn("unknown")
    n = scfde.capacity("sc256")
    for bad in [None, "x" * n, bytes(n - 1), bytes(n + 1)]:
        with pytest.raises(ValueError):
            scfde.encode(bad, "sc256")
    for bad in [np.zeros((4, 2)), [np.nan], [np.inf]]:
        with pytest.raises(ValueError):
            scfde.scan(bad, "sc256")
