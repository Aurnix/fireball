"""Tests for live audio DSP, soundcard/loopback backends, rigctld, and X6100 bridge."""

from __future__ import annotations

import time

import numpy as np
import pytest

from hf_ai_modem.constants import BASEBAND_FS_HZ, SCFDE_PROFILES
from hf_ai_modem.io import (
    AudioBackend,
    LoopbackAudioHub,
    MockRigctldServer,
    NullPTTController,
    RigctldClient,
    SoundcardAudioBackend,
    StreamingPassbandDDC,
    X6100ArdopSocketBridge,
    X6100RadioConfig,
    baseband_to_passband,
    float32_to_pcm16,
    generate_cwid_audio,
    is_seqpacket_supported,
    list_audio_devices,
    passband_to_baseband,
    pcm16_to_float32,
)
from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
from hf_ai_modem.l2_phy.sc_fde_tx import map_bits_to_symbols, sc_fde_tx_burst


def _compute_evm_db(ref_syms: np.ndarray, rx_syms: np.ndarray) -> float:
    """Measure normalized RMS EVM (dB) after best-fit complex gain alignment."""
    denom = np.vdot(ref_syms, ref_syms)
    if abs(denom) < 1e-12:
        return 0.0
    gain = np.vdot(ref_syms, rx_syms) / denom
    err = rx_syms - gain * ref_syms
    evm_rms = float(np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(gain * ref_syms) ** 2)))
    return float(20.0 * np.log10(max(evm_rms, 1e-12)))


@pytest.mark.parametrize(
    ("profile_name", "modulation", "bits_per_sym"),
    [
        ("scfde_2400", "pi/4-QPSK", 2),
        ("scfde_2400", "64-QAM", 6),
        ("scfde_2700", "16-APSK", 4),
    ],
)
def test_baseband_passband_roundtrip_scfde(
    profile_name: str,
    modulation: str,
    bits_per_sym: int,
) -> None:
    rng = np.random.default_rng(42)
    prof = SCFDE_PROFILES[profile_name]
    n_blocks = 4
    n_bits = n_blocks * prof.data_syms * bits_per_sym
    coded_bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)

    tx_iq, meta = sc_fde_tx_burst(coded_bits, modulation, profile=prof)
    audio = baseband_to_passband(tx_iq, fs_audio=48000, center_hz=1500.0, tx_gain=0.35, ramp_ms=5.0)

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert float(np.max(np.abs(audio))) <= 0.90 + 1e-6
    assert abs(audio.size - tx_iq.size * 5) <= 2

    rx_iq = passband_to_baseband(audio, fs_audio=48000, center_hz=1500.0)
    assert rx_iq.dtype == np.complex64
    assert rx_iq.ndim == 1

    llrs, diag = rx_demod_scfde_burst(
        rx_iq,
        modulation,
        n_blocks=meta["n_blocks"],
        n_coded_bits=meta["n_coded_bits"],
        profile=prof,
    )
    rx_bits = (llrs < 0.0).astype(np.uint8)
    bit_errors = int(np.sum(rx_bits != coded_bits))
    ref_syms = map_bits_to_symbols(coded_bits, modulation)
    evm_db = _compute_evm_db(ref_syms, diag.eq_symbols[: ref_syms.size])
    assert bit_errors == 0
    assert evm_db < -30.0
    assert abs(diag.cfo_est_hz) < 1.0
    assert diag.est_eff_noise_var < 0.02


def test_baseband_to_passband_peak_limit_and_edges() -> None:
    assert baseband_to_passband(np.zeros(0, dtype=np.complex64)).size == 0
    assert passband_to_baseband(np.zeros(0, dtype=np.float32)).size == 0

    t = np.arange(960, dtype=np.float64) / BASEBAND_FS_HZ
    iq = np.exp(1j * 2.0 * np.pi * 400.0 * t).astype(np.complex64)

    hot = baseband_to_passband(iq, fs_audio=48000, center_hz=1500.0, tx_gain=5.0, ramp_ms=5.0)
    assert hot.dtype == np.float32
    assert float(np.max(np.abs(hot))) <= 0.90 + 1e-6
    assert float(np.max(np.abs(hot))) > 0.89
    # Raised-cosine edges start and end cleanly at zero
    assert abs(float(hot[0])) < 1e-5
    assert abs(float(hot[-1])) < 1e-5

    muted = baseband_to_passband(iq, fs_audio=48000, center_hz=1500.0, tx_gain=0.0)
    assert np.all(muted == 0.0)


def test_passband_image_rejection_complex_tone() -> None:
    t_bb = np.arange(4800, dtype=np.float64) / BASEBAND_FS_HZ
    iq_in = np.exp(1j * 2.0 * np.pi * 700.0 * t_bb).astype(np.complex64)
    audio = baseband_to_passband(iq_in, fs_audio=48000, center_hz=1500.0, tx_gain=0.5, ramp_ms=5.0)
    iq_out = passband_to_baseband(audio, fs_audio=48000, center_hz=1500.0)

    # Compare steady-state interior (skip FIR settle + edge ramp)
    s = 400
    e = len(iq_out) - 400
    spec = np.abs(np.fft.fft(iq_out[s:e] * np.hanning(e - s)))
    freqs = np.fft.fftfreq(e - s, d=1.0 / BASEBAND_FS_HZ)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 700.0) < 10.0
    # Image at -3700 Hz aliases near -3700 Hz; ensure strong suppression
    img_mask = np.abs(freqs - (-3700.0)) < 150.0
    sig_mask = np.abs(freqs - 700.0) < 150.0
    ratio_db = 20.0 * np.log10(max(float(np.max(spec[img_mask])), 1e-12) / float(np.max(spec[sig_mask])))
    assert ratio_db < -50.0


@pytest.mark.parametrize("fs_audio", [48000, 19200])
def test_streaming_ddc_matches_oneshot_exact_rates(fs_audio: int) -> None:
    rng = np.random.default_rng(123 + fs_audio)
    prof = SCFDE_PROFILES["scfde_2400"]
    bits = rng.integers(0, 2, size=3 * prof.data_syms * 2, dtype=np.uint8)
    tx_iq, _ = sc_fde_tx_burst(bits, "pi/4-QPSK", profile=prof)
    audio = baseband_to_passband(tx_iq, fs_audio=fs_audio, center_hz=1500.0, tx_gain=0.4, ramp_ms=5.0)

    oneshot = passband_to_baseband(audio, fs_audio=fs_audio, center_hz=1500.0)

    ddc = StreamingPassbandDDC(fs_audio=fs_audio, center_hz=1500.0)
    chunk_sizes = [1, 17, 333, 960, 7, 1024, 513, 3, 250, 99]
    parts: list[np.ndarray] = []
    pos = 0
    ci = 0
    while pos < audio.size:
        n = chunk_sizes[ci % len(chunk_sizes)]
        ci += 1
        parts.append(ddc.process(audio[pos : pos + n]))
        pos += n
    streamed = np.concatenate(parts)

    assert streamed.dtype == np.complex64
    assert streamed.shape == oneshot.shape
    max_err = float(np.max(np.abs(streamed - oneshot)))
    assert max_err < 1e-5

    # Verify reset() reproduces identical output
    ddc.reset()
    again = ddc.process(audio)
    assert float(np.max(np.abs(again - oneshot))) < 1e-6


def test_streaming_ddc_non_integer_rate_fallback() -> None:
    fs_audio = 44100
    t_bb = np.arange(9600, dtype=np.float64) / BASEBAND_FS_HZ
    iq_in = np.exp(1j * 2.0 * np.pi * 500.0 * t_bb).astype(np.complex64)
    audio = baseband_to_passband(iq_in, fs_audio=fs_audio, center_hz=1500.0, tx_gain=0.4, ramp_ms=5.0)

    ddc = StreamingPassbandDDC(fs_audio=fs_audio, center_hz=1500.0)
    chunks = [ddc.process(audio[i : i + 1000]) for i in range(0, audio.size, 1000)]
    chunks.append(ddc.flush())
    iq_out = np.concatenate(chunks)

    assert iq_out.dtype == np.complex64
    assert abs(iq_out.size - iq_in.size) <= 10
    s, e = 600, iq_out.size - 600
    spec = np.abs(np.fft.fft(iq_out[s:e] * np.hanning(e - s)))
    freqs = np.fft.fftfreq(e - s, d=1.0 / BASEBAND_FS_HZ)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 500.0) < 10.0


def test_generate_cwid_audio_timing_tone_and_shaping() -> None:
    assert generate_cwid_audio("").size == 0
    assert generate_cwid_audio("   ").size == 0

    fs = 48000
    wpm = 20.0
    tone_hz = 750.0
    gain = 0.25
    # "K6PGV" -> K(-.-)=9, 6(-....)=11, P(.--.)=11, G(--.)=9, V(...-)=9 -> 49 + 4*3 = 61 dits
    audio = generate_cwid_audio("K6PGV", wpm=wpm, tone_hz=tone_hz, fs_audio=fs, gain=gain)
    assert audio.dtype == np.float32
    assert audio.size > 0
    assert float(np.max(np.abs(audio))) <= gain + 1e-6
    assert float(np.max(np.abs(audio))) > 0.9 * gain

    expected_units = (9 + 11 + 11 + 9 + 9) + 4 * 3
    expected_s = expected_units * (1.2 / wpm)
    actual_s = audio.size / float(fs)
    assert abs(actual_s - expected_s) < 0.001

    # Key-click raised-cosine shaping starts & ends cleanly at zero
    assert abs(float(audio[0])) < 1e-5
    assert abs(float(audio[-1])) < 1e-5

    # Dominant tone frequency matches tone_hz
    spec = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / fs)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - tone_hz) < 5.0

    # Portable callsign with slash and word space works cleanly
    portable = generate_cwid_audio("DE K6PGV/P", wpm=25.0, tone_hz=700.0, fs_audio=fs, gain=0.2)
    assert portable.dtype == np.float32
    assert portable.size > 0
    assert float(np.max(np.abs(portable))) <= 0.2 + 1e-6


def test_rigctld_client_mock_server_cat_and_failsafes() -> None:
    null_ptt = NullPTTController()
    assert not null_ptt.get_ptt()
    null_ptt.set_ptt(True)
    assert null_ptt.get_ptt()
    null_ptt.close()
    assert not null_ptt.get_ptt()

    with MockRigctldServer(freq_hz=14074000.0, mode="PKTUSB", passband_hz=2400, s_meter_db=-12.0) as srv:
        with RigctldClient(srv.host, srv.port, timeout_s=2.0, tx_watchdog_s=5.0) as rig:
            assert not rig.get_ptt()
            rig.set_ptt(True)
            assert rig.get_ptt()
            assert srv.ptt is True
            rig.set_ptt(False)
            assert not rig.get_ptt()
            assert srv.ptt is False

            assert rig.get_freq() == pytest.approx(14074000.0)
            rig.set_freq(7078000.0)
            assert rig.get_freq() == pytest.approx(7078000.0)
            assert srv.freq_hz == pytest.approx(7078000.0)

            assert rig.get_mode() == ("PKTUSB", 2400)
            rig.set_mode("USB", 2700)
            assert rig.get_mode() == ("USB", 2700)
            assert (srv.mode, srv.passband_hz) == ("USB", 2700)

            assert rig.get_s_meter() == pytest.approx(-12.0)

        # Context manager must force PTT off even if an exception escapes
        with pytest.raises(RuntimeError, match="boom"):
            with RigctldClient(srv.host, srv.port, timeout_s=2.0, tx_watchdog_s=5.0) as rig:
                rig.set_ptt(True)
                assert srv.ptt is True
                raise RuntimeError("boom")
        assert srv.ptt is False

        # Background TX watchdog automatically unkeys after tx_watchdog_s
        with RigctldClient(srv.host, srv.port, timeout_s=2.0, tx_watchdog_s=0.15) as rig:
            rig.set_ptt(True)
            assert srv.ptt is True
            deadline = time.monotonic() + 1.0
            while srv.ptt and time.monotonic() < deadline:
                time.sleep(0.02)
            assert srv.ptt is False
            assert rig.watchdog_tripped is True

            # Re-keying after quick unkey must not be aborted by stale timer
            rig.set_ptt(True)
            time.sleep(0.05)
            rig.set_ptt(False)
            rig.set_ptt(True)
            time.sleep(0.08)
            assert srv.ptt is True
            rig.set_ptt(False)
            assert srv.ptt is False


def test_loopback_hub_delivery_noise_floor_and_channel_fn() -> None:
    calls: list[int] = []

    def _attenuate_and_bias(x: np.ndarray) -> np.ndarray:
        calls.append(x.size)
        return (0.5 * x).astype(np.float32)

    hub = LoopbackAudioHub(
        fs_audio=48000,
        channel_fn=_attenuate_and_bias,
        noise_std=0.01,
        seed=99,
        realtime=False,
    )
    with hub.station_a as a, hub.station_b as b:
        assert isinstance(a, AudioBackend)
        assert a.fs_audio == 48000

        # Silent peer produces realistic continuous Gaussian noise floor
        silent = b.read_audio(24000, timeout_s=0.1)
        assert silent is not None and silent.size == 24000
        assert silent.dtype == np.float32
        rms = float(np.sqrt(np.mean(silent ** 2)))
        assert 0.007 < rms < 0.013

        # Passband SC-FDE burst A -> B traverses channel_fn cleanly
        rng = np.random.default_rng(7)
        prof = SCFDE_PROFILES["scfde_2400"]
        bits = rng.integers(0, 2, size=2 * prof.data_syms * 2, dtype=np.uint8)
        tx_iq, meta = sc_fde_tx_burst(bits, "pi/4-QPSK", profile=prof)
        tx_audio = baseband_to_passband(tx_iq, fs_audio=48000, center_hz=1500.0, tx_gain=0.4)

        a.write_audio(tx_audio)
        assert calls == [tx_audio.size]

        rx_audio = b.read_audio(tx_audio.size + 4800, timeout_s=0.1)
        assert rx_audio is not None and rx_audio.size == tx_audio.size + 4800
        # First segment matches channel_fn output exactly
        assert np.allclose(rx_audio[: tx_audio.size], 0.5 * tx_audio, atol=1e-6)
        # Trailing shortfall is continuous background noise
        tail_rms = float(np.sqrt(np.mean(rx_audio[tx_audio.size :] ** 2)))
        assert 0.007 < tail_rms < 0.013

        # Full demod over virtual cable
        rx_iq = passband_to_baseband(rx_audio, fs_audio=48000, center_hz=1500.0)
        llrs, _ = rx_demod_scfde_burst(
            rx_iq,
            "pi/4-QPSK",
            n_blocks=meta["n_blocks"],
            n_coded_bits=meta["n_coded_bits"],
            profile=prof,
        )
        assert int(np.sum((llrs < 0.0).astype(np.uint8) != bits)) == 0

        # Bidirectional B -> A and flush_rx
        b.write_audio(np.ones(1000, dtype=np.float32))
        a.flush_rx()
        after_flush = a.read_audio(1000, timeout_s=0.05)
        assert after_flush is not None
        assert float(np.sqrt(np.mean(after_flush ** 2))) < 0.05

    # Determinism check with identical seed
    hub1 = LoopbackAudioHub(fs_audio=48000, noise_std=0.02, seed=1234, realtime=False)
    hub2 = LoopbackAudioHub(fs_audio=48000, noise_std=0.02, seed=1234, realtime=False)
    with hub1.station_b as b1, hub2.station_b as b2:
        n1 = b1.read_audio(4096)
        n2 = b2.read_audio(4096)
        assert n1 is not None and n2 is not None
        assert np.array_equal(n1, n2)


def test_soundcard_helpers_and_half_duplex_gating() -> None:
    devs = list_audio_devices()
    assert isinstance(devs, list)
    for d in devs:
        assert isinstance(d, dict)

    backend = SoundcardAudioBackend(fs_audio=48000, blocksize=960, post_tx_mute_ms=50.0)
    backend._running = True
    sample = np.full((960, 1), 0.25, dtype=np.float32)

    # Normal RX enqueues
    backend._on_rx(sample, 960, None, None)
    got = backend.read_audio(960, timeout_s=0.1)
    assert got is not None and np.allclose(got, 0.25)

    # Active TX drops RX
    backend._tx_active = True
    backend._on_rx(sample, 960, None, None)
    assert backend.read_audio(960, timeout_s=0.02) is None

    # Post-TX mute tail drops RX
    backend._tx_active = False
    backend._mute_until = time.monotonic() + 0.2
    backend._on_rx(sample, 960, None, None)
    assert backend.read_audio(960, timeout_s=0.02) is None

    # After mute window clears, RX resumes
    backend._mute_until = 0.0
    backend._on_rx(sample, 960, None, None)
    got2 = backend.read_audio(960, timeout_s=0.1)
    assert got2 is not None and np.allclose(got2, 0.25)
    backend._running = False


def test_x6100_bridge_pcm16_and_platform_guard() -> None:
    # PCM16 conversion roundtrip
    orig = np.array([-1.0, -0.5, 0.0, 0.25, 0.9, 1.5], dtype=np.float32)
    raw = float32_to_pcm16(orig)
    assert len(raw) == 2 * orig.size
    back = pcm16_to_float32(raw)
    assert back.dtype == np.float32
    assert np.allclose(back[:5], orig[:5], atol=1e-4)
    assert back[5] <= 1.0

    with pytest.raises(ValueError, match="even"):
        pcm16_to_float32(b"\x01\x02\x03")

    cfg = X6100RadioConfig(callsign="K6PGV")
    bridge = X6100ArdopSocketBridge(cfg, rig=NullPTTController())
    assert bridge.fs_audio == cfg.fs_audio
    if not is_seqpacket_supported():
        with pytest.raises(RuntimeError, match="SOCK_SEQPACKET"):
            bridge.connect()
