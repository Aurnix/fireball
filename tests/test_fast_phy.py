"""In-memory waveform, blind streaming RX and control/data discrimination tests."""

import numpy as np
import pytest

from hf_ai_modem.arq import frames
from hf_ai_modem.arq.detector import StreamingPreambleDetector, expected_burst_len
from hf_ai_modem.arq.frames import (
    CONTROL_PROFILE,
    FAST_CONTROL_BLOCKS,
    FAST_CONTROL_N_TX_BITS,
    FAST_CONTROL_PROFILE,
    ControlFrame,
    ControlFrameType,
    decode_control_burst,
    encode_control_burst,
    estimate_snr_2500_from_diag,
)
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.constants import BASEBAND_FS_HZ, MCS_TABLE, SCFDE_PROFILES, SNR_REF_BW_HZ
from hf_ai_modem.io.audio_dsp import StreamingPassbandDDC, baseband_to_passband
from hf_ai_modem.l1_sim import add_awgn_snr2500
from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.harq import CSITelemetry
from hf_ai_modem.modem import make_ldpc_for_mcs


def _frame(kind=ControlFrameType.ACK):
    return ControlFrame(
        frame_type=kind, session_id=91, src_call="K6PGV", seq=65535,
        ack_bitmap=0b10101, next_mcs=6, rx_window=5, flags=1,
        csi=CSITelemetry(snr_2500_db=10.0, doppler_hz=0.5, recommended_mcs=6),
    )


@pytest.mark.parametrize("kind", [ControlFrameType.ACK, ControlFrameType.NACK, ControlFrameType.ACK_POLL])
def test_fast_control_preserves_frame_and_robust_default(kind):
    frame = _frame(kind)
    assert ControlFrame.unpack(frame.pack()) == frame
    robust = encode_control_burst(frame)
    fast = encode_control_burst(frame, fast=True)
    assert robust.size / BASEBAND_FS_HZ == 1.645
    assert fast.size / BASEBAND_FS_HZ == 0.300
    assert FAST_CONTROL_BLOCKS == 4 and FAST_CONTROL_N_TX_BITS == 336
    assert decode_control_burst(robust)[0] == frame
    assert decode_control_burst(fast, fast=True)[0] == frame


def test_fast_control_rejects_bad_crc_even_with_valid_ldpc(monkeypatch):
    crc = frames.crc16_ccitt
    with monkeypatch.context() as patch:
        patch.setattr(frames, "crc16_ccitt", lambda data: crc(data) ^ 1)
        tx = encode_control_burst(_frame(), fast=True)
    frame, diag = decode_control_burst(tx, fast=True, osd_order=0)
    assert diag is not None and frame is None


@pytest.mark.parametrize("snr,cfo", [(0, -35), (10, 0), (20, 25)])
def test_fast_blind_rx_through_48k_audio(snr, cfo):
    frame = _frame()
    tx = encode_control_burst(frame, fast=True)
    tx *= np.exp(2j * np.pi * cfo * np.arange(len(tx)) / BASEBAND_FS_HZ)
    audio = baseband_to_passband(tx, fs_audio=48000, center_hz=1500, tx_gain=0.35)
    # Add noise to all real audio samples, including the quiet guards.
    noise_var = np.mean(audio**2) * (24000 / 2500) / (10 ** (snr / 10))
    audio = np.pad(audio, (8123, 6000))
    audio += np.random.default_rng(30 + snr).normal(0, np.sqrt(noise_var), audio.size)
    ddc = StreamingPassbandDDC(fs_audio=48000, center_hz=1500)
    detector = StreamingPreambleDetector()
    detector.set_expected_data("scfde_2400", 19)
    detector.set_fast_control(True)
    detected = []
    for i in range(0, audio.size, 913):
        detected.extend(detector.feed(ddc.process(audio[i : i + 913])))
    burst, = detected
    assert burst.is_control and burst.profile_name == FAST_CONTROL_PROFILE.name
    assert len(burst.iq) == expected_burst_len(burst.profile_name, FAST_CONTROL_BLOCKS)
    decoded, diag = decode_control_burst(burst.iq, fast=True)
    assert decoded == frame
    assert abs(diag.cfo_est_hz - cfo) < 2
    estimate = estimate_snr_2500_from_diag(diag, burst.profile_name)
    # Four-block effective SNR is noisy near the decode threshold.
    assert np.isfinite(estimate)
    if snr >= 10:
        assert abs(estimate - snr) < 4


@pytest.mark.parametrize("snr,mcs_id", [(15, 7), (20, 9), (21, 10)])
def test_fast_watcher_preserves_data_snr_in_calibrated_audio(snr, mcs_id):
    mcs = MCS_TABLE[mcs_id]
    profile = SCFDE_PROFILES[mcs.bw_profile]
    blocks = profile.blocks_per_subframe
    ldpc = make_ldpc_for_mcs(mcs_id, blocks_per_codeword=blocks, profile=profile)
    bits = np.random.default_rng(189).integers(0, 2, 5 * ldpc.n_tx, dtype=np.uint8)
    tx, _ = sc_fde_tx_burst(bits, mcs.modulation, profile=profile, clip_papr_db=mcs.papr_target_db)
    audio = baseband_to_passband(tx, fs_audio=48000, center_hz=1500, tx_gain=0.35)
    padded = np.pad(audio, (8123, 6000))
    noisy = make_passband_channel_hub(snr, seed=snr).channel_fn(padded)
    noise_var = np.var(noisy - padded)
    measured = 10 * np.log10(np.mean(audio**2) * (24000 / SNR_REF_BW_HZ) / noise_var)
    assert measured == pytest.approx(snr, abs=0.3)

    detector = StreamingPreambleDetector()
    detector.set_fast_control(True)
    detector.set_expected_data(profile.name, 5 * blocks)
    iq = StreamingPassbandDDC(fs_audio=48000, center_hz=1500).process(noisy)
    burst, = detector.feed(iq)
    assert not burst.is_control and burst.profile_name == profile.name
    _, diag = rx_demod_scfde_burst(
        burst.iq, mcs.modulation, n_blocks=5 * blocks, n_coded_bits=len(bits),
        profile=profile, known_noise_var=None,
    )
    assert estimate_snr_2500_from_diag(diag, profile) == pytest.approx(measured, abs=1.5)


@pytest.mark.parametrize("size", [229, 100000])
def test_stream_fast_then_data_then_both_control_formats(size):
    rng = np.random.default_rng(561)
    bits = rng.integers(0, 2, 19 * 84 * 2, dtype=np.uint8)
    data, _ = sc_fde_tx_burst(bits, "pi/4-qpsk", profile="scfde_2400")
    fast = encode_control_burst(_frame(), fast=True)
    robust = encode_control_burst(_frame())
    signal = np.concatenate([np.pad(b, 1500) for b in (fast, data, fast, fast, robust)])
    stream, _ = add_awgn_snr2500(signal, 10, rng=rng)
    detector = StreamingPreambleDetector()
    detector.set_expected_data("scfde_2400", 19)
    detector.set_fast_control(True)
    bursts = []
    for i in range(0, len(stream), size):
        bursts.extend(detector.feed(stream[i : i + size]))
    assert [(b.profile_name, b.is_control) for b in bursts] == [
        (FAST_CONTROL_PROFILE.name, True), ("scfde_2400", False),
        (FAST_CONTROL_PROFILE.name, True), (FAST_CONTROL_PROFILE.name, True),
        (CONTROL_PROFILE.name, True),
    ]
    for b in bursts:
        if b.is_control:
            assert decode_control_burst(b.iq, fast=b.profile_name == FAST_CONTROL_PROFILE.name)[0] == _frame()


def test_fast_control_is_opt_in_and_idempotent():
    detector = StreamingPreambleDetector()
    packet = np.pad(encode_control_burst(_frame(), fast=True), 1500)
    assert detector.feed(packet) == []
    detector.set_fast_control(True)
    assert detector.feed(packet[:2800]) == []
    detector.set_fast_control(True)
    capture, = detector.feed(packet[2800:])
    assert decode_control_burst(capture.iq, fast=True)[0] == _frame()
    detector.reset()
    assert len(detector.feed(packet)) == 1
    detector.set_fast_control(False)
    assert detector.feed(packet) == []
