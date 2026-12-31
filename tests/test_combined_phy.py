"""Mixed-constellation Direct packets sharing one preamble and UW sequence."""

from dataclasses import replace

import numpy as np
import pytest

from hf_ai_modem.arq import frames, packet
from hf_ai_modem.arq.detector import StreamingPreambleDetector, expected_burst_len
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.io.audio_dsp import StreamingPassbandDDC, baseband_to_passband
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst


def _message(mcs, blocks):
    slots = (blocks + 18) // 19
    frame = packet.make_request("N6DIV", "K6PGV", 0xCDEF, mcs, slots, blocks=blocks)
    tail = blocks - (slots - 1) * 19
    size = (slots - 1) * packet.packet_capacity(mcs) + packet.packet_capacity(mcs, tail)
    return frame, np.random.default_rng(189).bytes(size)


@pytest.mark.parametrize("blocks", [4, 19, 23, 94, 95])
def test_one_preamble_with_same_payload_capacity_and_receipt(blocks):
    frame, payload = _message(10, blocks)
    tx = packet.encode_combined(frame, payload)
    assert packet.COMBINED_HEADER_BLOCKS == 2
    assert packet.COMBINED_HEADER_SECONDS == pytest.approx(13 / 120)
    assert tx.dtype == np.complex64
    assert len(tx) == 2080 + 480 * blocks
    assert len(packet.encode_packet(frame, payload)) - len(tx) == 2608
    header_samples = expected_burst_len(packet.COMBINED_PROFILE.name, 2)
    assert header_samples == 2120
    assert packet.decode_combined_header(tx[:header_samples]) == frame
    recovered = packet.decode_combined_data(frame, tx)
    assert recovered == payload
    assert packet.make_receipt(frame, recovered) == packet.make_receipt(frame, payload)
    with pytest.raises(ValueError):
        packet.encode_combined(frame, payload + b"x")


@pytest.mark.parametrize("mcs,blocks,snr", [
    (3, 4, 3), (4, 23, 6), (5, 4, 8), (6, 4, 10), (7, 23, 14),
    (8, 4, 18), (9, 4, 20), (10, 4, 20), (10, 19, 20), (10, 94, 20),
])
def test_streaming_early_header_and_blind_full_decode(mcs, blocks, snr):
    frame, payload = _message(mcs, blocks)
    tx = packet.encode_combined(frame, payload)
    audio = baseband_to_passband(tx, fs_audio=48000, center_hz=1500, tx_gain=0.35)
    hub = make_passband_channel_hub(snr, seed=snr, cfo_hz=17, sfo_ppm=25)
    noisy = hub.channel_fn(np.pad(audio, (8123, 6000)))
    ddc = StreamingPassbandDDC(fs_audio=48000, center_hz=1500)
    detector = StreamingPreambleDetector()
    detector.set_fast_control(True)
    detector.set_combined_packets("K6PGV")
    captures = []
    for start in range(0, len(noisy), 1920):
        for burst in detector.feed(ddc.process(noisy[start : start + 1920])):
            captures.append((start, burst))
    (early, header), (end, body) = captures
    assert early < end
    assert header.is_control and not body.is_control
    assert header.profile_name == body.profile_name == packet.COMBINED_PROFILE.name
    assert header.sample_index == body.sample_index
    assert header.packet_header == body.packet_header == frame
    assert len(header.iq) == expected_burst_len(header.profile_name, 2)
    assert len(body.iq) == expected_burst_len(body.profile_name, 2 + blocks)
    np.testing.assert_array_equal(body.iq[:len(header.iq)], header.iq)
    assert packet.decode_combined_data(frame, body.iq) == payload


def test_invalid_header_wrong_token_and_truncated_data_never_deliver(monkeypatch):
    frame, payload = _message(7, 4)
    tx = packet.encode_combined(frame, payload)
    assert packet.decode_combined_header(tx[:30]) is None
    assert packet.decode_combined_data(frame, tx[:2000]) is None
    assert packet.decode_combined_data(replace(frame, flags=0), tx) is None
    # Isolate the CRC check by transmitting an otherwise valid control codeword.
    crc = frames.crc16_ccitt
    with monkeypatch.context() as patch:
        # Invert all CRC bits so order-2 OSD cannot fix a one-bit error.
        patch.setattr(frames, "crc16_ccitt", lambda raw: crc(raw) ^ 0xFFFF)
        invalid = packet.encode_combined(frame, payload)
    assert packet.decode_combined_header(invalid[:2120]) is None
    assert packet.decode_combined_data(frame, invalid) is None
    # A valid receipt is still not a valid request.
    ack = packet.make_receipt(frame, payload)
    iq, _ = sc_fde_tx_burst(
        np.zeros(4 * 84 * 2, dtype=np.uint8), "pi/4-QPSK",
        profile=packet.COMBINED_PROFILE,
        prefix=(frames._encode_control_bits(ack, fast=True), "pi/4-QPSK"),
    )
    assert packet.decode_combined_header(iq[:2120]) is None
