"""Shortened final slots, including legacy compatibility and blind passband reception."""

from dataclasses import replace
import zlib

import numpy as np
import pytest

from hf_ai_modem.arq import packet
from hf_ai_modem.arq.detector import StreamingPreambleDetector
from hf_ai_modem.arq.frames import ControlFrame, ControlFrameType, decode_control_burst
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.constants import BASEBAND_FS_HZ
from hf_ai_modem.io.audio_dsp import StreamingPassbandDDC, baseband_to_passband
from hf_ai_modem.modem import make_ldpc_for_mcs


@pytest.mark.parametrize("mcs", range(3, 11))
def test_planner_at_every_capacity_boundary(mcs):
    cap = packet.packet_capacity(mcs)
    for tail in range(4, 20):
        capacity = packet.packet_capacity(mcs, tail)
        if tail in (4, 11, 18, 19):
            ldpc = make_ldpc_for_mcs(mcs, blocks_per_codeword=tail)
            assert capacity == ldpc.k_bits // 8 - 10
        for full in range(5):
            size = full * cap + capacity
            total = full * 19 + tail
            assert packet.plan_blocks(mcs, size) == total
            if total < 95:
                assert packet.plan_blocks(mcs, size + 1) == total + (4 if tail == 19 else 1)
            frame = packet.make_request("N6DIV", "K6PGV", 0xFFFF, mcs, full + 1, blocks=total)
            assert packet.is_packet_request(frame)
            assert packet.request_blocks(frame) == total
            assert packet.parse_request(frame) == (65535, mcs, full + 1)
            assert ControlFrame.unpack(frame.pack()) == frame
            if tail == 19:
                assert frame == packet.make_request("N6DIV", "K6PGV", 65535, mcs, full + 1)
                assert frame.frame_type == ControlFrameType.PACKET_REQ
            else:
                assert frame.frame_type.value == mcs + 9
                assert frame.cap_mcs == total
    for size in (0, -1, 5 * cap + 1):
        with pytest.raises(ValueError):
            packet.plan_blocks(mcs, size)


def test_fixed_packet_matches_original_direct_wire_vector(monkeypatch):
    # Header, receipt and coded bits from Direct before shortened slots.
    frame = packet.make_request("N6DIV", "K6PGV", 0xCDEF, 10, 3, blocks=57)
    payload = bytes(range(256)) * 11
    assert frame.pack().hex() == "0acd3a11095800002e14075800002aef"
    assert packet.make_receipt(frame, payload).pack().hex() == "0bcdcdeff61f144f00002e1407580000"
    tx = packet.sc_fde_tx_burst
    captured = []

    def record(bits, *args, **kwargs):
        captured.append((len(bits), zlib.crc32(np.packbits(bits).tobytes())))
        return tx(bits, *args, **kwargs)

    monkeypatch.setattr(packet, "sc_fde_tx_burst", record)
    packet.encode_packet(frame, payload)
    assert captured == [(28728, 0xFCFED5B2)]


def test_invalid_short_requests_and_oversized_payloads():
    frame = packet.make_request("N6DIV", "K6PGV", 0, 10, 1, blocks=4)
    assert packet.packet_capacity(10, 4) == 200
    assert not packet.is_packet_request(packet.make_receipt(frame, b"x"))
    for total in (-1, 0, 1, 2, 3, 19, 20, 21, 22, 38, 57, 76, 79, 95, 96, 127):
        invalid = ControlFrame.unpack(replace(frame, cap_mcs=total).pack())
        with pytest.raises(ValueError):
            packet.parse_request(invalid)
        with pytest.raises(ValueError):
            packet.request_blocks(invalid)
    for slots, total in ((1, 23), (2, 19), (2, 22), (5, 96)):
        with pytest.raises(ValueError):
            packet.make_request("N6DIV", "K6PGV", 0, 10, slots, blocks=total)
    for count in (3, 20):
        with pytest.raises(ValueError):
            packet.packet_capacity(10, count)
    with pytest.raises(ValueError):
        packet.encode_packet(frame, bytes(201))
    with pytest.raises(ValueError):
        packet.encode_packet(replace(frame, cap_mcs=23), bytes(987 + 201))


@pytest.mark.parametrize("mcs", range(3, 11))
@pytest.mark.parametrize("blocks", [4, 23])
def test_variable_packet_in_continuous_48k_audio(mcs, blocks):
    slots = 1 if blocks == 4 else 2
    size = (slots - 1) * packet.packet_capacity(mcs) + packet.packet_capacity(mcs, 4)
    if mcs == 10 and blocks == 4:
        size = 190
    assert packet.plan_blocks(mcs, size) == blocks
    frame = packet.make_request("N6DIV", "K6PGV", 0xCDEF, mcs, slots, blocks=blocks)
    payload = np.random.default_rng(189).bytes(size)
    tx = packet.encode_packet(frame, payload)
    expected_s = packet.HEADER_SECONDS + 13 / 120 + blocks * 0.05
    assert len(tx) == round(BASEBAND_FS_HZ * expected_s)
    audio = baseband_to_passband(tx, fs_audio=48000, center_hz=1500, tx_gain=0.35)
    noisy = make_passband_channel_hub(20, seed=20).channel_fn(np.pad(audio, (8123, 6000)))
    ddc = StreamingPassbandDDC(fs_audio=48000, center_hz=1500)
    detector = StreamingPreambleDetector()
    detector.set_fast_control(True)
    request = None
    deliveries = []
    for start in range(0, len(noisy), 1920):
        for burst in detector.feed(ddc.process(noisy[start : start + 1920])):
            if burst.is_control:
                assert request is None
                request, _ = decode_control_burst(burst.iq, fast=True)
                assert request == frame
                detector.set_expected_data("scfde_2400", packet.request_blocks(request))
            else:
                assert request is not None
                deliveries.append(packet.decode_packet_data(request, burst.iq))
    assert deliveries == [payload]


@pytest.mark.parametrize("blocks", [80, 94])
def test_five_slots_validate_tail_and_header(blocks):
    frame = packet.make_request("N6DIV", "K6PGV", 65535, 10, 5, blocks=blocks)
    payload = np.random.default_rng(456).bytes(4 * 987 + packet.packet_capacity(10, blocks - 76))
    iq = packet.encode_packet(frame, payload)[round(BASEBAND_FS_HZ * packet.HEADER_SECONDS) :]
    assert packet.decode_packet_data(frame, iq) == payload
    assert packet.decode_packet_data(frame, iq[: len(iq) // 2]) is None
    assert packet.decode_packet_data(replace(frame, flags=0), iq) is None
