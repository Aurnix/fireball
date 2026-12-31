"""Direct packet framing and blind audio reception without a connected ARQ session."""

from dataclasses import replace
import zlib

import numpy as np
import pytest

from hf_ai_modem.arq.detector import StreamingPreambleDetector
from hf_ai_modem.arq.frames import (
    FAST_CONTROL_PROFILE,
    ControlFrame,
    ControlFrameType,
    decode_control_burst,
    encode_control_burst,
)
from hf_ai_modem.arq.packet import (
    HEADER_SECONDS,
    decode_packet_data,
    encode_packet,
    make_receipt,
    make_request,
    packet_capacity,
    parse_request,
)
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.constants import BASEBAND_FS_HZ, SCFDE_PROFILES
from hf_ai_modem.io.audio_dsp import StreamingPassbandDDC, baseband_to_passband


def test_addressed_packet_wire_format_and_receipt():
    request = make_request("n6div", "k6pgv", 0xFF80, 10, 5)
    assert request.pack()[:2] == bytes((10, 255))
    assert request.pack()[-2:] == bytes((0x4A, 128))
    assert ControlFrame.unpack(request.pack()) == request
    assert parse_request(request) == (0xFF80, 10, 5)
    payload = bytes(range(256)) + b"\x00"
    receipt = make_receipt(request, payload)
    assert len(receipt.pack()) == 16
    assert receipt.frame_type == ControlFrameType.PACKET_ACK
    assert receipt.seq == 0xFF80 and receipt.src_call == "K6PGV"
    assert receipt.receipt_crc == zlib.crc32(request.pack() + payload)
    assert make_receipt(request, payload[:-1]) != receipt
    assert make_receipt(replace(request, src_call="W1AW"), payload) != receipt
    assert decode_control_burst(encode_control_burst(receipt, fast=True), fast=True)[0] == receipt
    with pytest.raises(ValueError):
        parse_request(receipt)


def test_request_validation_and_capacity():
    assert packet_capacity(10) == 987
    request = make_request("N6DIV", "K6PGV", 0, 3, 1)
    assert parse_request(request) == (0, 3, 1)
    for token, mcs, slots in ((-1, 3, 1), (65536, 3, 1), (0, 2, 1), (0, 11, 1), (0, 3, 0), (0, 3, 6)):
        with pytest.raises(ValueError):
            make_request("N6DIV", "K6PGV", token, mcs, slots)
    for mode in (-1, 2, 11, 0x53):
        with pytest.raises(ValueError):
            parse_request(replace(request, cap_mcs=mode))
    with pytest.raises(ValueError):
        make_request("N6DIV", "", 0, 10, 1)
    with pytest.raises(ValueError):
        encode_packet(request, bytes(packet_capacity(3) + 1))


@pytest.mark.parametrize("mcs,slots,snr", [(3, 1, 5), (5, 3, 10), (9, 2, 20), (10, 5, 20)])
def test_packet_switches_from_header_to_data_in_48k_stream(mcs, slots, snr):
    frame = make_request("N6DIV", "K6PGV", 0xCDEF, mcs, slots)
    payload = np.random.default_rng(189).bytes(packet_capacity(mcs) * slots)
    tx = encode_packet(frame, payload)
    assert HEADER_SECONDS == 0.38
    assert tx.dtype == np.complex64
    assert not tx[round(0.300 * BASEBAND_FS_HZ) : round(HEADER_SECONDS * BASEBAND_FS_HZ)].any()
    audio = baseband_to_passband(tx, fs_audio=48000, center_hz=1500, tx_gain=0.35)
    noisy = make_passband_channel_hub(snr, seed=snr).channel_fn(np.pad(audio, (8123, 6000)))
    ddc = StreamingPassbandDDC(fs_audio=48000, center_hz=1500)
    detector = StreamingPreambleDetector()
    detector.set_fast_control(True)
    request = None
    deliveries = []
    profile = SCFDE_PROFILES["scfde_2400"]
    # 40 ms = 384 IQ samples. The data watcher is armed only after header decode.
    for i in range(0, len(noisy), 1920):
        for burst in detector.feed(ddc.process(noisy[i : i + 1920])):
            if burst.is_control:
                assert request is None and burst.profile_name == FAST_CONTROL_PROFILE.name
                request, _ = decode_control_burst(burst.iq, fast=True)
                assert request == frame
                _, _, count = parse_request(request)
                detector.set_expected_data(profile.name, count * profile.blocks_per_subframe)
            else:
                assert request is not None
                deliveries.append(decode_packet_data(request, burst.iq))
    assert deliveries == [payload]


def test_packet_is_bound_to_address_and_all_slots_must_decode():
    frame = make_request("N6DIV", "K6PGV", 65535, 7, 2)
    payload = b"\x00" * packet_capacity(7) + b"\xff\x00\xff"
    data = encode_packet(frame, payload)[round(HEADER_SECONDS * BASEBAND_FS_HZ) :]
    assert decode_packet_data(frame, data) == payload
    for other in (replace(frame, dst_call="W1AW"), replace(frame, src_call="W1AW")):
        assert decode_packet_data(other, data) is None
    assert decode_packet_data(frame, data[: len(data) // 2]) is None
    corrupted = data.copy()
    corrupted[len(data) // 3 :] = 0
    assert decode_packet_data(frame, corrupted) is None
