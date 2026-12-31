"""One-block Direct receipts on the same blind audio path as ordinary packets."""

from dataclasses import replace

import numpy as np
import pytest

from hf_ai_modem.arq import frames, packet
from hf_ai_modem.arq.detector import StreamingPreambleDetector, expected_burst_len
from hf_ai_modem.arq.frames import (
    COMPACT_RECEIPT_PROFILE,
    COMPACT_RECEIPT_SECONDS,
    FAST_CONTROL_PROFILE,
    ControlFrame,
    ControlFrameType,
    decode_compact_receipt,
    encode_compact_receipt,
    encode_control_burst,
)
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.constants import BASEBAND_FS_HZ
from hf_ai_modem.io.audio_dsp import StreamingPassbandDDC, baseband_to_passband


def _ack(token=0xFF80, crc=0xFCDEAB10):
    return ControlFrame(
        ControlFrameType.PACKET_ACK, token >> 8, src_call="K6PGV", seq=token, receipt_crc=crc
    )


@pytest.mark.parametrize("token,crc", [(0, 0), (0xFFFF, 0xFFFFFFFF), (0x12AB, 0x83FEDCBA)])
def test_compact_receipt_retains_every_bit(token, crc):
    ack = _ack(token, crc)
    tx = encode_compact_receipt(ack)
    assert tx.dtype == np.complex64
    assert len(tx) / BASEBAND_FS_HZ == COMPACT_RECEIPT_SECONDS == 0.15
    assert len(tx) * 2 == len(encode_control_burst(ack, fast=True))
    assert decode_compact_receipt(tx) == (token, crc)


def test_disabled_by_default_and_does_not_alias_other_waveforms():
    request = packet.make_request("N6DIV", "K6PGV", 0xFF00, 10, 1, blocks=4)
    body = bytes(range(190))
    ack = packet.make_receipt(request, body)
    compact = np.pad(encode_compact_receipt(ack), 1500)
    fast = np.pad(encode_control_burst(ack, fast=True), 1500)
    combined = np.pad(packet.encode_combined(request, body), 1500)
    detector = StreamingPreambleDetector()
    detector.set_fast_control(True)
    detector.set_combined_packets(request.dst_call)
    assert detector.feed(compact) == []
    detector.set_compact_receipts(True)
    assert detector.feed(compact[:2500]) == []
    detector.set_compact_receipts(True)  # In-flight capture must survive rearming.
    bursts = detector.feed(np.concatenate((compact[2500:], fast, combined, compact)))
    assert [(b.profile_name, b.is_control) for b in bursts] == [
        (COMPACT_RECEIPT_PROFILE.name, True),
        (FAST_CONTROL_PROFILE.name, True),
        (packet.COMBINED_PROFILE.name, True),
        (packet.COMBINED_PROFILE.name, False),
        (COMPACT_RECEIPT_PROFILE.name, True),
    ]
    assert decode_compact_receipt(bursts[-1].iq) == (ack.seq, ack.receipt_crc)
    detector.reset()
    assert len(detector.feed(compact)) == 1
    detector.set_compact_receipts(False)
    assert detector.feed(compact) == []


@pytest.mark.parametrize("snr,cfo,seed", [(3, 20, 5), (5, -35, 18), (10, 20, 8), (20, 75, 7)])
def test_blind_receipt_over_48k_audio(snr, cfo, seed):
    # Two seeds trigger a premature single-half lock without PN balance checks.
    ack = _ack(seed * 3001, 0xFDDE10AA + seed * 3001)
    tx = encode_compact_receipt(ack)
    audio = baseband_to_passband(tx, fs_audio=48000, center_hz=1500, tx_gain=0.35)
    hub = make_passband_channel_hub(snr, seed=seed, cfo_hz=cfo, sfo_ppm=40)
    noisy = hub.channel_fn(np.pad(audio, (8123, 6000)))
    ddc = StreamingPassbandDDC(fs_audio=48000, center_hz=1500)
    detector = StreamingPreambleDetector()
    detector.set_fast_control(True)
    detector.set_combined_packets("K6PGV")
    detector.set_compact_receipts(True)
    hits = []
    for start in range(0, len(noisy), 1920):
        hits.extend(detector.feed(ddc.process(noisy[start : start + 1920])))
    burst, = hits
    assert burst.is_control and burst.profile_name == COMPACT_RECEIPT_PROFILE.name
    assert len(burst.iq) == expected_burst_len(burst.profile_name, 1)
    assert abs(burst.est_cfo_hz - cfo) < 3
    assert decode_compact_receipt(burst.iq) == (ack.seq, ack.receipt_crc)


def test_bad_crc_invalid_fields_and_noise_are_rejected(monkeypatch):
    ack = _ack()
    for invalid in (replace(ack, frame_type=ControlFrameType.ACK), replace(ack, seq=-1),
                    replace(ack, receipt_crc=2**32), replace(ack, seq=65536)):
        with pytest.raises(ValueError):
            encode_compact_receipt(invalid)
    crc = frames.crc16_ccitt
    with monkeypatch.context() as patch:
        patch.setattr(frames, "crc16_ccitt", lambda raw: crc(raw) ^ 0xFFFF)
        bad = encode_compact_receipt(ack)
    assert decode_compact_receipt(bad) is None
    assert decode_compact_receipt(bad[:500]) is None
    assert decode_compact_receipt(np.zeros_like(bad)) is None
    assert decode_compact_receipt(np.full_like(bad, np.nan)) is None
    rng = np.random.default_rng(129)
    noise = rng.normal(size=48000) + 1j * rng.normal(size=48000)
    detector = StreamingPreambleDetector()
    detector.set_compact_receipts(True)
    assert detector.feed(noise) == []
