"""Tests for Fireball ARQ wire framing, control burst codec & streaming preamble detector."""

from __future__ import annotations

import numpy as np
import pytest

from hf_ai_modem.arq import (
    CONTROL_BLOCKS,
    CONTROL_PAYLOAD_BYTES,
    CONTROL_PROFILE,
    DATA_FLAG_EOF,
    DATA_FLAG_L4_COMPRESSED,
    DATA_FLAG_MULTI_SF,
    DATA_FLAG_RESYNC,
    DATA_HDR_SIZE,
    ControlFrame,
    ControlFrameType,
    StreamingPreambleDetector,
    decode_control_burst,
    encode_control_burst,
    estimate_snr_2500_from_diag,
    expected_burst_len,
    pack_callsign,
    pack_data_subframe,
    unpack_callsign,
    unpack_data_subframe,
)
from hf_ai_modem.constants import BASEBAND_FS_HZ, MCS_TABLE, SCFDE_PROFILES, SNR_REF_BW_HZ
from hf_ai_modem.l1_sim import add_awgn_snr2500, apply_hf_channel
from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.harq import CSITelemetry
from hf_ai_modem.l3_link.interleaver import deinterleave_llrs, interleave_bits
from hf_ai_modem.modem import _pack_with_crc32, _unpack_and_check_crc32, make_ldpc_for_mcs


def _embed_burst_with_awgn(
    burst: np.ndarray,
    *,
    total_len: int,
    offset: float,
    snr_2500_db: float,
    rng: np.random.Generator,
    fs_hz: int = BASEBAND_FS_HZ,
) -> tuple[np.ndarray, float]:
    """Embed `burst` at fractional sample offset inside AWGN calibrated to burst active power."""
    if abs(offset - round(offset)) > 1e-6:
        # FFT fractional delay on burst padded to cover the fractional tail
        n_pad = len(burst) + 16
        nfft = 1 << int(np.ceil(np.log2(n_pad)))
        freqs = np.fft.fftfreq(nfft)
        frac = offset - np.floor(offset)
        shifted = np.fft.ifft(
            np.fft.fft(burst.astype(np.complex128), n=nfft)
            * np.exp(-1j * 2.0 * np.pi * freqs * frac)
        )[:n_pad].astype(np.complex64)
        int_off = int(np.floor(offset))
    else:
        shifted = burst.astype(np.complex64, copy=False)
        int_off = int(round(offset))

    sig_power = float(np.mean(np.abs(burst) ** 2))
    noise_var = (sig_power / (10.0 ** (snr_2500_db / 10.0))) * (fs_hz / SNR_REF_BW_HZ)
    std_1d = np.sqrt(noise_var / 2.0)
    stream = (
        rng.normal(0.0, std_1d, size=total_len) + 1j * rng.normal(0.0, std_1d, size=total_len)
    ).astype(np.complex64)
    stream[int_off : int_off + len(shifted)] += shifted
    return stream, float(noise_var)


def _pure_awgn(total_len: int, rng: np.random.Generator, noise_var: float = 1.0) -> np.ndarray:
    std_1d = np.sqrt(noise_var / 2.0)
    return (
        rng.normal(0.0, std_1d, size=total_len) + 1j * rng.normal(0.0, std_1d, size=total_len)
    ).astype(np.complex64)


@pytest.mark.parametrize("call", ["K6PGV", "N6DIV/P", "W1AW-7", "KB3FKJ", "VK2XYZ/P", "A", ""])
def test_callsign_pack_unpack_roundtrip(call: str) -> None:
    raw = pack_callsign(call)
    assert len(raw) == 6
    assert unpack_callsign(raw) == call.upper()


def test_callsign_validation() -> None:
    assert unpack_callsign(pack_callsign("k6pgv")) == "K6PGV"
    with pytest.raises(ValueError):
        pack_callsign("TOOLONG99")
    with pytest.raises(ValueError):
        pack_callsign("K6@PGV")
    with pytest.raises(ValueError):
        unpack_callsign(b"\x00" * 5)


def test_all_control_frame_types_roundtrip() -> None:
    csi = CSITelemetry(snr_2500_db=-8.5, doppler_hz=1.25, recommended_mcs=3)

    addr_types = (
        ControlFrameType.CON_REQ,
        ControlFrameType.DISC_REQ,
        ControlFrameType.DISC_ACK,
        ControlFrameType.PING,
        ControlFrameType.PONG,
    )
    for idx, ft in enumerate(addr_types):
        frame = ControlFrame(
            frame_type=ft,
            session_id=10 + idx,
            src_call="K6PGV",
            dst_call="N6DIV/P",
            cap_mcs=-2 if idx == 0 else 10,
            flags=0xA5 ^ idx,
        )
        raw = frame.pack()
        assert len(raw) == CONTROL_PAYLOAD_BYTES
        dec = ControlFrame.unpack(raw)
        assert dec == frame

    con_ack = ControlFrame(
        frame_type=ControlFrameType.CON_ACK,
        session_id=42,
        src_call="N6DIV/P",
        dst_call="K6PGV",
        csi=csi,
    )
    raw_ca = con_ack.pack()
    assert len(raw_ca) == CONTROL_PAYLOAD_BYTES
    assert ControlFrame.unpack(raw_ca) == con_ack

    for ft in (ControlFrameType.ACK, ControlFrameType.NACK):
        frame = ControlFrame(
            frame_type=ft,
            session_id=200,
            src_call="W1AW-7",
            seq=12345,
            ack_bitmap=0b00011011,
            next_mcs=4 if ft is ControlFrameType.ACK else -1,
            csi=csi,
            rx_window=7,
            flags=0x03,
        )
        raw = frame.pack()
        assert len(raw) == CONTROL_PAYLOAD_BYTES
        dec = ControlFrame.unpack(raw)
        assert dec.frame_type == frame.frame_type
        assert dec.session_id == frame.session_id
        assert dec.src_call == frame.src_call
        assert dec.seq == frame.seq
        assert dec.ack_bitmap == frame.ack_bitmap
        assert dec.next_mcs == frame.next_mcs
        assert dec.csi == frame.csi
        assert dec.rx_window == frame.rx_window
        assert dec.flags == frame.flags


def test_data_subframe_pack_unpack_roundtrip() -> None:
    payload = b"Fireball ARQ payload chunk 0123456789"
    packed = pack_data_subframe(
        session_id=77,
        seq=513,
        chunk=payload,
        eof=True,
        l4_compressed=True,
        multi_sf=True,
        resync=False,
        sf_idx=4,
    )
    assert len(packed) == DATA_HDR_SIZE + len(payload)
    sid, seq, flags, chunk = unpack_data_subframe(packed)
    assert sid == 77
    assert seq == 513
    assert chunk == payload
    assert flags & DATA_FLAG_EOF
    assert flags & DATA_FLAG_L4_COMPRESSED
    assert flags & DATA_FLAG_MULTI_SF
    assert not (flags & DATA_FLAG_RESYNC)
    assert (flags >> 4) & 0x0F == 4


def test_control_burst_blind_decode_awgn_and_watterson() -> None:
    frame = ControlFrame(
        frame_type=ControlFrameType.ACK,
        session_id=19,
        src_call="KB3FKJ",
        seq=1024,
        ack_bitmap=0x1F,
        next_mcs=3,
        csi=CSITelemetry(snr_2500_db=-6.0, doppler_hz=0.5, recommended_mcs=1),
        rx_window=4,
        flags=1,
    )
    tx_iq = encode_control_burst(frame)
    assert tx_iq.dtype == np.complex64

    for snr_db in (-10.0, -6.0, 5.0):
        for trial in range(10):
            noisy, _ = add_awgn_snr2500(
                tx_iq, snr_db, rng=np.random.default_rng(7000 + int(snr_db * 10) + trial)
            )
            dec, diag = decode_control_burst(noisy, known_noise_var=None, osd_order=2)
            assert dec == frame, f"Failed AWGN {snr_db} dB trial {trial}"
            assert diag is not None
            est_snr = estimate_snr_2500_from_diag(diag, CONTROL_PROFILE)
            assert -30.0 <= est_snr <= 31.5
            if snr_db >= -6.0:
                assert abs(est_snr - snr_db) < 3.5

    # Watterson Moderate (+2 dB, +25 Hz CFO)
    for trial in range(6):
        faded = apply_hf_channel(
            tx_iq,
            profile="moderate",
            ssb_filter=True,
            cfo_hz=25.0,
            rng=np.random.default_rng(8100 + trial),
        )
        noisy, _ = add_awgn_snr2500(faded, 2.0, rng=np.random.default_rng(8200 + trial))
        dec, diag = decode_control_burst(noisy, known_noise_var=None, osd_order=2)
        assert dec == frame, f"Failed Watterson Moderate trial {trial}"
        assert diag is not None
        assert abs(diag.cfo_est_hz - 25.0) < 5.0


def test_detector_zero_false_alarms_10s_awgn() -> None:
    rng = np.random.default_rng(12345)
    noise = _pure_awgn(10 * BASEBAND_FS_HZ, rng)
    det = StreamingPreambleDetector()
    det.set_expected_data("scfde_2400", 19)

    detections = []
    chunk_sz = 1920  # 200 ms real-time chunks
    for i in range(0, len(noise), chunk_sz):
        detections.extend(det.feed(noise[i : i + chunk_sz]))

    assert detections == [], f"Unexpected false alarms: {len(detections)}"


@pytest.mark.parametrize("snr_db", [-10.0, -6.0])
def test_detector_control_burst_random_fractional_offset(snr_db: float) -> None:
    rng = np.random.default_rng(9100 + int(abs(snr_db) * 10))
    frame = ControlFrame(
        frame_type=ControlFrameType.CON_REQ,
        session_id=55,
        src_call="K6PGV",
        dst_call="N6DIV/P",
        cap_mcs=10,
        flags=0x01,
    )
    tx_iq = encode_control_burst(frame)
    # Random fractional offset well inside a 4.5 s stream
    offset = float(rng.uniform(4000.0, 14000.0))
    total_len = int(offset) + len(tx_iq) + 12000
    stream, _ = _embed_burst_with_awgn(
        tx_iq, total_len=total_len, offset=offset, snr_2500_db=snr_db, rng=rng
    )

    det = StreamingPreambleDetector()
    bursts = []
    for i in range(0, len(stream), 960):  # 100 ms streaming chunks
        bursts.extend(det.feed(stream[i : i + 960]))

    ctrl_bursts = [b for b in bursts if b.is_control]
    assert len(ctrl_bursts) == 1, f"Expected 1 control burst at {snr_db} dB, got {len(bursts)}"
    b = ctrl_bursts[0]
    assert b.profile_name == CONTROL_PROFILE.name
    assert len(b.iq) == expected_burst_len(CONTROL_PROFILE, CONTROL_BLOCKS)
    assert b.iq.dtype == np.complex64

    dec, diag = decode_control_burst(b.iq, known_noise_var=None, osd_order=2)
    assert dec == frame
    assert diag is not None


@pytest.mark.parametrize("mcs_id,snr_db", [(3, 0.0), (6, 10.0)])
def test_detector_2400_data_burst_random_offset(mcs_id: int, snr_db: float) -> None:
    rng = np.random.default_rng(9500 + mcs_id * 17)
    prof = SCFDE_PROFILES["scfde_2400"]
    n_blocks = prof.blocks_per_subframe  # 19
    ldpc = make_ldpc_for_mcs(mcs_id, blocks_per_codeword=n_blocks, profile=prof)
    payload = rng.bytes((ldpc.k_bits // 8) - 8)
    info_bits = _pack_with_crc32(payload, ldpc.k_bits)
    coded_tx = interleave_bits(ldpc.encode(info_bits, rv=0))
    tx_iq, meta = sc_fde_tx_burst(coded_tx, MCS_TABLE[mcs_id].modulation, profile=prof)

    offset = float(rng.uniform(3500.0, 12000.0))
    total_len = int(offset) + len(tx_iq) + 9600
    stream, _ = _embed_burst_with_awgn(
        tx_iq, total_len=total_len, offset=offset, snr_2500_db=snr_db, rng=rng
    )

    det = StreamingPreambleDetector()
    det.set_expected_data("scfde_2400", n_blocks)
    bursts = []
    for i in range(0, len(stream), 800):
        bursts.extend(det.feed(stream[i : i + 800]))

    data_bursts = [b for b in bursts if not b.is_control]
    assert len(data_bursts) == 1, f"Expected 1 data burst for MCS {mcs_id}, got {len(bursts)}"
    b = data_bursts[0]
    assert b.profile_name == "scfde_2400"
    assert len(b.iq) == expected_burst_len("scfde_2400", n_blocks)

    llrs_tx, diag = rx_demod_scfde_burst(
        b.iq,
        MCS_TABLE[mcs_id].modulation,
        n_blocks=n_blocks,
        n_coded_bits=meta["n_coded_bits"],
        profile=prof,
        known_noise_var=None,
    )
    llrs = deinterleave_llrs(llrs_tx)
    dec_info, ok = ldpc.decode(llrs, rv=0, max_iter=200)
    assert ok
    rec_pay, ok_crc = _unpack_and_check_crc32(dec_info)
    assert ok_crc and rec_pay == payload
    est_snr = estimate_snr_2500_from_diag(diag, prof)
    assert abs(est_snr - snr_db) < 3.0


def test_detector_reset_clears_state() -> None:
    rng = np.random.default_rng(4242)
    frame = ControlFrame(
        frame_type=ControlFrameType.PING,
        session_id=1,
        src_call="K6PGV",
        dst_call="W1AW",
    )
    tx_iq = encode_control_burst(frame)
    det = StreamingPreambleDetector()
    # Feed partial preamble then reset
    det.feed(tx_iq[:2000])
    det.reset()
    # Now feed a full burst in noise and confirm clean detection
    stream, _ = _embed_burst_with_awgn(
        tx_iq, total_len=len(tx_iq) + 12000, offset=3000.35, snr_2500_db=0.0, rng=rng
    )
    bursts = det.feed(stream)
    assert len(bursts) == 1
    dec, _ = decode_control_burst(bursts[0].iq, known_noise_var=None)
    assert dec == frame
