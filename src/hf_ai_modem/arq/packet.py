"""Single-PTT addressed packets with a fast control header and one SC-FDE data burst."""

from __future__ import annotations

from functools import lru_cache
import struct

import numpy as np

from hf_ai_modem.arq.frames import ControlFrame, ControlFrameType, encode_control_burst, pack_callsign
from hf_ai_modem.constants import BASEBAND_FS_HZ, MCS_TABLE, SCFDE_PROFILES
from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.interleaver import deinterleave_llrs, interleave_bits
from hf_ai_modem.l3_link.ldpc import NRBG2LDPC, crc32_ieee
from hf_ai_modem.modem import (
    SCFDE_BP_MAX_ITER,
    _pack_with_crc32,
    _unpack_and_check_crc32,
    make_ldpc_for_mcs,
)

_PROFILE = SCFDE_PROFILES["scfde_2400"]
_BLOCKS = _PROFILE.blocks_per_subframe
_SLOT = struct.Struct("!HBB")  # token, zero-based slot index, total slots
_GAP_SAMPLES = round(0.080 * BASEBAND_FS_HZ)
HEADER_SECONDS = 0.300 + _GAP_SAMPLES / BASEBAND_FS_HZ


def _validate_mode(mcs: int, slots: int) -> None:
    if mcs not in range(3, 11) or slots not in range(1, 6):
        raise ValueError("Packets require MCS 3..10 and 1..5 slots")


@lru_cache(maxsize=8)
def _codec(mcs: int) -> NRBG2LDPC:
    _validate_mode(mcs, 1)
    return make_ldpc_for_mcs(mcs, profile=_PROFILE)


def packet_capacity(mcs: int) -> int:
    """Maximum payload bytes per slot after length, CRC32 and packet metadata."""
    return _codec(mcs).k_bits // 8 - 6 - _SLOT.size


def make_request(src: str, dst: str, token: int, mcs: int, slots: int) -> ControlFrame:
    """Encode a caller-supplied 16-bit nonce and burst geometry in an addressed request."""
    _validate_mode(mcs, slots)
    if not 0 <= token <= 0xFFFF:
        raise ValueError("Packet token must fit in 16 bits")
    frame = ControlFrame(
        frame_type=ControlFrameType.PACKET_REQ,
        session_id=token >> 8,
        flags=token & 0xFF,
        src_call=src.strip().upper(),
        dst_call=dst.strip().upper(),
        cap_mcs=((slots - 1) << 4) | mcs,
    )
    parse_request(frame)
    return frame


def parse_request(frame: ControlFrame) -> tuple[int, int, int]:
    """Return (token, MCS, slots), rejecting invalid geometry before arming a capture."""
    if frame.frame_type != ControlFrameType.PACKET_REQ:
        raise ValueError("Expected PACKET_REQ")
    if not 0 <= frame.session_id <= 255 or not 0 <= frame.flags <= 255:
        raise ValueError("Invalid packet token bytes")
    for call in (frame.src_call, frame.dst_call):
        if not call.strip():
            raise ValueError("Packet source and destination are required")
        pack_callsign(call)
    mcs, slots = frame.cap_mcs & 15, (frame.cap_mcs >> 4) + 1
    _validate_mode(mcs, slots)
    return (frame.session_id << 8) | frame.flags, mcs, slots


def make_receipt(frame: ControlFrame, payload: bytes) -> ControlFrame:
    """Acknowledge the exact request and reassembled payload with a CRC32."""
    token, _, _ = parse_request(frame)
    return ControlFrame(
        frame_type=ControlFrameType.PACKET_ACK,
        session_id=frame.session_id,
        src_call=frame.dst_call,
        seq=token,
        receipt_crc=crc32_ieee(frame.pack() + payload),
    )


def _whitening(frame: ControlFrame, slots: int, n_tx: int) -> np.ndarray:
    # Bind every slot to the full request, including both callsigns. A packet
    # with a coincident token for another station fails the slot CRC checks.
    # Pin the generator because the mask is part of the wire format.
    rng = np.random.Generator(np.random.PCG64(crc32_ieee(frame.pack())))
    return rng.integers(0, 2, size=(slots, n_tx), dtype=np.uint8)


def encode_packet(frame: ControlFrame, payload: bytes) -> np.ndarray:
    """Build a continuous 9.6 kHz IQ transmission with one header and one data preamble."""
    token, mcs, slots = parse_request(frame)
    cap = packet_capacity(mcs)
    if len(payload) > cap * slots:
        raise ValueError(f"Packet exceeds {cap * slots} byte capacity")
    ldpc = _codec(mcs)
    coded = _whitening(frame, slots, ldpc.n_tx)
    for i in range(slots):
        chunk = _SLOT.pack(token, i, slots) + payload[i * cap : (i + 1) * cap]
        info = _pack_with_crc32(chunk, ldpc.k_bits)
        coded[i] ^= interleave_bits(ldpc.encode(info, rv=0))
    # Stripe adjacent blocks across codewords, as in a connected ARQ window.
    bits = coded.reshape(slots, _BLOCKS, -1).transpose(1, 0, 2).reshape(-1)
    mode = MCS_TABLE[mcs]
    data, _ = sc_fde_tx_burst(
        bits, mode.modulation, profile=_PROFILE,
        clip_papr_db=mode.papr_target_db if mcs >= 6 else None,
    )
    header = encode_control_burst(frame, fast=True)
    return np.concatenate((header, np.zeros(_GAP_SAMPLES, dtype=np.complex64), data))


def decode_packet_data(frame: ControlFrame, iq: np.ndarray) -> bytes | None:
    """Blindly decode the detected data burst. Deliver only complete, CRC-valid packets."""
    token, mcs, slots = parse_request(frame)
    ldpc = _codec(mcs)
    if len(iq) < slots * _BLOCKS * _PROFILE.block_syms * _PROFILE.sps:
        return None
    try:
        llrs, _ = rx_demod_scfde_burst(
            iq, MCS_TABLE[mcs].modulation, profile=_PROFILE,
            n_blocks=slots * _BLOCKS, n_coded_bits=slots * ldpc.n_tx, known_noise_var=None,
        )
    except ValueError:
        return None
    grid = llrs.reshape(_BLOCKS, slots, -1).transpose(1, 0, 2).reshape(slots, ldpc.n_tx)
    mask = _whitening(frame, slots, ldpc.n_tx)
    payload = bytearray()
    for i, row in enumerate(grid):
        slot_llrs = deinterleave_llrs(np.where(mask[i], -row, row))
        info, _ = ldpc.decode(slot_llrs, rv=0, max_iter=SCFDE_BP_MAX_ITER)
        raw, ok = _unpack_and_check_crc32(info)
        if not ok or raw[:_SLOT.size] != _SLOT.pack(token, i, slots):
            return None
        payload.extend(raw[_SLOT.size:])
    return bytes(payload)
