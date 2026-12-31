"""Single-PTT addressed packets with a fast control header and one SC-FDE data burst."""

from __future__ import annotations

from functools import lru_cache
import struct

import numpy as np

from hf_ai_modem.arq.frames import (
    COMBINED_PROFILE,
    FAST_CONTROL_N_TX_BITS,
    ControlFrame,
    ControlFrameType,
    _decode_control_llrs,
    _encode_control_bits,
    encode_control_burst,
    pack_callsign,
)
from hf_ai_modem.constants import BASEBAND_FS_HZ, MCS_TABLE, SCFDE_PROFILES
from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
from hf_ai_modem.l2_phy.sc_fde_tx import (
    bits_per_constellation_symbol,
    demap_symbols_to_llrs,
    sc_fde_tx_burst,
)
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
_MIN_BLOCKS = 4
_MAX_SLOTS = 5
# Both geometry encodings fit in seven bits (max 0x4a or 95). The wire
# uses a signed byte, so setting its high bit subtracts 128.
# Older receivers reject the flagged geometry and can hear the final retry.
_COMPACT_RECEIPT = 0x80
_SLOT = struct.Struct("!HBB")  # token, zero-based slot index, total slots
_GAP_SAMPLES = round(0.080 * BASEBAND_FS_HZ)
HEADER_SECONDS = 0.300 + _GAP_SAMPLES / BASEBAND_FS_HZ

COMBINED_HEADER_BLOCKS = 2
COMBINED_HEADER_SECONDS = (
    2 * (COMBINED_PROFILE.preamble_half_len - _PROFILE.preamble_half_len)
    + COMBINED_HEADER_BLOCKS * _PROFILE.block_syms
) / _PROFILE.fs_sym
_HEADER_MODULATION = "pi/4-QPSK"


def _validate_mode(mcs: int, slots: int) -> None:
    if (type(mcs) is not int or not 3 <= mcs <= 10
            or type(slots) is not int or not 1 <= slots <= _MAX_SLOTS):
        raise ValueError("Packets require MCS 3..10 and 1..5 slots")


def _slot_blocks(total: int) -> tuple[int, ...]:
    """All but the final codeword must occupy a full slot."""
    if type(total) is not int or not _MIN_BLOCKS <= total <= _MAX_SLOTS * _BLOCKS:
        raise ValueError("Expected 4..95 total packet blocks")
    full, tail = divmod(total, _BLOCKS)
    if 0 < tail < _MIN_BLOCKS:
        raise ValueError("A shortened final slot requires at least four blocks")
    return (_BLOCKS,) * full + ((tail,) if tail else ())


@lru_cache(maxsize=16)
def _codec(mcs: int, blocks: int) -> NRBG2LDPC:
    return make_ldpc_for_mcs(mcs, profile=_PROFILE, blocks_per_codeword=blocks)


def packet_capacity(mcs: int, blocks: int = _BLOCKS) -> int:
    """Payload bytes in one slot after length, CRC32 and packet metadata."""
    _validate_mode(mcs, 1)
    if type(blocks) is not int or not _MIN_BLOCKS <= blocks <= _BLOCKS:
        raise ValueError("A packet slot requires 4..19 blocks")
    # Mirror make_ldpc_for_mcs byte alignment without constructing every
    # candidate LDPC graph while planning a single transmission.
    mode = MCS_TABLE[mcs]
    n_tx = blocks * _PROFILE.data_syms * bits_per_constellation_symbol(mode.modulation)
    return round(n_tx * mode.code_rate) // 8 - 6 - _SLOT.size


def plan_blocks(mcs: int, size: int) -> int:
    """Smallest legal total block count for a nonempty payload, up to five slots."""
    cap = packet_capacity(mcs)
    if type(size) is not int or not 1 <= size <= _MAX_SLOTS * cap:
        raise ValueError(f"Packet size must be 1..{_MAX_SLOTS * cap} bytes at MCS {mcs}")
    full = (size - 1) // cap
    remaining = size - full * cap
    tail = next(n for n in range(_MIN_BLOCKS, _BLOCKS + 1) if packet_capacity(mcs, n) >= remaining)
    return full * _BLOCKS + tail


def is_packet_request(frame: ControlFrame) -> bool:
    """Recognize fixed and shortened packet request types before parsing geometry."""
    return (frame.frame_type == ControlFrameType.PACKET_REQ or
            ControlFrameType.PACKET_MCS3 <= frame.frame_type <= ControlFrameType.PACKET_MCS10)


def wants_compact_receipt(frame: ControlFrame) -> bool:
    return is_packet_request(frame) and frame.cap_mcs < 0


def make_request(
    src: str, dst: str, token: int, mcs: int, slots: int, *, blocks: int | None = None,
    compact_receipt: bool = False,
) -> ControlFrame:
    """Encode a caller-supplied 16-bit nonce and burst geometry in an addressed request."""
    _validate_mode(mcs, slots)
    if type(token) is not int or not 0 <= token <= 0xFFFF:
        raise ValueError("Packet token must fit in 16 bits")
    if blocks is None:
        blocks = slots * _BLOCKS
    if len(_slot_blocks(blocks)) != slots:
        raise ValueError("Total packet blocks do not match slot count")
    # Never emit an alternate header for a full-size packet.
    if blocks == slots * _BLOCKS:
        kind = ControlFrameType.PACKET_REQ
        geometry = ((slots - 1) << 4) | mcs
    else:
        kind = ControlFrameType(ControlFrameType.PACKET_MCS3 + mcs - 3)
        geometry = blocks
    frame = ControlFrame(
        frame_type=kind,
        session_id=token >> 8,
        flags=token & 0xFF,
        src_call=src.strip().upper(),
        dst_call=dst.strip().upper(),
        cap_mcs=geometry - (_COMPACT_RECEIPT if compact_receipt else 0),
    )
    parse_request(frame)
    return frame


def _parse(frame: ControlFrame) -> tuple[int, int, tuple[int, ...]]:
    if not is_packet_request(frame):
        raise ValueError("Expected a packet request")
    if not 0 <= frame.session_id <= 255 or not 0 <= frame.flags <= 255:
        raise ValueError("Invalid packet token bytes")
    for call in (frame.src_call, frame.dst_call):
        if not call.strip():
            raise ValueError("Packet source and destination are required")
        pack_callsign(call)
    if type(frame.cap_mcs) is not int or not -128 <= frame.cap_mcs <= 127:
        raise ValueError("Invalid packet geometry byte")
    geometry = frame.cap_mcs & 0x7f
    if frame.frame_type == ControlFrameType.PACKET_REQ:
        mcs, slots = geometry & 15, (geometry >> 4) + 1
        _validate_mode(mcs, slots)
        lengths = (_BLOCKS,) * slots
    else:
        mcs = 3 + frame.frame_type - ControlFrameType.PACKET_MCS3
        lengths = _slot_blocks(geometry)
        if lengths[-1] == _BLOCKS:
            raise ValueError("Full slots must use PACKET_REQ")
    return (frame.session_id << 8) | frame.flags, mcs, lengths


def parse_request(frame: ControlFrame) -> tuple[int, int, int]:
    """Return (token, MCS, slots), rejecting invalid geometry before arming a capture."""
    token, mcs, lengths = _parse(frame)
    return token, mcs, len(lengths)


def request_blocks(frame: ControlFrame) -> int:
    """Number of data blocks the receiver must capture for this packet."""
    return sum(_parse(frame)[2])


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


def _whitening(frame: ControlFrame, n_tx: int) -> np.ndarray:
    # Bind every slot to the full request, including both callsigns. A packet
    # with a coincident token for another station fails the slot CRC checks.
    # Pin the generator because the mask is part of the wire format.
    rng = np.random.Generator(np.random.PCG64(crc32_ieee(frame.pack())))
    return rng.integers(0, 2, size=n_tx, dtype=np.uint8)


def _stripe_order(total: int) -> np.ndarray:
    """Transmit one block per slot each round, skipping the final slot once exhausted."""
    slots = (total + _BLOCKS - 1) // _BLOCKS
    order = np.arange(slots * _BLOCKS).reshape(slots, _BLOCKS).T.ravel()
    return order[order < total]


def _encode_data_bits(frame: ControlFrame, payload: bytes) -> tuple[int, np.ndarray]:
    """Build the identical striped data field for either packet waveform."""
    token, mcs, lengths = _parse(frame)
    capacity = sum(packet_capacity(mcs, n) for n in lengths)
    if len(payload) > capacity:
        raise ValueError(f"Packet exceeds {capacity} byte capacity")
    codecs = [_codec(mcs, n) for n in lengths]
    coded = _whitening(frame, sum(c.n_tx for c in codecs))
    byte_pos = bit_pos = 0
    for i, ldpc in enumerate(codecs):
        cap = packet_capacity(mcs, lengths[i])
        chunk = _SLOT.pack(token, i, len(lengths)) + payload[byte_pos : byte_pos + cap]
        info = _pack_with_crc32(chunk, ldpc.k_bits)
        coded[bit_pos : bit_pos + ldpc.n_tx] ^= interleave_bits(ldpc.encode(info, rv=0))
        byte_pos += cap
        bit_pos += ldpc.n_tx
    blocks = sum(lengths)
    bits = coded.reshape(blocks, -1)[_stripe_order(blocks)].ravel()
    return mcs, bits


def encode_packet(frame: ControlFrame, payload: bytes) -> np.ndarray:
    """Build a continuous 9.6 kHz IQ transmission with one header and one data preamble."""
    if wants_compact_receipt(frame):
        raise ValueError("Compact receipts require a combined burst")
    mcs, bits = _encode_data_bits(frame, payload)
    mode = MCS_TABLE[mcs]
    data, _ = sc_fde_tx_burst(
        bits, mode.modulation, profile=_PROFILE,
        clip_papr_db=mode.papr_target_db if mcs >= 6 else None,
    )
    header = encode_control_burst(frame, fast=True)
    return np.concatenate((header, np.zeros(_GAP_SAMPLES, dtype=np.complex64), data))


def encode_combined(frame: ControlFrame, payload: bytes) -> np.ndarray:
    """Share one preamble, UW sequence and pulse-shaping filter across header and data."""
    mcs, bits = _encode_data_bits(frame, payload)
    mode = MCS_TABLE[mcs]
    iq, _ = sc_fde_tx_burst(
        bits, mode.modulation, profile=COMBINED_PROFILE,
        prefix=(_encode_control_bits(frame, fast=True), _HEADER_MODULATION),
        clip_papr_db=mode.papr_target_db if mcs >= 6 else None,
    )
    return iq


def decode_combined_header(iq: np.ndarray) -> ControlFrame | None:
    """Read the first two blocks using the first data UW as the closing pilot."""
    if len(iq) < COMBINED_HEADER_BLOCKS * _PROFILE.block_syms * _PROFILE.sps:
        return None
    try:
        llrs, _ = rx_demod_scfde_burst(
            iq, _HEADER_MODULATION, profile=COMBINED_PROFILE,
            n_blocks=COMBINED_HEADER_BLOCKS, n_coded_bits=FAST_CONTROL_N_TX_BITS,
            coherent_uw=True,
        )
        frame = _decode_control_llrs(llrs, fast=True)
        if frame is not None:
            parse_request(frame)
        return frame
    except ValueError:
        return None


def decode_combined_data(frame: ControlFrame, iq: np.ndarray) -> bytes | None:
    """Equalize the full burst using all UW pilots, demapping each constellation separately."""
    token, mcs, lengths = _parse(frame)
    blocks = sum(lengths) + COMBINED_HEADER_BLOCKS
    if len(iq) < blocks * _PROFILE.block_syms * _PROFILE.sps:
        return None
    try:
        # The UW equalizer tracks phase and timing without decision feedback.
        # Request only the header LLRs, then restart data mapping at symbol zero.
        header_llrs, diag = rx_demod_scfde_burst(
            iq, _HEADER_MODULATION, profile=COMBINED_PROFILE,
            n_blocks=blocks, n_coded_bits=FAST_CONTROL_N_TX_BITS,
        )
        if _decode_control_llrs(header_llrs, fast=True) != frame:
            return None
    except ValueError:
        return None
    start = COMBINED_HEADER_BLOCKS * _PROFILE.data_syms
    noise = np.repeat(diag.eff_nv_blocks[COMBINED_HEADER_BLOCKS:], _PROFILE.data_syms)
    llrs = demap_symbols_to_llrs(diag.eq_symbols[start:], MCS_TABLE[mcs].modulation, noise)
    codecs = [_codec(mcs, n) for n in lengths]
    return _decode_data_llrs(frame, token, codecs, sum(lengths), llrs)


def decode_packet_data(frame: ControlFrame, iq: np.ndarray) -> bytes | None:
    """Blindly decode the detected data burst. Deliver only complete, CRC-valid packets."""
    token, mcs, lengths = _parse(frame)
    blocks = sum(lengths)
    if len(iq) < blocks * _PROFILE.block_syms * _PROFILE.sps:
        return None
    codecs = [_codec(mcs, n) for n in lengths]
    n_bits = sum(c.n_tx for c in codecs)
    try:
        llrs, _ = rx_demod_scfde_burst(
            iq, MCS_TABLE[mcs].modulation, profile=_PROFILE,
            n_blocks=blocks, n_coded_bits=n_bits, known_noise_var=None,
        )
    except ValueError:
        return None
    return _decode_data_llrs(frame, token, codecs, blocks, llrs)


def _decode_data_llrs(
    frame: ControlFrame, token: int, codecs: list[NRBG2LDPC], blocks: int, llrs: np.ndarray
) -> bytes | None:
    """Undo the data stripe order and verify all addressed slots before delivery."""
    n_bits = sum(c.n_tx for c in codecs)
    if len(llrs) != n_bits:
        return None
    ordered = np.empty_like(llrs)
    ordered.reshape(blocks, -1)[_stripe_order(blocks)] = llrs.reshape(blocks, -1)
    unmasked = np.where(_whitening(frame, n_bits), -ordered, ordered)
    payload = bytearray()
    bit_pos = 0
    for i, ldpc in enumerate(codecs):
        slot_llrs = deinterleave_llrs(unmasked[bit_pos : bit_pos + ldpc.n_tx])
        bit_pos += ldpc.n_tx
        info, _ = ldpc.decode(slot_llrs, rv=0, max_iter=SCFDE_BP_MAX_ITER)
        raw, ok = _unpack_and_check_crc32(info)
        if not ok or raw[:_SLOT.size] != _SLOT.pack(token, i, len(codecs)):
            return None
        payload.extend(raw[_SLOT.size:])
    return bytes(payload)
