"""Over-the-air ARQ wire framing, callsign packing, control burst PHY codec & SNR estimation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from functools import lru_cache
import struct

import numpy as np
from scipy.interpolate import CubicSpline

from hf_ai_modem.constants import (
    BASEBAND_FS_HZ,
    SCFDE_PROFILES,
    SNR_REF_BW_HZ,
    SCFDEProfile,
)
from hf_ai_modem.l2_phy.classical_rx import (
    RXDiagnostics,
    _estimate_uw_channel_ntap,
    _notch_cw_for_sync,
    cauchy_qrn_blanker,
    noise_whitened_mmse_fde,
    rx_demod_scfde_burst,
)
from hf_ai_modem.l2_phy.sc_fde_tx import (
    _preamble_half_seq,
    chu_unique_word,
    cp_chu_unique_word,
    demap_symbols_to_llrs,
    resolve_scfde_profile,
    rrc_taps,
    sc_fde_tx_burst,
)
from hf_ai_modem.l3_link.harq import CSITelemetry
from hf_ai_modem.l3_link.interleaver import deinterleave_llrs, interleave_bits
from hf_ai_modem.l3_link.ldpc import (
    NRBG2LDPC,
    crc16_ccitt,
    pack_bits_msb,
    unpack_bits_msb,
)

# 6-bit callsign alphabet (39 symbols -> lossless up to 8 chars in 48 bits / 6 bytes)
# Index 0 is space so trailing zero-padding decodes directly to spaces and strips cleanly.
_CALLSIGN_ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-"
_CALLSIGN_TO_CODE = {ch: idx for idx, ch in enumerate(_CALLSIGN_ALPHABET)}
CALLSIGN_MAX_LEN = 8
CALLSIGN_BYTES = 6

# Control frame wire & PHY constants (500 Hz narrowband pi/2-BPSK, R=0.40)
CONTROL_PAYLOAD_BYTES = 16
CONTROL_CRC_BYTES = 2
CONTROL_K_BITS = (CONTROL_PAYLOAD_BYTES + CONTROL_CRC_BYTES) * 8  # 144 bits
CONTROL_PROFILE: SCFDEProfile = SCFDE_PROFILES["scfde_500"]
CONTROL_BLOCKS = 15
CONTROL_N_TX_BITS = CONTROL_BLOCKS * CONTROL_PROFILE.data_syms  # 15 * 24 = 360 bits

# The PN-Chu pair is length-specific. 56-symbol halves distinguish control
# from 64-symbol data at the same baud rate, so a pending data capture never
# swallows the next ACK (and data is not sent to the fast control decoder).
FAST_CONTROL_BLOCKS = 4
FAST_CONTROL_PROFILE = replace(
    SCFDE_PROFILES["scfde_2400"],
    name="scfde_2400_control",
    preamble_half_len=56,
    blocks_per_subframe=FAST_CONTROL_BLOCKS,
)
FAST_CONTROL_N_TX_BITS = FAST_CONTROL_BLOCKS * FAST_CONTROL_PROFILE.data_syms  # 4 * 84 = 336

# The longer PN-Chu halves distinguish a shared header/data waveform from
# both standalone fast controls (56) and ordinary data bursts (64).
COMBINED_PROFILE = replace(
    SCFDE_PROFILES["scfde_2400"], name="scfde_2400_combined", preamble_half_len=72
)

# One QPSK block with a distinct 48-symbol PN-Chu pair. A longer RRC
# truncation span keeps the packet at exactly 288 symbols (150 ms).
COMPACT_RECEIPT_PROFILE = replace(
    SCFDE_PROFILES["scfde_2400"],
    name="scfde_2400_receipt",
    preamble_half_len=48,
    blocks_per_subframe=1,
    rrc_span_syms=28,
)
COMPACT_RECEIPT_SECONDS = 288 / COMPACT_RECEIPT_PROFILE.fs_sym
_RECEIPT_BODY = struct.Struct("!HI")  # request token, CRC32 of packed request + delivered bytes


def resolve_arq_profile(profile: SCFDEProfile | str) -> SCFDEProfile:
    """Resolve detected ARQ waveforms without registering additional data MCSs."""
    if profile == FAST_CONTROL_PROFILE.name:
        return FAST_CONTROL_PROFILE
    if profile == COMBINED_PROFILE.name:
        return COMBINED_PROFILE
    if profile == COMPACT_RECEIPT_PROFILE.name:
        return COMPACT_RECEIPT_PROFILE
    return resolve_scfde_profile(profile)


# Data subframe header: [session_id:1][seq:2 uint16][flags:1]
DATA_HDR_SIZE = 4
DATA_FLAG_EOF = 0x01
DATA_FLAG_L4_COMPRESSED = 0x02
DATA_FLAG_MULTI_SF = 0x04
DATA_FLAG_RESYNC = 0x08

_STRUCT_ADDR = struct.Struct("!BB6s6sbB")       # Addressed requests, DISC_ACK, PONG (16 B)
_STRUCT_CON_ACK = struct.Struct("!BB6s6s2s")    # CON_ACK (16 B)
_STRUCT_ACK = struct.Struct("!BBHBb2sBB6s")     # ACK, NACK, ACK_POLL (16 B)
_STRUCT_PACKET_ACK = struct.Struct("!BBHI2x6s")  # type, session, token, CRC32, reserved, source


@lru_cache(maxsize=2)
def _get_control_ldpc(fast: bool) -> NRBG2LDPC:
    """Reuse one OSD generator per transmitted codeword length."""
    return NRBG2LDPC(CONTROL_K_BITS, FAST_CONTROL_N_TX_BITS if fast else CONTROL_N_TX_BITS)


def pack_callsign(call: str) -> bytes:
    """Pack up to 8 characters from [A-Z0-9/- ] into exactly 6 bytes (6-bit big-endian)."""
    norm = call.strip().upper()
    if len(norm) > CALLSIGN_MAX_LEN:
        raise ValueError(f"Callsign too long (max {CALLSIGN_MAX_LEN} chars): {call!r}")
    padded = norm.ljust(CALLSIGN_MAX_LEN, " ")
    acc = 0
    for ch in padded:
        code = _CALLSIGN_TO_CODE.get(ch)
        if code is None:
            raise ValueError(f"Invalid callsign character {ch!r} in {call!r}")
        acc = (acc << 6) | code
    return acc.to_bytes(CALLSIGN_BYTES, byteorder="big")


def unpack_callsign(raw: bytes) -> str:
    """Unpack a 6-byte 6-bit packed callsign back to uppercase string."""
    if len(raw) != CALLSIGN_BYTES:
        raise ValueError(f"Packed callsign must be {CALLSIGN_BYTES} bytes, got {len(raw)}")
    val = int.from_bytes(raw, byteorder="big")
    chars: list[str] = []
    for shift in range(42, -1, -6):
        code = (val >> shift) & 0x3F
        if code >= len(_CALLSIGN_ALPHABET):
            raise ValueError(f"Invalid 6-bit callsign code {code}")
        chars.append(_CALLSIGN_ALPHABET[code])
    return "".join(chars).rstrip(" ")


class ControlFrameType(IntEnum):
    CON_REQ = 1
    CON_ACK = 2
    ACK = 3
    NACK = 4
    DISC_REQ = 5
    DISC_ACK = 6
    PING = 7
    PONG = 8
    ACK_POLL = 9
    PACKET_REQ = 10
    PACKET_ACK = 11
    # A shortened final codeword uses the type for MCS and cap_mcs for block count.
    PACKET_MCS3 = 12
    PACKET_MCS4 = 13
    PACKET_MCS5 = 14
    PACKET_MCS6 = 15
    PACKET_MCS7 = 16
    PACKET_MCS8 = 17
    PACKET_MCS9 = 18
    PACKET_MCS10 = 19


_ADDR_FRAME_TYPES = frozenset(
    {
        ControlFrameType.CON_REQ,
        ControlFrameType.DISC_REQ,
        ControlFrameType.DISC_ACK,
        ControlFrameType.PING,
        ControlFrameType.PONG,
        ControlFrameType.PACKET_REQ,
        ControlFrameType.PACKET_MCS3,
        ControlFrameType.PACKET_MCS4,
        ControlFrameType.PACKET_MCS5,
        ControlFrameType.PACKET_MCS6,
        ControlFrameType.PACKET_MCS7,
        ControlFrameType.PACKET_MCS8,
        ControlFrameType.PACKET_MCS9,
        ControlFrameType.PACKET_MCS10,
    }
)
_ACK_FRAME_TYPES = frozenset({ControlFrameType.ACK, ControlFrameType.NACK, ControlFrameType.ACK_POLL})


@dataclass(frozen=True)
class ControlFrame:
    """Exact 16-byte ARQ control frame carried by either control waveform."""

    frame_type: ControlFrameType
    session_id: int
    src_call: str = ""
    dst_call: str = ""
    cap_mcs: int = 10
    flags: int = 0
    seq: int = 0
    ack_bitmap: int = 0
    next_mcs: int = 0
    csi: CSITelemetry | None = None
    rx_window: int = 0
    receipt_crc: int = 0

    def pack(self) -> bytes:
        """Serialize frame to exactly 16 bytes."""
        ft = ControlFrameType(self.frame_type)
        if not (0 <= self.session_id <= 0xFF):
            raise ValueError(f"session_id out of range [0..255]: {self.session_id}")
        src_b = pack_callsign(self.src_call)
        if ft in _ADDR_FRAME_TYPES:
            dst_b = pack_callsign(self.dst_call)
            return _STRUCT_ADDR.pack(
                int(ft), self.session_id, src_b, dst_b, int(self.cap_mcs), int(self.flags)
            )
        if ft is ControlFrameType.CON_ACK:
            dst_b = pack_callsign(self.dst_call)
            csi = self.csi if self.csi is not None else CSITelemetry(0.0, 0.0, 0)
            return _STRUCT_CON_ACK.pack(int(ft), self.session_id, src_b, dst_b, csi.pack())
        if ft is ControlFrameType.PACKET_ACK:
            return _STRUCT_PACKET_ACK.pack(
                int(ft), self.session_id, self.seq, self.receipt_crc, src_b
            )
        if ft in _ACK_FRAME_TYPES:
            csi = self.csi if self.csi is not None else CSITelemetry(0.0, 0.0, 0)
            return _STRUCT_ACK.pack(
                int(ft),
                self.session_id,
                int(self.seq),
                int(self.ack_bitmap),
                int(self.next_mcs),
                csi.pack(),
                int(self.rx_window),
                int(self.flags),
                src_b,
            )
        raise ValueError(f"Unsupported frame type: {ft!r}")

    @classmethod
    def unpack(cls, raw: bytes) -> "ControlFrame":
        """Deserialize exactly 16 bytes into a ControlFrame."""
        if len(raw) != CONTROL_PAYLOAD_BYTES:
            raise ValueError(
                f"ControlFrame must be exactly {CONTROL_PAYLOAD_BYTES} bytes, got {len(raw)}"
            )
        ft = ControlFrameType(raw[0])
        if ft in _ADDR_FRAME_TYPES:
            _, sid, src_b, dst_b, cap_mcs, flags = _STRUCT_ADDR.unpack(raw)
            return cls(
                frame_type=ft,
                session_id=sid,
                src_call=unpack_callsign(src_b),
                dst_call=unpack_callsign(dst_b),
                cap_mcs=cap_mcs,
                flags=flags,
            )
        if ft is ControlFrameType.CON_ACK:
            _, sid, src_b, dst_b, csi_b = _STRUCT_CON_ACK.unpack(raw)
            return cls(
                frame_type=ft,
                session_id=sid,
                src_call=unpack_callsign(src_b),
                dst_call=unpack_callsign(dst_b),
                csi=CSITelemetry.unpack(csi_b),
            )
        if ft is ControlFrameType.PACKET_ACK:
            _, sid, token, crc, src_b = _STRUCT_PACKET_ACK.unpack(raw)
            return cls(
                frame_type=ft, session_id=sid, src_call=unpack_callsign(src_b),
                seq=token, receipt_crc=crc,
            )
        if ft in _ACK_FRAME_TYPES:
            _, sid, seq, ack_bm, next_mcs, csi_b, rx_win, flags, src_b = _STRUCT_ACK.unpack(raw)
            return cls(
                frame_type=ft,
                session_id=sid,
                src_call=unpack_callsign(src_b),
                seq=seq,
                ack_bitmap=ack_bm,
                next_mcs=next_mcs,
                csi=CSITelemetry.unpack(csi_b),
                rx_window=rx_win,
                flags=flags,
            )
        raise ValueError(f"Unsupported frame type: {ft!r}")


def _check_control_crc_and_frame(info_bits: np.ndarray) -> bool:
    raw = pack_bits_msb(info_bits)
    if len(raw) != CONTROL_PAYLOAD_BYTES + CONTROL_CRC_BYTES:
        return False
    body, rx_crc = raw[:-2], struct.unpack("!H", raw[-2:])[0]
    if crc16_ccitt(body) != rx_crc:
        return False
    try:
        ControlFrame.unpack(body)
    except ValueError:
        return False
    return True


def _encode_control_bits(frame: ControlFrame, *, fast: bool) -> np.ndarray:
    """CRC, LDPC and interleaving shared by standalone and embedded controls."""
    payload = frame.pack()
    crc = crc16_ccitt(payload)
    info_bits = unpack_bits_msb(payload + struct.pack("!H", crc), CONTROL_K_BITS)
    coded = _get_control_ldpc(fast).encode(info_bits, rv=0)
    return interleave_bits(coded)


@lru_cache(maxsize=1)
def _receipt_ldpc() -> NRBG2LDPC:
    return NRBG2LDPC((_RECEIPT_BODY.size + CONTROL_CRC_BYTES) * 8, 2 * COMPACT_RECEIPT_PROFILE.data_syms)


def encode_compact_receipt(ack: ControlFrame) -> np.ndarray:
    """Encode a Direct receipt's complete token and CRC32 in a single QPSK block."""
    if ack.frame_type != ControlFrameType.PACKET_ACK:
        raise ValueError("Compact receipts require a PACKET_ACK")
    if not 0 <= ack.seq <= 0xFFFF or not 0 <= ack.receipt_crc <= 0xFFFFFFFF:
        raise ValueError("Compact receipt requires a 16-bit token and a 32-bit receipt CRC")
    body = _RECEIPT_BODY.pack(ack.seq, ack.receipt_crc)
    ldpc = _receipt_ldpc()
    info = unpack_bits_msb(body + struct.pack("!H", crc16_ccitt(body)), ldpc.k_bits)
    coded = interleave_bits(ldpc.encode(info, rv=0))
    iq, _ = sc_fde_tx_burst(coded, "pi/4-QPSK", profile=COMPACT_RECEIPT_PROFILE)
    return iq


def _check_receipt_crc(bits: np.ndarray) -> bool:
    raw = pack_bits_msb(bits)
    return crc16_ccitt(raw[:-2]) == int.from_bytes(raw[-2:], "big")


def decode_compact_receipt(iq: np.ndarray) -> tuple[int, int] | None:
    """Blindly recover (token, receipt CRC32) for comparison with an outstanding request."""
    profile = COMPACT_RECEIPT_PROFILE
    minimum = (2 * profile.preamble_half_len + profile.block_syms + profile.uw_syms) * profile.sps
    if len(iq) < minimum or not np.all(np.isfinite(iq)) or not np.any(iq):
        return None
    ldpc = _receipt_ldpc()
    try:
        llrs, _ = rx_demod_scfde_burst(
            iq, "pi/4-QPSK", n_blocks=1, n_coded_bits=ldpc.n_tx,
            profile=profile, known_noise_var=None, coherent_uw=True,
        )
        info, ok = ldpc.decode(
            deinterleave_llrs(llrs), rv=0, max_iter=150,
            osd_order=2, crc_check=_check_receipt_crc,
        )
    except ValueError:
        return None
    if not ok:
        return None
    return _RECEIPT_BODY.unpack_from(pack_bits_msb(info))


def encode_control_burst(frame: ControlFrame, *, fast: bool = False) -> np.ndarray:
    """Encode 9600 Hz complex IQ. Robust 500 Hz remains the default."""
    coded_tx = _encode_control_bits(frame, fast=fast)
    profile = FAST_CONTROL_PROFILE if fast else CONTROL_PROFILE
    iq, _ = sc_fde_tx_burst(coded_tx, "pi/2-bpsk", profile=profile)
    return iq.astype(np.complex64, copy=False)


def _coherent_control_sync_and_demod(
    rx_iq: np.ndarray,
    *,
    known_noise_var: float | None = None,
) -> tuple[np.ndarray, RXDiagnostics] | None:
    """Deep-SNR fallback for control bursts: wide coherent PN-Chu sync + static-channel UW average.

    Recovers marginal -10 dB AWGN frames where Schmidl-Cox coarse lock slips or per-block
    8-symbol CPE jitter degrades the 4-symbol Chu pilot estimate.
    """
    prof = CONTROL_PROFILE
    sps = prof.sps
    fs_hz = BASEBAND_FS_HZ
    half_len = prof.preamble_half_len
    L = half_len * sps
    blk_syms = prof.block_syms
    uw_guard = prof.uw_guard_syms
    uw_pilot = prof.uw_pilot_syms
    uw_syms = prof.uw_syms
    data_syms = prof.data_syms
    inband_half = 0.5 * prof.occupied_bw_hz

    iq = cauchy_qrn_blanker(rx_iq)
    taps = rrc_taps(sps=sps, alpha=prof.rrc_alpha, span_symbols=prof.rrc_span_syms)
    mf_full = np.convolve(iq, taps[::-1], mode="full") / np.float32(np.sqrt(sps))
    mf_delay = len(taps) - 1
    mf = _notch_cw_for_sync(
        mf_full[mf_delay : mf_delay + len(iq)].astype(np.complex64),
        fs_hz=fs_hz,
        inband_half_hz=inband_half,
    )

    search_max = min(len(mf) - 2 * L - 1, 200 * sps)
    if search_max <= 0:
        return None

    # Full coherent search across CFO grid (-75..+75 Hz) at symbol-spaced phases
    pn = _preamble_half_seq(half_len).astype(np.complex128)
    ref_2 = np.concatenate([pn, pn])
    seg_len = search_max + 2 * L
    seg = mf[:seg_len].astype(np.complex128)
    t_seg = np.arange(seg_len, dtype=np.float64) / fs_hz

    best_score = -1.0
    best_off = 0
    best_cfo = 0.0
    for cand_cfo in np.arange(-75.0, 75.1, 2.0):
        derot = seg * np.exp(-1j * 2.0 * np.pi * cand_cfo * t_seg)
        for ph in range(sps):
            sub = derot[ph::sps]
            if len(sub) < len(ref_2):
                continue
            c = np.abs(np.correlate(sub, ref_2, mode="valid"))
            idx = int(np.argmax(c))
            sc = float(c[idx])
            if sc > best_score:
                best_score = sc
                best_off = ph + idx * sps
                best_cfo = float(cand_cfo)

    # Fine timing & 0.25 Hz CFO polish around winner
    win_lo = max(0, best_off - 2 * sps)
    win_hi = min(len(mf) - 2 * L, best_off + 2 * sps)
    seg_f = mf[win_lo : win_hi + 2 * L].astype(np.complex128)
    t_f = np.arange(len(seg_f), dtype=np.float64) / fs_hz
    ref_up = np.zeros(2 * L, dtype=np.complex128)
    ref_up[0:L:sps] = pn
    ref_up[L : 2 * L : sps] = pn

    fine_score = -1.0
    fine_off = best_off - win_lo
    fine_cfo = best_cfo
    for dc in np.arange(-2.0, 2.01, 0.25):
        cand = best_cfo + float(dc)
        derot = seg_f * np.exp(-1j * 2.0 * np.pi * cand * t_f)
        corr = np.abs(np.correlate(derot, ref_up, mode="valid"))
        idx = int(np.argmax(corr))
        sc = float(corr[idx])
        if sc > fine_score:
            fine_score = sc
            fine_off = idx
            fine_cfo = cand

    derot_f = seg_f * np.exp(-1j * 2.0 * np.pi * fine_cfo * t_f)
    corr_f = np.abs(np.correlate(derot_f, ref_up, mode="valid"))
    frac = 0.0
    if 0 < fine_off < len(corr_f) - 1:
        y0, y1, y2 = corr_f[fine_off - 1], corr_f[fine_off], corr_f[fine_off + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    payload_start = float(win_lo + fine_off + frac + 2 * L)

    # Derotate full stream and sample blocks + all 16 UWs
    t_all = np.arange(len(mf), dtype=np.float64) / fs_hz
    mf_derot = (mf * np.exp(-1j * 2.0 * np.pi * fine_cfo * t_all)).astype(np.complex64)
    total_syms = CONTROL_BLOCKS * blk_syms + uw_syms
    sym_times = payload_start + np.arange(total_syms, dtype=np.float64) * sps
    src_t = np.arange(len(mf_derot), dtype=np.float64)
    cs_re = CubicSpline(src_t, mf_derot.real.astype(np.float64), extrapolate=False)
    cs_im = CubicSpline(src_t, mf_derot.imag.astype(np.float64), extrapolate=False)
    valid = (sym_times >= 0.0) & (sym_times <= len(mf_derot) - 1)
    rx_syms = np.zeros(total_syms, dtype=np.complex64)
    rx_syms[valid] = (cs_re(sym_times[valid]) + 1j * cs_im(sym_times[valid])).astype(np.complex64)

    # Refine residual CFO using coherent unwrapped phase across the 16 UW pilots
    chu_p = chu_unique_word(uw_pilot)
    chu_fft = np.fft.fft(chu_p)
    uw_ref = cp_chu_unique_word(guard_len=uw_guard, pilot_len=uw_pilot)
    uw_corrs = np.array(
        [
            np.vdot(uw_ref, rx_syms[b * blk_syms : b * blk_syms + uw_syms])
            for b in range(CONTROL_BLOCKS + 1)
        ],
        dtype=np.complex128,
    )
    t_uw = np.arange(CONTROL_BLOCKS + 1, dtype=np.float64) * blk_syms * sps
    phases = np.unwrap(np.angle(uw_corrs))
    slope, ph0 = np.polyfit(t_uw, phases, 1)
    res_cfo = float(slope) * fs_hz / (2.0 * np.pi)
    if abs(res_cfo) <= 3.0:
        rms_ph = float(np.sqrt(np.mean((phases - (slope * t_uw + ph0)) ** 2)))
        if rms_ph < 0.7:
            fine_cfo += res_cfo
            mf_derot = (mf * np.exp(-1j * 2.0 * np.pi * fine_cfo * t_all)).astype(np.complex64)
            cs_re = CubicSpline(src_t, mf_derot.real.astype(np.float64), extrapolate=False)
            cs_im = CubicSpline(src_t, mf_derot.imag.astype(np.float64), extrapolate=False)
            rx_syms[valid] = (cs_re(sym_times[valid]) + 1j * cs_im(sym_times[valid])).astype(
                np.complex64
            )

    # Coherent static-channel average across all 16 clean 4-symbol Chu pilots (+12 dB pilot SNR!)
    h_list = np.stack(
        [
            _estimate_uw_channel_ntap(
                rx_syms[b * blk_syms : b * blk_syms + uw_syms],
                chu_fft,
                guard_syms=uw_guard,
                pilot_syms=uw_pilot,
            )
            for b in range(CONTROL_BLOCKS + 1)
        ]
    )
    h_avg = np.mean(h_list, axis=0).astype(np.complex64)
    # Estimate noise variance from pilot residual around coherent mean
    pilot_obs = np.stack(
        [
            rx_syms[b * blk_syms + uw_guard : b * blk_syms + uw_syms]
            for b in range(CONTROL_BLOCKS + 1)
        ]
    )
    pred_p = np.fft.ifft(np.fft.fft(h_avg) * chu_fft)
    est_nv = float(np.mean(np.abs(pilot_obs - pred_p[None, :]) ** 2)) * (
        (CONTROL_BLOCKS + 1) / float(CONTROL_BLOCKS)
    )
    if known_noise_var is not None:
        scalar_nv = max(0.5 * (known_noise_var / sps) + 0.5 * est_nv, 1e-4)
    else:
        scalar_nv = max(est_nv, 1e-4)

    # Sparse tap gating using 16-snapshot averaged posterior variance
    err_var = scalar_nv / float((CONTROL_BLOCKS + 1) * uw_pilot)
    p = np.abs(h_avg) ** 2
    pk = float(np.max(p))
    if pk > 0.0:
        keep = (p >= max(4.0 * err_var, 0.02 * pk)) | (p >= 0.25 * pk)
        h_avg = np.where(keep, h_avg, 0.0).astype(np.complex64)
        n_active = max(int(np.sum(keep)), 1)
    else:
        n_active = 1

    h_pad = np.zeros(blk_syms, dtype=np.complex64)
    n_causal = max(1, uw_pilot - 1)
    n_pre = uw_pilot - n_causal
    h_pad[:n_causal] = h_avg[:n_causal]
    if n_pre > 0:
        h_pad[-n_pre:] = h_avg[n_causal : n_causal + n_pre]
    h_freq = np.fft.fft(h_pad)
    noise_psd = np.full(blk_syms, scalar_nv + err_var * n_active, dtype=np.float64)
    h2 = np.abs(h_freq) ** 2
    mu_mmse = max(float(np.mean(h2 / (h2 + noise_psd))), 0.05)

    # Single coherent global CPE over all 16 UWs combined (128 symbols, zero per-block phase jitter)
    eq_blocks: list[np.ndarray] = []
    eq_uws: list[np.ndarray] = []
    for b in range(CONTROL_BLOCKS):
        off = b * blk_syms
        rx_blk = rx_syms[off + uw_syms : off + uw_syms + blk_syms]
        eq_blk = (noise_whitened_mmse_fde(rx_blk, h_freq, noise_psd) / np.float32(mu_mmse)).astype(
            np.complex64
        )
        eq_blocks.append(eq_blk[:data_syms])
        eq_uws.append(eq_blk[data_syms:])
    cpe_acc = sum(np.vdot(uw_ref, eu) for eu in eq_uws)
    rot_cpe = np.exp(-1j * np.angle(cpe_acc)).astype(np.complex64) if abs(cpe_acc) > 1e-6 else np.complex64(1.0)
    eq_syms = (np.concatenate(eq_blocks) * rot_cpe).astype(np.complex64)
    sinr = mu_mmse / max(1.0 - mu_mmse, 1e-4)
    eff_nv = max(1.0 / max(sinr, 1e-3), 1e-3)
    llrs = demap_symbols_to_llrs(eq_syms, "pi/2-bpsk", eff_nv, num_bits=CONTROL_N_TX_BITS)
    diag = RXDiagnostics(
        cfo_est_hz=fine_cfo,
        sfo_est_ppm=0.0,
        payload_start_sample=payload_start,
        est_eff_noise_var=eff_nv,
        eq_symbols=eq_syms,
    )
    return llrs, diag


def _decode_control_llrs(llrs: np.ndarray, *, fast: bool, osd_order: int = 2) -> ControlFrame | None:
    """Check the LDPC codeword and control CRC after waveform-specific demodulation."""
    info, ok = _get_control_ldpc(fast).decode(
        deinterleave_llrs(llrs),
        rv=0,
        max_iter=150,
        osd_order=osd_order,
        crc_check=_check_control_crc_and_frame,
    )
    if not ok:
        return None
    return ControlFrame.unpack(pack_bits_msb(info)[:CONTROL_PAYLOAD_BYTES])


def decode_control_burst(
    rx_iq: np.ndarray,
    *,
    known_noise_var: float | None = None,
    osd_order: int = 2,
    fast: bool = False,
) -> tuple[ControlFrame | None, RXDiagnostics | None]:
    """Decode the indicated control waveform with blind sync and LDPC+OSD+CRC-16."""
    ldpc = _get_control_ldpc(fast)
    diag: RXDiagnostics | None = None

    try:
        llrs_tx, diag = rx_demod_scfde_burst(
            rx_iq,
            "pi/2-bpsk",
            n_blocks=FAST_CONTROL_BLOCKS if fast else CONTROL_BLOCKS,
            n_coded_bits=ldpc.n_tx,
            profile=FAST_CONTROL_PROFILE if fast else CONTROL_PROFILE,
            known_noise_var=known_noise_var,
        )
        frame = _decode_control_llrs(llrs_tx, fast=fast, osd_order=osd_order)
        if frame is not None:
            return frame, diag
    except ValueError:
        return None, None

    if fast:
        # The deep-SNR rescue below only applies to the narrowband 16-UW waveform.
        return None, diag

    # Fallback: wide coherent PN-Chu sync + static-channel 16-UW average (rescues -10 dB AWGN outliers)
    fb = _coherent_control_sync_and_demod(rx_iq, known_noise_var=known_noise_var)
    if fb is not None:
        llrs_fb_tx, diag_fb = fb
        frame = _decode_control_llrs(llrs_fb_tx, fast=False, osd_order=osd_order)
        if frame is not None:
            return frame, diag_fb
        if diag is None:
            diag = diag_fb

    return None, diag


def pack_data_subframe(
    session_id: int,
    seq: int,
    chunk: bytes,
    *,
    eof: bool = False,
    l4_compressed: bool = False,
    multi_sf: bool = False,
    resync: bool = False,
    sf_idx: int = 0,
) -> bytes:
    """Prepend 4-byte ARQ data subframe header: [session_id:1][seq:2 uint16][flags:1]."""
    if not (0 <= session_id <= 0xFF):
        raise ValueError(f"session_id out of range [0..255]: {session_id}")
    if not (0 <= seq <= 0xFFFF):
        raise ValueError(f"seq out of range [0..65535]: {seq}")
    if not (0 <= sf_idx <= 0x0F):
        raise ValueError(f"sf_idx out of range [0..15]: {sf_idx}")
    flags = (sf_idx & 0x0F) << 4
    if eof:
        flags |= DATA_FLAG_EOF
    if l4_compressed:
        flags |= DATA_FLAG_L4_COMPRESSED
    if multi_sf:
        flags |= DATA_FLAG_MULTI_SF
    if resync:
        flags |= DATA_FLAG_RESYNC
    return struct.pack("!BHB", session_id, seq, flags) + bytes(chunk)


def unpack_data_subframe(raw: bytes) -> tuple[int, int, int, bytes]:
    """Unpack 4-byte data subframe header -> (session_id, seq, flags, chunk)."""
    if len(raw) < DATA_HDR_SIZE:
        raise ValueError(
            f"Data subframe shorter than header ({DATA_HDR_SIZE} B): got {len(raw)} B"
        )
    session_id, seq, flags = struct.unpack("!BHB", raw[:DATA_HDR_SIZE])
    return session_id, seq, flags, bytes(raw[DATA_HDR_SIZE:])


def estimate_snr_2500_from_diag(diag: RXDiagnostics, profile: SCFDEProfile | str) -> float:
    """Convert RXDiagnostics.est_eff_noise_var and profile occupied BW to SNR_2500 (dB)."""
    prof = resolve_arq_profile(profile)
    eff_nv = max(float(diag.est_eff_noise_var), 1e-6)
    snr_db = 10.0 * np.log10((prof.occupied_bw_hz / SNR_REF_BW_HZ) / eff_nv)
    return float(max(-30.0, min(31.5, snr_db)))
