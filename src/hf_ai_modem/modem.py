"""End-to-end 4-layer HF AI Modem loopback engine (L4 <-> L3 <-> L2 <-> L1).

Supports BOTH:
  - Regime A (UW-SC-FDE, MCS 0..6): single-subframe or multi-subframe selective IR-HARQ bursts
  - Regime B (100 Hz Deep Floor 16-FSK, MCS -1/-2): CRC-16 + OSD-2 + 1..4 slot soft stacking
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from hf_ai_modem.constants import (
    BASEBAND_FS_HZ,
    DEEP_FSK_DATA_SYMS,
    MCS_TABLE,
    Regime,
)
from hf_ai_modem.l2_phy.classical_rx import RXDiagnostics, rx_demod_scfde_burst
from hf_ai_modem.l2_phy.deep_floor import (
    DEEP_16FSK,
    DEEP_32FSK,
    DeepFSKProfile,
    deep_fsk_demod_soft,
    deep_fsk_energies_to_llrs,
    deep_fsk_modulate,
    deep_fsk_sync,
    deep_fsk_tone_energies,
)
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.harq import DeepSlotStacker
from hf_ai_modem.l3_link.ldpc import (
    NRBG2LDPC,
    crc16_ccitt,
    crc32_ieee,
    pack_bits_msb,
    unpack_bits_msb,
)


@dataclass
class FrameDecodeResult:
    ok: bool
    payload: bytes
    rv_used: int
    slots_used: int
    papr_db: float
    oob_imd_dbc: float
    diag: RXDiagnostics | None = None


def _pack_with_crc32(payload: bytes, k_bits: int) -> np.ndarray:
    """Pack `[uint16 len][payload][zero-pad][uint32 crc32]` into exact `k_bits`."""
    total_bytes = k_bits // 8
    max_pay = total_bytes - 6
    if len(payload) > max_pay:
        raise ValueError(f"Payload {len(payload)} B exceeds codeblock capacity {max_pay} B")
    body = struct.pack("!H", len(payload)) + payload + bytes(max_pay - len(payload))
    crc = crc32_ieee(body)
    full = body + struct.pack("!I", crc)
    return unpack_bits_msb(full, k_bits)


def _unpack_and_check_crc32(info_bits: np.ndarray) -> tuple[bytes, bool]:
    raw = pack_bits_msb(info_bits)
    if len(raw) < 6:
        return b"", False
    body, rx_crc = raw[:-4], struct.unpack("!I", raw[-4:])[0]
    if crc32_ieee(body) != rx_crc:
        return b"", False
    pay_len = struct.unpack("!H", body[:2])[0]
    if pay_len > len(body) - 2:
        return b"", False
    return body[2 : 2 + pay_len], True


def _pack_with_crc16(payload: bytes, k_bits: int) -> np.ndarray:
    """Pack `[uint8 len][payload][zero-pad][uint16 crc16]` into exact `k_bits` (Deep Floor)."""
    total_bytes = k_bits // 8
    max_pay = total_bytes - 3
    if len(payload) > max_pay:
        raise ValueError(f"Payload {len(payload)} B exceeds Deep Floor capacity {max_pay} B")
    body = struct.pack("!B", len(payload)) + payload + bytes(max_pay - len(payload))
    crc = crc16_ccitt(body)
    full = body + struct.pack("!H", crc)
    return unpack_bits_msb(full, k_bits)


def _unpack_and_check_crc16(info_bits: np.ndarray) -> tuple[bytes, bool]:
    raw = pack_bits_msb(info_bits)
    if len(raw) < 3:
        return b"", False
    body, rx_crc = raw[:-2], struct.unpack("!H", raw[-2:])[0]
    if crc16_ccitt(body) != rx_crc:
        return b"", False
    pay_len = body[0]
    if pay_len > len(body) - 1:
        return b"", False
    return body[1 : 1 + pay_len], True


def deep_profile_for_mcs(mcs_id: int) -> DeepFSKProfile:
    return DEEP_32FSK if mcs_id == -2 else DEEP_16FSK


def make_ldpc_for_mcs(mcs_id: int, *, blocks_per_codeword: int = 19) -> NRBG2LDPC:
    """Construct exact rate-matched `NRBG2LDPC` for a given MCS ID and subframe length."""
    m = MCS_TABLE[mcs_id]
    if m.regime is Regime.DEEP_FSK:
        prof = deep_profile_for_mcs(mcs_id)
        # MCS -2 (32-FSK 320 ms): K=80,  N=195 (R=0.410, 7 B raw -> 4-slot @ -26 dB!)
        # MCS -1 (16-FSK 160 ms): K=128, N=312 (R=0.410, 13 B raw -> 1-slot @ -20 dB!)
        k_bits = 80 if mcs_id == -2 else 128
        return NRBG2LDPC(k_bits=k_bits, n_tx_bits=prof.n_coded_bits)

    # Regime A (UW-SC-FDE): `blocks_per_codeword` * 84 symbols
    n_syms = blocks_per_codeword * 84
    if m.modulation.lower() == "pi/2-bpsk-walsh4":
        n_tx = n_syms // 4
    elif m.modulation.lower() == "pi/2-bpsk-rep2":
        n_tx = n_syms // 2
    else:
        from hf_ai_modem.l2_phy.sc_fde_tx import bits_per_constellation_symbol

        n_tx = n_syms * bits_per_constellation_symbol(m.modulation)

    k_raw = int(round(n_tx * m.code_rate))
    # Byte-align k_bits cleanly (multiple of 8)
    k_bits = max(64, (k_raw // 8) * 8)
    return NRBG2LDPC(k_bits=k_bits, n_tx_bits=n_tx)


def run_scfde_ir_harq_loopback(
    payload: bytes,
    mcs_id: int,
    channel_fn,
    *,
    blocks_per_codeword: int = 19,
    max_rvs: int = 3,
    clip_papr_db: float | None = None,
    enable_cauchy_blanker: bool = True,
    enable_noise_whitening: bool = True,
    denoiser=None,
    equalizer=None,
    turbo_iters: int = 0,
) -> FrameDecodeResult:
    """Transmit & decode one UW-SC-FDE subframe with IR-HARQ + optional Phase 4 Neural/Turbo RX."""
    from hf_ai_modem.constants import SCFDE_DATA_SYMS
    from hf_ai_modem.l2_phy.cnn_equalizer import soft_expected_symbols, soft_ic_mmse_turbo_block
    from hf_ai_modem.l2_phy.sc_fde_tx import bits_per_constellation_symbol, demap_symbols_to_llrs

    m = MCS_TABLE[mcs_id]
    ldpc = make_ldpc_for_mcs(mcs_id, blocks_per_codeword=blocks_per_codeword)
    info_bits = _pack_with_crc32(payload, ldpc.k_bits)
    mother_llr_buf = np.zeros(ldpc.n_mother, dtype=np.float32)

    last_diag: RXDiagnostics | None = None
    last_papr = 0.0
    last_oob = -99.0
    is_spread = m.modulation.lower() in ("pi/2-bpsk-walsh4", "pi/2-bpsk-rep2")

    for rv in range(max_rvs):
        coded = ldpc.encode(info_bits, rv=rv)
        tx_iq, meta = sc_fde_tx_burst(coded, m.modulation, clip_papr_db=clip_papr_db)
        last_papr = meta["papr_db"]
        last_oob = meta["oob_imd_dbc"]

        rx_iq, nvar = channel_fn(tx_iq, rv)
        rx_llrs, diag = rx_demod_scfde_burst(
            rx_iq,
            m.modulation,
            n_blocks=meta["n_blocks"],
            n_coded_bits=meta["n_coded_bits"],
            enable_cauchy_blanker=enable_cauchy_blanker,
            enable_noise_whitening=enable_noise_whitening,
            known_noise_var=nvar,
            denoiser=denoiser,
            equalizer=equalizer,
        )
        last_diag = diag

        prev_mother = mother_llr_buf.copy()
        cur_mother_rv = ldpc.map_rx_llrs_to_mother(rx_llrs, rv=rv)
        mother_llr_buf = prev_mother + cur_mother_rv

        dec_info, ok_bp, ext_mother = ldpc.decode_mother(
            mother_llr_buf, max_iter=40, damping=0.75, return_extrinsic=True
        )
        dec_pay, ok_crc = _unpack_and_check_crc32(dec_info)
        if ok_crc:
            return FrameDecodeResult(
                ok=True,
                payload=dec_pay,
                rv_used=rv + 1,
                slots_used=rv + 1,
                papr_db=last_papr,
                oob_imd_dbc=last_oob,
                diag=last_diag,
            )

        # Phase 4 Turbo Equalization loop (BICM-ID): feed LDPC extrinsic LLRs back into
        # Soft-ISI Cancellation MMSE + Stage 2 2D-CNN on CRC failure!
        if turbo_iters > 0 and (not is_spread) and diag.rx_blocks is not None:
            m_bits = bits_per_constellation_symbol(m.modulation)
            n_blocks = meta["n_blocks"]
            n_syms = n_blocks * SCFDE_DATA_SYMS
            rv_idx = ldpc.rv_indices(rv)

            for _t in range(turbo_iters):
                ext_tx = np.clip(ext_mother[rv_idx] * np.float32(0.5), -6.0, 6.0)
                s_mean, s_var = soft_expected_symbols(ext_tx, m.modulation, n_syms)
                s_mean_2d = s_mean.reshape(n_blocks, SCFDE_DATA_SYMS)
                s_var_2d = s_var.reshape(n_blocks, SCFDE_DATA_SYMS)

                eq_sic_list = []
                nv_sic_arr = np.empty(n_blocks, dtype=np.float32)
                for b in range(n_blocks):
                    s_ext, eff_nv = soft_ic_mmse_turbo_block(
                        diag.rx_blocks[b],
                        diag.h_freqs[b],
                        diag.noise_psd_96,
                        s_mean_2d[b],
                        s_var_2d[b],
                    )
                    eq_sic_list.append(s_ext)
                    nv_sic_arr[b] = eff_nv

                eq_sic_flat = np.concatenate(eq_sic_list).astype(np.complex64)
                sic_llrs = demap_symbols_to_llrs(
                    eq_sic_flat,
                    m.modulation,
                    np.repeat(nv_sic_arr, SCFDE_DATA_SYMS),
                    num_bits=meta["n_coded_bits"],
                )
                if equalizer is not None and m_bits <= 4:
                    sic_llrs = equalizer.refine_llrs(
                        eq_sic_flat,
                        diag.rx_data_syms,
                        diag.h_time_grid,
                        nv_sic_arr,
                        sic_llrs,
                        n_blocks=n_blocks,
                        m_bits=m_bits,
                        n_coded_bits=meta["n_coded_bits"],
                        prior_llrs=ext_tx,
                    )

                # Damped turbo LLR update prevents divergence on deep-fade subframes
                blended_llrs = (np.float32(0.70) * sic_llrs + np.float32(0.30) * rx_llrs).astype(np.float32)
                mother_llr_buf = prev_mother + ldpc.map_rx_llrs_to_mother(blended_llrs, rv=rv)
                dec_info, ok_bp, ext_mother = ldpc.decode_mother(
                    mother_llr_buf, max_iter=40, damping=0.75, return_extrinsic=True
                )
                dec_pay, ok_crc = _unpack_and_check_crc32(dec_info)
                if ok_crc:
                    return FrameDecodeResult(
                        ok=True,
                        payload=dec_pay,
                        rv_used=rv + 1,
                        slots_used=rv + 1,
                        papr_db=last_papr,
                        oob_imd_dbc=last_oob,
                        diag=last_diag,
                    )

    return FrameDecodeResult(
        ok=False,
        payload=b"",
        rv_used=max_rvs,
        slots_used=max_rvs,
        papr_db=last_papr,
        oob_imd_dbc=last_oob,
        diag=last_diag,
    )


def run_deep_floor_loopback(
    payload: bytes,
    mcs_id: int,
    channel_fn,
    *,
    max_slots: int = 4,
    osd_order: int = 2,
    use_blind_sync: bool = False,
    enable_cauchy_blanker: bool = True,
) -> FrameDecodeResult:
    """Transmit & decode a 100 Hz Deep Floor M-FSK frame with CRC-16 + BP-OSD-2 + Neyman-Pearson stacking."""
    if mcs_id not in (-1, -2):
        raise ValueError("Deep Floor requires mcs_id in (-1, -2)")
    prof = deep_profile_for_mcs(mcs_id)
    ldpc = make_ldpc_for_mcs(mcs_id)
    info_bits = _pack_with_crc16(payload, ldpc.k_bits)
    coded = ldpc.encode(info_bits, rv=0)
    tx_iq = deep_fsk_modulate(coded, profile=prof)
    energy_sum = np.zeros((prof.n_data_syms, prof.m), dtype=np.float64)

    def _crc_gate(bits: np.ndarray) -> bool:
        _, ok = _unpack_and_check_crc16(bits)
        return ok

    for slot in range(1, max_slots + 1):
        rx_iq, nvar = channel_fn(tx_iq, slot - 1)
        if use_blind_sync:
            t0, cfo_est, _ = deep_fsk_sync(rx_iq, profile=prof)
            seg = rx_iq[t0:]
        else:
            cfo_est = 0.0
            seg = rx_iq

        nv = nvar if nvar is not None else 1.0
        slot_e = deep_fsk_tone_energies(
            seg,
            profile=prof,
            center_offset_hz=cfo_est,
            enable_cauchy_blanker=enable_cauchy_blanker,
        )
        # Neyman-Pearson power-matrix stacking BEFORE exact logsumexp LLR extraction
        energy_sum += slot_e / max(nv, 1e-6)
        stacked_llrs = deep_fsk_energies_to_llrs(energy_sum, profile=prof, noise_var=1.0)
        dec_info, ok = ldpc.decode(
            stacked_llrs,
            rv=0,
            max_iter=40,
            osd_order=osd_order,
            crc_check=_crc_gate,
        )
        if ok:
            dec_pay, ok_crc = _unpack_and_check_crc16(dec_info)
            if ok_crc:
                return FrameDecodeResult(
                    ok=True,
                    payload=dec_pay,
                    rv_used=1,
                    slots_used=slot,
                    papr_db=0.0,
                    oob_imd_dbc=-60.0,
                )

    return FrameDecodeResult(
        ok=False,
        payload=b"",
        rv_used=1,
        slots_used=max_slots,
        papr_db=0.0,
        oob_imd_dbc=-60.0,
    )
