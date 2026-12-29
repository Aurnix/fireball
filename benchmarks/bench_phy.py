"""Phase 2 + Phase 3 PHY benchmark harness: capacity table, PAPR/IMD & live SNR_2500 sweep."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.constants import MCS_TABLE, Regime, SCFDE_DATA_SYMS
from hf_ai_modem.l1_sim import (
    add_awgn_snr2500,
    add_cw_qrm,
    add_middleton_qrn,
    apply_hf_channel,
)
from hf_ai_modem.l2_phy.deep_floor import deep_fsk_modulate
from hf_ai_modem.l2_phy.sc_fde_tx import (
    apsk_constellation,
    assemble_uw_scfde_blocks,
    measure_oob_imd_dbc,
    measure_papr_db,
    pulse_shape,
    soft_clip_papr,
)
from hf_ai_modem.modem import (
    make_ldpc_for_mcs,
    run_deep_floor_loopback,
    run_scfde_ir_harq_loopback,
)


def print_capacity_table(l4_lite_x: float = 5.5, l4_full_x: float = 8.5) -> None:
    print("hf-ai-modem v0.2 — Unified MCS Capacity Table (SNR_2500Hz AWGN reference)")
    print("-" * 102)
    print(
        f"{'MCS':>4} | {'Regime / BW':<16} | {'Min SNR':>8} | {'Frame':>6} | "
        f"{'Raw B':>7} | {'Sust bps':>9} | {'L4-Lite':>9} | {'L4-Full':>9}"
    )
    print("-" * 102)
    for mcs_id in sorted(MCS_TABLE):
        m = MCS_TABLE[mcs_id]
        raw_b = m.raw_payload_bytes
        lite_b = int(round(raw_b * l4_lite_x))
        full_b = int(round(raw_b * l4_full_x))
        print(
            f"{m.mcs_id:>4} | {m.bw_profile:<16} | {m.min_awgn_snr_2500_db:>+6.1f}dB | "
            f"{m.frame_duration_s:>5.1f}s | {raw_b:>6}B | {m.sustained_raw_bps:>8.1f} | "
            f"{lite_b:>8}B | {full_b:>8}B"
        )
        if m.mcs_id == -2:
            for slots, snr in ((2, -25.0), (4, -27.0)):
                dur = m.frame_duration_s * slots
                bps = m.raw_payload_bits / dur
                print(
                    f"{'  └':>4} | {'deep_100 ' + str(slots) + '-slot':<16} | {snr:>+6.1f}dB | "
                    f"{dur:>5.1f}s | {raw_b:>6}B | {bps:>8.1f} | "
                    f"{lite_b:>8}B | {full_b:>8}B"
                )
    print("-" * 102)


def measure_waveforms() -> None:
    rng = np.random.default_rng(42)
    print("\nMeasured TX PAPR & Out-of-Band Mask (RRC alpha=0.20, 5x oversampling):")
    bits = rng.integers(0, 2, size=78 * 4, dtype=np.int32)
    iq_deep = deep_fsk_modulate(bits)
    print(f"  Deep 100 Hz 16-FSK : PAPR={measure_papr_db(iq_deep):5.2f} dB")

    for name, clip in (
        ("pi/2-bpsk", None),
        ("pi/4-qpsk", 3.8),
        ("8psk", 4.2),
        ("16-apsk", 4.8),
        ("32-apsk", 5.2),
        ("64-apsk", 5.5),
    ):
        pts = apsk_constellation(name)
        idx = rng.integers(0, len(pts), size=SCFDE_DATA_SYMS * 20)
        syms = pts[idx]
        if name == "pi/2-bpsk":
            syms = syms * np.exp(1j * (np.pi / 2.0) * np.arange(len(syms)))
        elif name == "pi/4-qpsk":
            syms = syms * np.exp(1j * (np.pi / 4.0) * np.arange(len(syms)))
        stream = assemble_uw_scfde_blocks(syms.astype(np.complex64))
        iq_raw = pulse_shape(stream, sps=5)
        p_raw = measure_papr_db(iq_raw)
        if clip is not None:
            iq_c = soft_clip_papr(iq_raw, target_papr_db=clip)
            p_c = measure_papr_db(iq_c)
            imd = measure_oob_imd_dbc(iq_c)
            print(f"  UW-SC-FDE {name:<9}: raw={p_raw:4.2f} dB -> clipped={p_c:4.2f} dB (OOB IMD={imd:+5.1f} dBc)")
        else:
            imd = measure_oob_imd_dbc(iq_raw)
            print(f"  UW-SC-FDE {name:<9}: raw={p_raw:4.2f} dB (OOB IMD={imd:+5.1f} dBc)")


def run_live_snr_sweep(trials: int = 4) -> None:
    """Execute REAL end-to-end PHY + LDPC + IR-HARQ + Deep Floor Monte-Carlo SNR sweep."""
    t0 = time.time()
    print(f"\nLIVE END-TO-END MODEM SNR SWEEP ({trials} trials/point, real LDPC + sync + FDE + OSD-2)")
    print("=" * 108)
    print(
        f"{'Channel & Regime':<30} | {'SNR2500':>7} | {'MCS':>4} | {'Pass':>6} | "
        f"{'Avg TX':>6} | {'Net Raw bps':>11} | {'Est L4 (4x)':>11}"
    )
    print("-" * 108)

    # 1. Regime B: 100 Hz Deep Floor (-26 dB to -18 dB)
    for snr, mcs, slots in ((-26.0, -2, 4), (-24.0, -2, 4), (-22.0, -2, 2), (-20.0, -1, 1), (-18.0, -1, 1)):
        ok_cnt = 0
        tot_slots = 0
        ldpc = make_ldpc_for_mcs(mcs)
        pay_bytes = (ldpc.k_bits // 8) - 3
        msg = (b"HF-AI-DEEP-TEST-" * 2)[:pay_bytes]
        tag = "AWGN Deep 100Hz 32-FSK" if mcs == -2 else "AWGN Deep 100Hz 16-FSK"
        for tr in range(trials):
            def _ch(tx_iq, sl, _snr=snr, _tr=tr):
                return add_awgn_snr2500(tx_iq, snr_2500_db=_snr, rng=np.random.default_rng(10000 + _tr * 10 + sl))

            res = run_deep_floor_loopback(msg, mcs_id=mcs, channel_fn=_ch, max_slots=slots, osd_order=2)
            if res.ok and res.payload == msg:
                ok_cnt += 1
                tot_slots += res.slots_used
            else:
                tot_slots += slots
        avg_sl = tot_slots / trials
        raw_bps = (ok_cnt / trials) * (pay_bytes * 8.0) / (15.0 * avg_sl)
        print(
            f"{tag:<30} | {snr:>+5.1f}dB | {mcs:>4} | {ok_cnt:>2}/{trials:<3} | "
            f"{avg_sl:>5.2f}x | {raw_bps:>8.1f} bps | {raw_bps*4.0:>8.1f} bps"
        )

    # 2. Regime A: UW-SC-FDE across AWGN (-8 to +20 dB)
    scfde_awgn_points = [
        (-8.0, 0),
        (-3.0, 1),
        (0.0, 2),
        (5.0, 3),
        (10.0, 4),
        (15.0, 5),
        (20.0, 6),
    ]
    for snr, mcs in scfde_awgn_points:
        ok_cnt = 0
        tot_rv = 0
        ldpc = make_ldpc_for_mcs(mcs, blocks_per_codeword=19)
        pay_bytes = (ldpc.k_bits // 8) - 6
        msg = np.random.default_rng(mcs + 100).bytes(pay_bytes)
        clip = 4.8 if mcs >= 4 else None
        for tr in range(trials):
            def _ch(tx_iq, rv, _snr=snr, _tr=tr):
                return add_awgn_snr2500(tx_iq, snr_2500_db=_snr, rng=np.random.default_rng(20000 + _tr * 10 + rv))

            res = run_scfde_ir_harq_loopback(
                msg, mcs_id=mcs, channel_fn=_ch, blocks_per_codeword=19, max_rvs=3, clip_papr_db=clip
            )
            if res.ok and res.payload == msg:
                ok_cnt += 1
            tot_rv += res.rv_used
        avg_rv = tot_rv / trials
        # 19 blocks = 0.95 s RF; 5 subframes in a 5.55 s ARQ cycle -> 1.11 s amortized per subframe
        raw_bps = (ok_cnt / trials) * (pay_bytes * 8.0) / (1.11 * avg_rv)
        print(
            f"{'AWGN UW-SC-FDE 2400Hz':<30} | {snr:>+5.1f}dB | {mcs:>4} | {ok_cnt:>2}/{trials:<3} | "
            f"{avg_rv:>5.2f}x | {raw_bps:>8.0f} bps | {raw_bps*4.0:>8.0f} bps"
        )

    # 3. Realistic Watterson Moderate + SSB + CFO + SFO + QRN/CW QRM scenarios (with A/B ablations!)
    hf_scenarios = [
        ("Watterson Good+SSB+SFO50", "good", True, 20.0, 50.0, 5.0, 2, False, False, True, True),
        ("Watterson Mod+SSB+SFO100", "moderate", True, 35.0, 100.0, 8.0, 2, False, False, True, True),
        ("Watterson Mod+SSB (MCS3)", "moderate", True, -25.0, -50.0, 12.0, 3, False, False, True, True),
        ("Watterson Poor (2ms/1Hz)", "poor", True, 15.0, 50.0, 10.0, 2, False, False, True, True),
        ("QRN +28dB (Cauchy OFF)", "awgn", False, 10.0, 0.0, 4.0, 2, True, False, False, True),
        ("QRN +28dB (Cauchy ON)", "awgn", False, 10.0, 0.0, 4.0, 2, True, False, True, True),
        ("CW QRM -10dB (Whiten OFF)", "awgn", False, 10.0, 0.0, 6.0, 2, False, True, True, False),
        ("CW QRM -10dB (Whiten ON)", "awgn", False, 10.0, 0.0, 6.0, 2, False, True, True, True),
    ]
    print("-" * 108)
    for label, prof, ssb, cfo, sfo, snr, mcs, qrn, cw, c_on, w_on in hf_scenarios:
        ok_cnt = 0
        tot_rv = 0
        ldpc = make_ldpc_for_mcs(mcs, blocks_per_codeword=19)
        pay_bytes = (ldpc.k_bits // 8) - 6
        msg = np.random.default_rng(700 + mcs).bytes(pay_bytes)
        for tr in range(trials):
            def _ch(tx_iq, rv, _prof=prof, _ssb=ssb, _cfo=cfo, _sfo=sfo, _snr=snr, _qrn=qrn, _cw=cw, _tr=tr):
                g = np.random.default_rng(30000 + _tr * 13 + rv)
                faded = apply_hf_channel(tx_iq, profile=_prof, ssb_filter=_ssb, cfo_hz=_cfo, sfo_ppm=_sfo, rng=g)
                noisy, nvar = add_awgn_snr2500(faded, snr_2500_db=_snr, rng=g)
                if _qrn:
                    noisy = add_middleton_qrn(noisy, impulse_prob=0.008, impulse_ratio_db=28.0, burst_len=4, rng=g)
                if _cw:
                    noisy = add_cw_qrm(noisy, offset_hz=-420.0, sir_db=-10.0, duty_cycle=0.85, rng=g)
                return noisy, nvar

            res = run_scfde_ir_harq_loopback(
                msg,
                mcs_id=mcs,
                channel_fn=_ch,
                blocks_per_codeword=19,
                max_rvs=3,
                enable_cauchy_blanker=c_on,
                enable_noise_whitening=w_on,
            )
            if res.ok and res.payload == msg:
                ok_cnt += 1
            tot_rv += res.rv_used
        avg_rv = tot_rv / trials
        raw_bps = (ok_cnt / trials) * (pay_bytes * 8.0) / (1.11 * avg_rv)
        print(
            f"{label:<30} | {snr:>+5.1f}dB | {mcs:>4} | {ok_cnt:>2}/{trials:<3} | "
            f"{avg_rv:>5.2f}x | {raw_bps:>8.0f} bps | {raw_bps*4.0:>8.0f} bps"
        )

    print("=" * 108)
    print(f"Sweep completed in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="hf-ai-modem v0.2 PHY benchmark & live SNR sweep")
    parser.add_argument("--table", action="store_true", help="Print unified MCS table & TX PAPR/IMD")
    parser.add_argument("--sweep", action="store_true", help="Run live end-to-end Monte-Carlo SNR sweep")
    parser.add_argument("--trials", type=int, default=4, help="Trials per SNR point in --sweep")
    args = parser.parse_args()
    if args.table or not args.sweep:
        print_capacity_table()
        measure_waveforms()
    if args.sweep:
        run_live_snr_sweep(trials=args.trials)


if __name__ == "__main__":
    main()
