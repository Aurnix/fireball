"""Unified v0.2 PHY link-budget table & live TX PAPR verification harness."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hf_ai_modem.constants import MCS_TABLE, Regime
from hf_ai_modem.l2_phy.deep_floor import deep_fsk_modulate
from hf_ai_modem.l2_phy.sc_fde_tx import (
    apsk_constellation,
    assemble_uw_scfde_blocks,
    measure_papr_db,
    pulse_shape,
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
    print("\nMeasured TX PAPR (RRC alpha=0.20, 5x oversampling for UW-SC-FDE; 16-FSK for Deep Floor):")
    bits = rng.integers(0, 2, size=78 * 4, dtype=np.int32)
    iq_deep = deep_fsk_modulate(bits)
    print(f"  Deep 100 Hz 16-FSK : {measure_papr_db(iq_deep):5.2f} dB")

    for name in ("pi/2-bpsk", "pi/4-qpsk", "8psk", "16-apsk", "32-apsk", "64-apsk"):
        pts = apsk_constellation(name)
        idx = rng.integers(0, len(pts), size=88 * 20)
        syms = pts[idx]
        if name == "pi/2-bpsk":
            syms = syms * np.exp(1j * (np.pi / 2.0) * np.arange(len(syms)))
        elif name == "pi/4-qpsk":
            syms = syms * np.exp(1j * (np.pi / 4.0) * np.arange(len(syms)))
        stream = assemble_uw_scfde_blocks(syms.astype(np.complex64))
        iq = pulse_shape(stream, sps=5)
        print(f"  UW-SC-FDE {name:<9}: {measure_papr_db(iq):5.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description="hf-ai-modem v0.2 PHY benchmark & capacity table")
    parser.add_argument("--table", action="store_true", help="Print unified MCS table and TX PAPR")
    args = parser.parse_args()
    print_capacity_table()
    if args.table or True:
        measure_waveforms()


if __name__ == "__main__":
    main()
