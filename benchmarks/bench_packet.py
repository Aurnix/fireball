"""Compare fast connected transfers and acknowledged direct packets on AWGN.

    python benchmarks/bench_packet.py --seed 42 --json

Pairs use the same raw bytes, channel seed, MCS and minimum number of slots.
Air time sums waveforms and modeled turns. It excludes timeout waits. Wall
time includes computation and any timeout waits on this offline machine.
No soundcard, transceiver or L4 model is involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hf_ai_modem.arq.packet import packet_capacity
from hf_ai_modem.cli import build_parser, run_loopback


def paired_trials(snr: int, mcs: int, size: int, seed: int):
    payload = np.random.default_rng(seed).bytes(size)
    capacity = packet_capacity(mcs)
    slots = (size + capacity - 1) // capacity
    args = build_parser().parse_args([
        "loopback", "--fast-control", "--no-l4", "--snr", str(snr), "--fixed-mcs", str(mcs),
        "--burst", str(slots), "--seed", str(seed),
    ])
    baseline = None
    for direct in (False, True):
        args.packet = direct
        row = {
            "seed": seed, "snr_db": snr, "fixed_mcs": mcs, "app_bytes": size,
            "packet_mode": direct, "burst": slots,
        }
        start = time.perf_counter()
        try:
            result = run_loopback(args, payload)
            if set(result["mcs"]) != {mcs} or result["burst"] != slots or not result["fast_controls"]:
                raise RuntimeError("Benchmark settings did not match the requested fast transfer")
            row.update(result)
            if not direct:
                baseline = result["seconds"]
            elif baseline is not None:
                row["air_saved_pct"] = 100 * (1 - result["seconds"] / baseline)
        except (RuntimeError, ValueError, OverflowError, OSError) as exc:
            row.update({"pass": False, "error": str(exc)})
        row["wall_s"] = time.perf_counter() - start
        yield row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Emit one JSON record per trial")
    options = parser.parse_args(argv)
    if options.seed < 0:
        parser.error("Use a nonnegative seed")
    failed = False
    if not options.json:
        print("2.4 kHz AWGN | simulated air excludes timeout waits | wall includes processing and waits")
        print(" dB MCS Bytes SF Mode       Bursts Data s Ctrl s Turn s  Air s Wall s Air bps Air saved")
    for snr, mcs in [(5, 4), (10, 6), (15, 7), (20, 9), (20, 10)]:
        for size in (190, 938):
            for row in paired_trials(snr, mcs, size, options.seed):
                failed |= not row["pass"]
                if options.json:
                    print(json.dumps(row, allow_nan=False), flush=True)
                    continue
                mode = "packet" if row["packet_mode"] else "connected"
                label = f"{snr:+3d} {mcs:3d} {size:5d} {row['burst']:2d} {mode:10s}"
                if not row["pass"]:
                    print(f"{label} FAIL after {row['wall_s']:.2f} s wall: {row['error']}", flush=True)
                    continue
                saved = f"{row['air_saved_pct']:.1f}%" if "air_saved_pct" in row else "-"
                print(
                    f"{label} {row['bursts']:6d} {row['data_s']:6.3f} {row['control_s']:6.3f} "
                    f"{row['turnaround_s']:6.3f} {row['seconds']:6.3f} {row['wall_s']:6.3f} "
                    f"{row['raw_bps']:7.1f} {saved:>9s}", flush=True,
                )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
