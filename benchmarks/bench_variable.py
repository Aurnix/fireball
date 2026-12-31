"""Compare complete direct packet exchanges with full and shortened slots.

    python benchmarks/bench_variable.py --json
    python benchmarks/bench_variable.py --case 20:10:190 --case 10:6:190 --seed 0 --repeat 20
    python benchmarks/bench_variable.py --case 20:10:190 --channel good --retry-mcs 6 --seed 0 --repeat 5

Each pair uses the same bytes, channel seed, token and initial rate. Air
time includes all waveforms, replies and modeled turns. Only wall time
includes receipt waits. The third attempt always uses full slots.
packet_saved_s compares the actual attempts with full slots at those same
rates. air_saved_pct compares the paired runs, which may need different
numbers of attempts. Failures report elapsed wall time and no goodput.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hf_ai_modem.arq.packet import packet_capacity
from hf_ai_modem.cli import build_parser, run_loopback


DEFAULT_CASES = [
    (5, 4, 190), (15, 7, 190),
    *((10, 6, n) for n in (50, 190, 938, 988, 2100)),
    *((20, 10, n) for n in (50, 190, 938, 988, 4935)),
]


def parse_case(value: str) -> tuple[float, int, int]:
    try:
        db, rate, size = value.split(":")
        snr, mcs, n = float(db), int(rate), int(size)
        if math.isfinite(snr) and 3 <= mcs <= 10 and 0 < n <= 5 * packet_capacity(mcs):
            return snr, mcs, n
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use DB:MCS:BYTES for MCS 3..10 and a payload that fits 1..5 slots")


def paired_trials(case: tuple[float, int, int], seed: int, channel: str, retry: int | None):
    snr, mcs, size = case
    payload = np.random.default_rng(seed).bytes(size)
    args = build_parser().parse_args([
        "loopback", "--packet", "--no-l4", "--snr", str(snr), "--fixed-mcs", str(mcs),
        "--seed", str(seed), "--channel", channel,
    ])
    args.retry_mcs = retry
    baseline = None
    for variable in (False, True):
        args.variable_burst = variable
        row = {
            "seed": seed, "channel": channel, "snr_db": snr, "fixed_mcs": mcs,
            "app_bytes": size, "retry_mcs": retry, "variable_burst": variable,
        }
        start = time.perf_counter()
        try:
            row.update(run_loopback(args, payload))
            if not variable:
                baseline = row["seconds"]
            elif baseline is not None:
                row["air_saved_pct"] = 100 * (1 - row["seconds"] / baseline)
        except (RuntimeError, ValueError, OverflowError, OSError) as exc:
            row.update({"pass": False, "error": str(exc)})
        row["wall_s"] = time.perf_counter() - start
        yield row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", action="append", type=parse_case, metavar="DB:MCS:BYTES",
                        help="Repeat for multiple cases instead of the default matrix")
    parser.add_argument("--channel", choices=("awgn", "good", "moderate", "poor"), default="awgn")
    parser.add_argument("--retry-mcs", type=int, choices=range(3, 10))
    parser.add_argument("--seed", type=int, default=42, help="First seed")
    parser.add_argument("--repeat", type=int, default=1, help="Consecutive seeds per case")
    parser.add_argument("--json", action="store_true", help="Emit one JSON record per exchange")
    options = parser.parse_args(argv)
    if options.seed < 0 or options.repeat < 1:
        parser.error("Use a nonnegative seed and positive repeat count")
    cases = options.case or DEFAULT_CASES
    retry = options.retry_mcs
    if retry is not None and any(retry >= mcs or size > 5 * packet_capacity(retry) for _, mcs, size in cases):
        parser.error("Choose a lower retry MCS that fits every payload in at most five slots")
    if not options.json:
        print(f"2.4 kHz {options.channel} | simulated airtime excludes waits | wall includes waits and processing")
        print(" Seed   dB Bytes Mode      Wall s  Air s Air bps Air saved   Attempts (MCS/blocks)")
    failed = False
    for seed in range(options.seed, options.seed + options.repeat):
        for case in cases:
            for row in paired_trials(case, seed, options.channel, retry):
                failed |= not row["pass"]
                if options.json:
                    print(json.dumps(row, allow_nan=False), flush=True)
                    continue
                mode = "variable" if row["variable_burst"] else "full"
                label = f"{seed:5d} {case[0]:+4g} {case[2]:5d} {mode:8s} {row['wall_s']:7.3f}"
                if not row["pass"]:
                    print(f"{label} FAIL at initial MCS {case[1]}: {row['error']}", flush=True)
                    continue
                path = " ".join(f"{m}/{n}" for m, n in zip(row["mcs"], row["packet_block_history"]))
                saved = f"{row['air_saved_pct']:.1f}%" if "air_saved_pct" in row else "-"
                print(f"{label} {row['seconds']:6.3f} {row['raw_bps']:7.1f} {saved:>9s}   {path}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
