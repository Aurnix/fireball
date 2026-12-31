"""Compare variable packet bursts with separate and combined headers.

    python benchmarks/bench_combined.py --json
    python benchmarks/bench_combined.py --case 20:10:190 --case 10:6:938 --seed 0 --repeat 20
    python benchmarks/bench_combined.py --case 20:10:190 --channel good --retry-mcs 6 --seed 0 --repeat 5
    python benchmarks/bench_combined.py --compare-receipts --turnaround-ms 350 --case 20:10:190

Both modes send the same bytes with the same channel seed and packet token.
packet_header_saved_s measures only the combined headers on actual attempts.
packet_saved_s counts shortened data blocks. air_saved_pct compares complete
verified exchanges, including any extra attempts or full-length fallback.
Wall time includes timeout waits. Simulated airtime excludes them.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

if __package__:
    from .bench_variable import DEFAULT_CASES, parse_case
else:
    from bench_variable import DEFAULT_CASES, parse_case

from hf_ai_modem.arq.packet import packet_capacity
from hf_ai_modem.cli import build_parser, run_loopback


def paired_trials(case: tuple[float, int, int], seed: int, channel: str, retry: int | None,
                  *, compare_receipts: bool = False, turnaround_ms: int | None = None):
    snr, mcs, size = case
    payload = np.random.default_rng(seed).bytes(size)
    args = build_parser().parse_args([
        "loopback", "--packet", "--variable-burst", "--no-l4", "--snr", str(snr),
        "--fixed-mcs", str(mcs), "--seed", str(seed), "--channel", channel,
    ])
    args.retry_mcs = retry
    args.turnaround_ms = turnaround_ms
    baseline = None
    for variant in (False, True):
        args.combined_burst = compare_receipts or variant
        args.compact_receipt = compare_receipts and variant
        row = {
            "seed": seed, "channel": channel, "snr_db": snr, "fixed_mcs": mcs,
            "app_bytes": size, "retry_mcs": retry, "variable_burst": True, "combined_burst": args.combined_burst,
            "compact_receipt": args.compact_receipt, "turnaround_ms": turnaround_ms,
        }
        start = time.perf_counter()
        try:
            row.update(run_loopback(args, payload))
            if not variant:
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
    parser.add_argument("--compare-receipts", action="store_true",
                        help="Use combined headers for both trials and vary only the receipt format")
    parser.add_argument("--turnaround-ms", type=int, help="Simulated total switching time per exchange")
    parser.add_argument("--seed", type=int, default=42, help="First seed")
    parser.add_argument("--repeat", type=int, default=1, help="Consecutive seeds per case")
    parser.add_argument("--json", action="store_true", help="Emit one JSON record per exchange")
    options = parser.parse_args(argv)
    if options.turnaround_ms is not None and not 0 <= options.turnaround_ms <= 5000:
        parser.error("Modeled turnaround must be between 0 and 5000 ms")
    if options.seed < 0 or options.repeat < 1:
        parser.error("Use a nonnegative seed and positive repeat count")
    cases = options.case or DEFAULT_CASES
    retry = options.retry_mcs
    if retry is not None and any(retry >= mcs or size > 5 * packet_capacity(retry) for _, mcs, size in cases):
        parser.error("Choose a lower retry MCS that fits every payload in at most five slots")
    if not options.json:
        print(f"2.4 kHz {options.channel} | variable payloads | only wall time includes timeout waits")
        print(" Seed   dB Bytes Mode      Tries Data s Ctrl s Turn s  Air s Wall s Air bps Air saved  MCS/blocks")
    failed = False
    for seed in range(options.seed, options.seed + options.repeat):
        for case in cases:
            for row in paired_trials(case, seed, options.channel, retry,
                                     compare_receipts=options.compare_receipts, turnaround_ms=options.turnaround_ms):
                failed |= not row["pass"]
                if options.json:
                    print(json.dumps(row, allow_nan=False), flush=True)
                    continue
                mode = "compact" if row["compact_receipt"] else "combined" if row["combined_burst"] else "separate"
                label = f"{seed:5d} {case[0]:+4g} {case[2]:5d} {mode:8s}"
                if not row["pass"]:
                    print(f"{label} FAIL MCS {case[1]} after {row['wall_s']:.2f} s wall: {row['error']}", flush=True)
                    continue
                path = " ".join(f"{m}/{n}" for m, n in zip(row["mcs"], row["packet_block_history"]))
                saved = f"{row['air_saved_pct']:.1f}%" if "air_saved_pct" in row else "-"
                print(
                    f"{label} {row['packet_attempts']:6d} {row['data_s']:6.3f} {row['control_s']:6.3f} "
                    f"{row['turnaround_s']:6.3f} {row['seconds']:6.3f} {row['wall_s']:6.3f} "
                    f"{row['raw_bps']:7.1f} {saved:>9s}  {path}", flush=True,
                )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
