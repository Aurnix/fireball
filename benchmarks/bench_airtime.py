"""Compare standard and fast control with identical seeded binary payloads.

Run from the Fireball root:
    python benchmarks/bench_airtime.py --jsonl trials.jsonl
    python benchmarks/bench_airtime.py --case 10:938:3 --case 20:24576:5

All times are simulated airtime, including setup and teardown. Data bps
counts the delivered wire bits over the duration of the data bursts alone.
Session bps divides those same bits by the duration of the entire exchange.
This uses the software 48 kHz passband channel and no audio or radio devices.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hf_ai_modem.cli import build_parser, run_loopback


DEFAULT_CASES = (
    (10, 938, 1),
    (10, 938, 3),
    (20, 938, 1),
    (20, 938, 3),
    (20, 4096, 5),
    (20, 24576, 5),
    (21, 24576, 5),
)


def parse_case(text: str) -> tuple[float, int, int]:
    try:
        db, size, burst = text.split(":")
        case = float(db), int(size), int(burst)
        if math.isfinite(case[0]) and case[1] > 0 and 1 <= case[2] <= 5:
            return case
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use SNR:BYTES:BURST with positive bytes and 1 to 5 subframes")


def paired_trials(case: tuple[float, int, int], seed: int):
    db, size, burst = case
    # Identical bytes across control modes, SNR and burst choices for the same seed.
    payload = np.random.default_rng(seed).bytes(size)
    args = build_parser().parse_args([
        "loopback", "--no-l4", "--snr", str(db), "--burst", str(burst), "--seed", str(seed)
    ])
    for fast in (False, True):
        args.fast_control = fast
        try:
            result = run_loopback(args, payload)
        except (RuntimeError, ValueError, OverflowError, OSError) as exc:
            result = {
                "pass": False, "error": str(exc), "snr_db": db, "app_bytes": size,
                "burst": burst, "fast_control": fast,
            }
        yield {"seed": seed, **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", action="append", type=parse_case, metavar="SNR:BYTES:BURST",
                        help="Repeat to choose specific trials instead of the default matrix")
    parser.add_argument("--seed", type=int, default=42, help="Seed for both payload and AWGN channel")
    parser.add_argument("--jsonl", type=Path, help="Write one machine-readable row per trial")
    options = parser.parse_args(argv)
    if options.seed < 0:
        parser.error("The seed must be nonnegative")
    failed = False
    print("2.4 kHz AWGN | raw bytes | simulated airtime (s) | fast count includes both directions")
    print("  dB   Bytes SF Mode  Fast   Data   Ctrl  Turns   Total    OH%  Data bps Session bps   Gain  MCS")
    with options.jsonl.open("w", encoding="utf-8") if options.jsonl else nullcontext() as out:
        for case in options.case or DEFAULT_CASES:
            db, size, burst = case
            baseline = None
            for row in paired_trials(case, options.seed):
                if out:
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                mode = "fast" if row["fast_control"] else "std"
                label = f"{db:+4g} {size:7d} {burst:2d} {mode:4s}"
                if not row["pass"]:
                    failed = True
                    print(f"{label}  FAIL {row['error']}", flush=True)
                    continue
                data_rate = 8 * row["wire_bytes"] / row["data_s"]
                overhead = 100 * (1 - row["data_s"] / row["seconds"])
                gain = f"{100 * (row['raw_bps'] / baseline - 1):+.1f}%" if baseline else "-"
                print(
                    f"{label} {row['fast_controls']:5d} {row['data_s']:6.2f} {row['control_s']:6.2f} "
                    f"{row['turnaround_s']:6.2f} {row['seconds']:7.2f} {overhead:6.1f} {data_rate:9.1f} "
                    f"{row['raw_bps']:11.1f} {gain:>7s}  {row['mcs']}", flush=True,
                )
                baseline = row["raw_bps"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
