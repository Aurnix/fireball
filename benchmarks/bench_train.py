"""Compare separate connections, a shared connection, and a packed packet train.

    python benchmarks/bench_train.py --snr 20 --count 5 --size 938

Messages are independent seeded raw binary packets with WX2-like sizes.
Every message must match byte-for-byte in order, with no extra messages
and an acknowledged disconnect. No radio, audio device or L4 model is used.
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

from hf_ai_modem.cli import build_parser, run_session


def measure(messages: list[bytes], *, snr: float, seed: int,
            separate: bool, burst: int, fast_control: bool) -> dict:
    """Measure delivery of the same ordered byte sequence under one policy."""
    config = build_parser().parse_args(["loopback", "--no-l4", "--snr", str(snr), "--burst", str(burst)])
    config.fast_control = fast_control
    batches = [[m] for m in messages] if separate else [messages]
    start = time.perf_counter()
    sessions = []
    for index, batch in enumerate(batches):
        config.seed = seed + index
        sessions.append(run_session(config, batch))
    wall = time.perf_counter() - start
    totals = {k: sum(s[k] for s in sessions) for k in (
        "app_bytes", "wire_bytes", "bursts", "fast_controls", "data_s", "control_s", "turnaround_s", "seconds",
    )}
    return {
        "pass": True,
        "snr_db": snr,
        "seed": seed,
        "messages": len(messages),
        "sessions": len(sessions),
        "burst": burst,
        "fast_control": fast_control,
        "wall_s": wall,
        "session_bps": 8 * totals["app_bytes"] / totals["seconds"],
        "mcs": [s["mcs"] for s in sessions],
        **totals,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snr", type=float, default=20)
    parser.add_argument("--count", type=int, default=5, help="Number of distinct messages")
    parser.add_argument("--size", type=int, default=938, help="Bytes per message")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--burst", type=int, choices=range(2, 6), default=5, help="Packed subframes per burst")
    parser.add_argument("--standard", action="store_true", help="Disable fast control in all sessions")
    parser.add_argument("--json", action="store_true", help="Print one JSON record per policy")
    args = parser.parse_args(argv)
    if args.count < 2 or args.size < 1 or args.seed < 0 or not math.isfinite(args.snr):
        parser.error("Use at least two nonempty packets, a nonnegative seed and finite SNR")
    rng = np.random.default_rng(args.seed)
    messages = [rng.bytes(args.size) for _ in range(args.count)]
    if not args.json:
        print(f"AWGN {args.snr:+g} dB | 2.4 kHz | {args.count} x {args.size} B raw | "
              f"fast control {'off' if args.standard else 'requested'}")
        print("Policy    Calls  SF Bursts  Data s  Ctrl s  Turn s   Air s   Wall s  Net bps   Air saved")
    baseline = None
    for policy, separate, sf in [("separate", True, 1), ("shared", False, 1), ("packed", False, args.burst)]:
        try:
            result = measure(messages, snr=args.snr, seed=args.seed, separate=separate,
                             burst=sf, fast_control=not args.standard)
        except (RuntimeError, ValueError, OverflowError, OSError) as exc:
            print(f"{policy} failed: {exc}", file=sys.stderr)
            return 1
        baseline = baseline or result["seconds"]
        savings = 100 * (1 - result["seconds"] / baseline)
        if args.json:
            print(json.dumps({"policy": policy, "saved_pct": savings, **result}, allow_nan=False), flush=True)
        else:
            print(f"{policy:8s} {result['sessions']:6d} {sf:3d} {result['bursts']:6d} "
                  f"{result['data_s']:7.2f} {result['control_s']:7.2f} {result['turnaround_s']:7.2f} "
                  f"{result['seconds']:7.2f} {result['wall_s']:8.2f} {result['session_bps']:8.1f} "
                  f"{savings:10.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
