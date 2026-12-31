"""Report every direct packet trial, including missing receipts, over mild fading.

    python benchmarks/bench_packet_fading.py --seeds 5

The AWGN reference uses the same payload and noise seed as the fading tests.
The good Watterson profile is applied to each transmission and its receipt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hf_ai_modem.cli import build_parser, run_loopback


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    options = parser.parse_args()
    if options.seeds < 1:
        parser.error("Supply a positive seed count")
    for seed in range(options.seeds):
        payload = np.random.default_rng(seed).bytes(938)
        for channel, mcs, retry in (("awgn", 10, None), ("good", 10, None),
                                    ("good", 6, None), ("good", 10, 6)):
            args = build_parser().parse_args([
                "loopback", "--packet", "--no-l4", "--snr", "20", "--seed", str(seed),
                "--fixed-mcs", str(mcs), "--channel", channel,
            ])
            args.retry_mcs = retry
            result = dict(seed=seed, channel=channel, snr_db=20, fixed_mcs=mcs,
                          retry_mcs=retry, app_bytes=len(payload))
            start = time.perf_counter()
            try:
                result.update(run_loopback(args, payload))
            except RuntimeError as exc:
                if "Packet was not acknowledged" not in str(exc):
                    raise
                result.update({"pass": False, "error": str(exc)})
            result["wall_s"] = time.perf_counter() - start
            print(json.dumps(result, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
