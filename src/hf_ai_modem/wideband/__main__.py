"""Command-line benchmark for the simulated wideband packet modem."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np

from .benchmark import MAX_ROWS, SCHEMA, benchmark, loopback
from .modem import MAX_PAYLOAD, MODES, PROFILES


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _snrs(value: str) -> tuple[float, ...]:
    if ":" not in value:
        return tuple(float(s) for s in value.split(","))
    try:
        start, end, step = (int(x) for x in value.split(":"))
    except ValueError as exc:
        raise ValueError("Expected comma-separated SNR values or start:end:step") from exc
    if not -60 <= start <= end <= 80 or step < 1:
        raise ValueError("Expected an increasing integer SNR range in -60..80")
    return tuple(range(start, end + 1, step))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _Parser(description="Offline wideband CP-OFDM packet trials using complex IQ")
    parser.add_argument("--profile", help="all or comma-separated " + ",".join(PROFILES))
    parser.add_argument("--snr", help=f"Comma-separated dB or start:end:step, max {MAX_ROWS} rows")
    parser.add_argument("--mode", choices=["auto", *MODES], default="auto")
    parser.add_argument("--channel", choices=["awgn", "multipath"], default="awgn")
    parser.add_argument("--cfo-hz", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--payload-bytes", type=int, default=8192)
    source.add_argument("--file", type=Path)
    source.add_argument("--stdin", action="store_true", help="One binary transfer with base64 JSON output")
    parser.add_argument("--sender", default="W1AW")
    parser.add_argument("--peer", default="K6PGV")
    parser.add_argument("--json", action="store_true")
    try:
        # argparse otherwise treats a list starting with a negative SNR as an option.
        if "--snr" in args:
            i = args.index("--snr")
            if i + 1 < len(args) and args[i + 1].startswith("-") and not args[i + 1].startswith("--"):
                args[i : i + 2] = ["--snr=" + args[i + 1]]
        options = parser.parse_args(args)
        profile = options.profile if options.profile is not None else ("1m" if options.stdin else "all")
        profiles = tuple(PROFILES) if profile == "all" else tuple(profile.split(","))
        snr = options.snr if options.snr is not None else ("20" if options.stdin else "10,20,30")
        snrs = _snrs(snr)
        if options.stdin:
            if len(profiles) != 1 or len(snrs) != 1:
                raise ValueError("--stdin requires one profile and one SNR")
            data = sys.stdin.buffer.read(MAX_PAYLOAD + 1)
            received, stats = loopback(
                data, options.sender, options.peer, profile=profiles[0], snr_db=snrs[0],
                channel=options.channel, seed=options.seed, mode=options.mode, cfo_hz=options.cfo_hz,
            )
            print(json.dumps({"stats": stats, "received": base64.b64encode(received).decode("ascii")},
                             allow_nan=False, separators=(",", ":")))
            return 0
        if options.file is not None:
            if not options.file.is_file():
                raise ValueError("Expected a regular input file")
            with options.file.open("rb") as stream:
                payload = stream.read(MAX_PAYLOAD + 1)
        else:
            if not 1 <= options.payload_bytes <= MAX_PAYLOAD:
                raise ValueError(f"Expected 1..{MAX_PAYLOAD} payload bytes")
            if not 0 <= options.seed <= 0xFFFFFFFF:
                raise ValueError("Choose a 32-bit unsigned seed")
            payload = np.random.Generator(np.random.PCG64(options.seed)).bytes(options.payload_bytes)
        result = benchmark(
            payload, profiles=profiles, snrs=snrs, mode=options.mode,
            channel=options.channel, cfo_hz=options.cfo_hz, seed=options.seed,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if "--json" in args or "--stdin" in args:
            print(json.dumps({"schema": SCHEMA, "error": str(exc)[:250], "rows": []}))
        else:
            print(str(exc), file=sys.stderr)
        return 2
    if options.json:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    else:
        print("Profile   SNR dB     Mode   Verified bps       B/s   Overhead   Result")
        for row in result["rows"]:
            print(f"{row['profile']:>7} {row['snr_db']:>8g} {row['modulation']:>8}"
                  f" {row['net_bps']:>14,.0f} {row['bytes_per_second']:>9,.0f}"
                  f" {row['overhead_pct']:>9.1f}%   {row['error'] or 'verified'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
