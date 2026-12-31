"""Paired noise-seed study of confirmed Network delivery. No radio or live profiles.

    python benchmarks/network_sweep.py --output network-sweep --trials 16
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zlib

# Configure the process before NumPy/SciPy load their native libraries.
_THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    for _name in _THREADS:
        os.environ[_name] = "1"

if __package__:
    from . import bench_network as bench
else:
    import bench_network as bench

from hf_ai_modem.network import radio, wide


def settings():
    for snr in (5, 10, 15, 20):
        yield "hf", "awgn", snr
    for channel in ("awgn", "multipath"):
        for snr in (10, 20, 30):
            for profile in ("1m", "2m"):
                yield profile, channel, snr


def seeds(index: int) -> tuple[int, int]:
    """Keep the Direct token in the low 16 bits fixed for all trials."""
    if type(index) is not int or not 0 <= index < 32768:
        raise ValueError("Expected a trial index in 0..32767")
    forward = 42 + (index << 16)
    return forward, forward + (1 << 31)


def _direct(raw, sender, peer, snr, seed, row, leg):
    # radio.loopback raises on an unconfirmed packet before returning stats.
    # Observe the native attempt counter, including exhausted retries, without
    # altering the transmitter, receiver, packet bytes or channel simulation.
    send = radio.FireballDaemon.send_packet

    def observe(daemon, *args, **kwargs):
        ok = send(daemon, *args, **kwargs)
        row[leg + "_attempts"] += daemon.metrics.packet_attempts
        return ok

    with patch.object(radio.FireballDaemon, "send_packet", observe):
        return radio.loopback(raw, sender, peer, snr_db=snr, turnaround_ms=550, seed=seed)


def trial(profile: str, channel: str, snr: int, index: int) -> dict:
    forward, reverse = seeds(index)
    hf = profile == "hf"
    row = dict(scope="network", workload="dm12" if hf else "random8k", mode="batch" if hf else "individual",
               profile=profile, channel=channel, snr_db=snr, turnaround_ms=550 if hf else None,
               trial=index, forward_seed=forward, return_seed=reverse, forward_attempts=0, return_attempts=0,
               failed_leg="")
    legs = []

    def transfer(raw, sender, peer):
        leg = "forward" if sender == bench.SOURCE else "return"
        row["failed_leg"] = leg
        # These fixed workloads each fit exactly one packet per direction.
        bench._verify(leg not in legs, "Unexpected extra transfer")
        legs.append(leg)
        row[leg + "_sha256"] = hashlib.sha256(raw).hexdigest()
        seed = row[leg + "_seed"]
        if hf:
            recovered, stats = _direct(raw, sender, peer, snr, seed, row, leg)
        else:
            row[leg + "_attempts"] = 1
            recovered, stats = wide.loopback(raw, sender, peer, profile=profile,
                                             snr_db=snr, channel=channel, seed=seed)
        bench._verify(recovered == raw and stats["verified"] is True and len(raw) == stats["wire_bytes"],
                      "Recovered bytes do not match the input")
        bench._verify(stats["chunks"] == 1 and stats["attempts"] == row[leg + "_attempts"] >= 1 and
                      math.isfinite(stats["seconds"]) and stats["seconds"] > 0, "Invalid transfer accounting")
        row["failed_leg"] = ""
        return recovered, stats

    try:
        with TemporaryDirectory(prefix="fb-sweep-") as folder:
            result = bench._network(Path(folder), row, transfer)
        bench._verify(legs == ["forward", "return"], "Missing direction")
        return result
    except (RuntimeError, ValueError, OSError) as exc:
        attempts = row["forward_attempts"] + row["return_attempts"]
        chunks = sum(row[leg + "_attempts"] > 0 for leg in legs)
        return dict(row, verified=False, failed_leg=row["failed_leg"] or "network",
                    error=str(exc), attempts=attempts, chunks=chunks, retries=attempts - chunks)


def summarize(rows):
    """All trials contribute to completion and retry counts. Only verified rows have rates."""
    passed = [row for row in rows if row["verified"]]
    result = {k: rows[0][k] for k in ("profile", "channel", "snr_db", "workload", "payload_bytes")}
    result.update(trials=len(rows), verified=len(passed), failed=len(rows) - len(passed),
                  first_try=sum(r["retries"] == 0 for r in passed),
                  retries=sum(r["retries"] for r in rows),
                  failed_forward=sum(r["failed_leg"] == "forward" for r in rows),
                  failed_return=sum(r["failed_leg"] == "return" for r in rows))
    if passed:
        result.update(mcs=passed[0]["mcs"], median_seconds=median(r["seconds"] for r in passed),
                      median_payload_bps=median(r["payload_bps"] for r in passed),
                      median_payload_kB_s=median(r["payload_kB_s"] for r in passed),
                      min_payload_bps=min(r["payload_bps"] for r in passed),
                      max_payload_bps=max(r["payload_bps"] for r in passed))
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=16)
    args = parser.parse_args(argv)
    if not 1 <= args.trials <= 32768:
        parser.error("Use 1..32768 trials per point")
    args.output.mkdir(parents=True, exist_ok=True)
    summary, rows = [], []
    for setting in settings():
        group = []
        for index in range(args.trials):
            row = trial(*setting, index)
            if not row["verified"] or row["retries"]:
                print(*setting, index, row["error"] or "verified", "retries", row["retries"], flush=True)
            group.append(row)
        summary.append(summarize(group))
        rows.extend(group)
        print(*setting, summary[-1]["verified"], "/", len(group), "verified", flush=True)
    result = dict(schema="fireball.bench.sweep.v1", clock=bench.CLOCK, trials_per_point=args.trials,
                  versions=dict(python=platform.python_version(), numpy=bench.np.__version__,
                                scipy=bench.scipy.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION),
                  threads={k: os.environ.get(k) for k in _THREADS},
                  assumptions=[
                      "Temporary stores and simulated loopback only. No radio or user data.",
                      "Paired seeds across settings. Separate seeds for forward data and return receipts.",
                      "Identical payloads, message IDs, receipt IDs and timestamps across trials of a workload.",
                      "HF uses batched Direct, AWGN, variable combined bursts, compact receipts and 550 ms turns.",
                      "Wideband uses CP-OFDM, automatic modulation, zero CFO, no link ACKs or switching delay.",
                      "Delivered payload counts original text or attachment bytes, excluding headers and receipts.",
                      "Airtime includes the return transfer. CPU time and timeout waits excluded. Decimal kB/s.",
                      "Only verified exchanges have rates. Completion and retry counts include all trials.",
                  ], summary=summary, rows=rows)
    with (args.output / "sweep.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    write_csv(args.output / "sweep.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    return int(any(not row["verified"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
