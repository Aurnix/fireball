"""Reproducible complete-transfer sweep over paired, continuous HF channels.

Run from an installed checkout. Start small with the default smoke test.
Use --study for the full matrix, or repeat --case to select individual cells.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
import time

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import scipy

from hf_ai_modem.hfbench import MODES, channel, link


def _case(text: str) -> tuple[str, str, float]:
    try:
        mode, profile, db = text.split(":")
        snr = float(db)
        if mode in MODES and profile in channel.PROFILES and 0 <= snr <= 45:
            return mode, profile, snr
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use mode:channel:snr, e.g. ofdm256:skywave:32")


def study_cases() -> list[tuple[str, str, float]]:
    cells = []
    for modes, profiles, snrs in [
        (("ofdm256", "sc256"), ("stable", "drift", "skywave"), (24, 26, 28, 30, 32, 35)),
        (("ofdm256", "sc256"), ("awgn", "good", "moderate", "poor"), (26, 32, 35)),
        (("ofdm64", "sc64"), ("stable", "drift", "skywave", "moderate", "poor"), (22, 26, 32)),
    ]:
        cells.extend(product(modes, profiles, snrs))
    return cells


def _one(task: tuple) -> dict:
    (mode, profile, snr), seed, opts = task
    full = link.trial(mode=mode, seed=seed, channel=profile, snr_db=snr, **opts)
    return {k: v for k, v in full.items() if k not in ("observations", "rounds")}


def summarize(rows: list[dict]) -> list[dict]:
    """Pool bits and seconds across all runs, including any failures."""
    cells = {}
    for row in rows:
        key = (row["mode"], row["channel"], row["snr_db"])
        cells.setdefault(key, []).append(row)
    summary = []
    for (mode, profile, snr), group in cells.items():
        def total(field):
            return sum(row[field] for row in group)
        seconds = total("seconds")
        bits = 8 * total("confirmed_bytes")
        summary.append(dict(
            mode=mode, channel=profile, snr_db=snr, trials=len(group),
            complete=total("complete"), over_10k=sum(
                row["complete"] and row["goodput_bps"] > 10_000 for row in group
            ), confirmed_bytes=bits // 8, seconds=seconds, goodput_bps=bits/seconds,
            complete_only_bps=8*sum(row["confirmed_bytes"] for row in group if row["complete"])/seconds,
            serial_bps=bits/(seconds + total("cpu_s")), retry_frames=total("retry_frames"),
            min_bps=min(row["goodput_bps"] for row in group),
            max_bps=max(row["goodput_bps"] for row in group),
            late=sum(row["worst_reply_ms"] > row["reply_budget_ms"] for row in group),
        ))
    return summary


def _csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=_case, action="append")
    group.add_argument("--study", action="store_true")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--turnaround-ms", type=int, default=550)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--impulses-per-s", type=float, default=0.)
    parser.add_argument("--impulse-repair", action="store_true", help="OFDM256-only receiver option")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=27000)
    parser.add_argument("--workers", type=int, default=1,
                        help="Use one for meaningful local compute timings")
    opts = vars(parser.parse_args(argv))
    output = opts.pop("output")
    cases = opts.pop("case") or [("ofdm256", "stable", 30), ("ofdm256", "skywave", 30)]
    if opts.pop("study"):
        cases = study_cases()
    if (len(set(cases)) != len(cases) or not 1 <= opts["trials"] <= 1000
            or not 1 <= opts["workers"] <= 16 or opts["seed"] < 0
            or opts["seed"] + opts["trials"] > 2**31):
        parser.error("Use unique cases, 1–1000 trials, 1–16 workers and nonnegative 31-bit seeds")
    if opts["impulse_repair"] and any(mode != "ofdm256" for mode, _, _ in cases):
        parser.error("Impulse repair requires OFDM256-only cases")
    kwargs = {key: opts[key] for key in ("frames", "window", "turnaround_ms", "retries",
                                         "impulses_per_s", "impulse_repair")}
    tasks = [(cell, opts["seed"]+i, kwargs) for cell in cases for i in range(opts["trials"])]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    started = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=opts["workers"]) if opts["workers"] > 1 else None
    try:
        results = pool.map(_one, tasks) if pool else map(_one, tasks)
        # The journal preserves individual runs if interrupted. A full sweep
        # file is published only after every requested trial has finished.
        with (output/"runs.jsonl").open("x", encoding="utf-8") as f:
            for i, row in enumerate(results, 1):
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if i % opts["trials"] == 0:
                    cell, = summarize(rows[-opts["trials"]:])
                    print(f"{i}/{len(tasks)} {time.perf_counter()-started:.1f}s "
                          f"{cell['mode']} {cell['channel']} {cell['snr_db']:+g} dB  "
                          f"{cell['goodput_bps']:.1f} bps, {cell['complete']}/{cell['trials']} full, "
                          f"{cell['over_10k']} full and above 10k", flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    data = dict(schema="fireball.hfbench.sweep.v1", settings=opts, versions=versions,
                channels={c: channel.describe(c) for _, c, _ in cases}, rows=rows)
    _csv(output/"runs.csv", rows)
    _csv(output/"summary.csv", summarize(rows))
    (output/"sweep.json").write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
