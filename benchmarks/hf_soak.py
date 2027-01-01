"""Send consecutive files without resetting the fading channel or clocks."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import time

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import scipy

from hf_ai_modem.hfbench import MODES, channel, stream


def summary(rows):
    elapsed = 0.
    for i, row in enumerate(rows):
        if row["file"] != i or abs(row["start_s"]-elapsed) > 1.e-6:
            raise ValueError("Non-contiguous file sequence")
        if (row["complete"] != (row["received_tag"] == row["tag"])
                or row["complete"] != (row["confirmed_bytes"] == row["payload_bytes"])):
            raise ValueError("File integrity and completion disagree")
        elapsed += row["seconds"]
    if len({row["tag"] for row in rows}) != len(rows):
        raise ValueError("Repeated test file")

    def total(k):
        return sum(row[k] for row in rows)

    confirmed = total("confirmed_bytes")
    intact = sum(r["confirmed_bytes"] for r in rows if r["complete"])
    return dict(
        files=len(rows), complete=total("complete"), payload_bytes=total("payload_bytes"),
        confirmed_bytes=confirmed, intact_bytes=intact, seconds=elapsed,
        retry_frames=total("retry_frames"), repair_wait_s=total("repair_wait_s"),
        late_replies=total("late_replies"), ack_ok=total("ack_ok"), ack_attempts=total("ack_attempts"),
        min_bps=min(row["goodput_bps"] for row in rows), max_bps=max(row["goodput_bps"] for row in rows),
        max_occupied_99_hz=max(r["max_occupied_99_hz"] for r in rows),
        over_10k=sum(r["complete"] and r["goodput_bps"] > 10000 for r in rows),
        goodput_bps=8*confirmed/elapsed, intact_bps=8*intact/elapsed,
        adjusted_bps=8*confirmed/(elapsed+total("response_overrun_s")),
        serial_bps=8*confirmed/(elapsed+total("cpu_s")),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New directory")
    p.add_argument("--mode", choices=MODES, default="sc256")
    p.add_argument("--channel", choices=tuple(channel.PROFILES), default="skywave")
    p.add_argument("--snr", type=float, dest="snr_db", default=32.)
    p.add_argument("--seed", type=int, default=32015)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--turnaround-ms", type=int, default=550)
    p.add_argument("--min-retry-s", type=float, default=8.)
    p.add_argument("--impulses-per-s", type=float, default=0.)
    p.add_argument("--kib", type=int, default=1024, help="File size, 1 to 1024 KiB")
    p.add_argument("--seconds", type=float, default=1800,
                   help="Minimum simulated seconds. Finish the final file.")
    opts = vars(p.parse_args(argv))
    output, duration, kib = opts.pop("output"), opts.pop("seconds"), opts.pop("kib")
    if not 0 < duration <= 86400 or not 1 <= kib <= 1024 or not 0 <= opts["seed"] < 2**31:
        p.error("Expected 0–86400 seconds, 1–1024 KiB and a 31-bit seed")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    rows = []
    elapsed = 0.
    with (output/"files.csv").open("x", encoding="utf-8", newline="") as f:
        while elapsed < duration:
            i = len(rows)
            # Keep one propagation seed. Distinct PRNG streams make a new file
            # each time and pair the actual content across waveform choices.
            data = np.random.Generator(np.random.PCG64(
                np.random.SeedSequence(opts["seed"], spawn_key=(19, i))
            )).bytes(kib*1024)
            result = stream.endurance(payload=data, start_s=elapsed, **opts)
            row = dict(file=i, **{k: v for k, v in result.items() if k not in ("legs", "missing")})
            if not rows:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
            elapsed += result["seconds"]
            s = summary(rows)
            print(f"{opts['mode']} {s['complete']}/{s['files']} full, {elapsed:.1f} s simulated, "
                  f"{s['goodput_bps']:.1f} bit/s, {s['intact_bps']:.1f} bit/s intact files, "
                  f"{time.perf_counter()-start:.1f} s runtime", flush=True)
    report = dict(schema="fireball.hfbench.soak.v1", settings=dict(**opts, seconds=duration, kib=kib),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                  profile=channel.describe(opts["channel"]), totals=summary(rows), rows=rows)
    (output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
