"""Build a self-contained, offline HTML report from two verified simulation runs.

python benchmarks/network_report.py network-bench/network.json network-sweep/sweep.json report.html
"""
from __future__ import annotations

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def _require(test, message):
    if not test:
        raise ValueError(message)


def _check(row):
    """Only publish rates that reconcile with airtime and verified bytes."""
    _require(row["verified"] is True, "Inspect failed rows in the raw logs before making a report")
    seconds = row["seconds"]
    _require(type(seconds) in (int, float) and isfinite(seconds) and seconds > 0, "Invalid airtime")
    network = row["mode"] != "packet"
    _require(row["scope"] == ("network" if network else "one_way"), "Unexpected measurement scope")
    _require(type(row["payload_bytes"]) is int and row["payload_bytes"] > 0, "Invalid payload size")
    _require(all(type(row[k]) is int for k in ("chunks", "attempts", "retries"))
             and row["chunks"] > 0 and row["retries"] == row["attempts"] - row["chunks"] >= 0,
             "Attempts and retries do not reconcile")
    prefix = "payload" if network else "packet"
    bps = 8 * row["payload_bytes"] / seconds
    _require(isclose(row[prefix + "_bps"], bps) and isclose(row[prefix + "_kB_s"], bps / 8000),
             "Payload rate does not match byte count")
    if network:
        _require(row["network_receipts"] == row["messages"] == {"dm12": 12, "dm32": 32}.get(row["workload"], 1)
                 and row["forward_s"] > 0 and row["receipt_exchange_s"] > 0 and
                 isclose(seconds, row["forward_s"] + row["receipt_exchange_s"]),
                 "Missing destination receipt or inconsistent exchange time")
        _require(row["wire_bytes"] == row["forward_wire_bytes"] + row["receipt_wire_bytes"],
                 "Envelope bytes do not reconcile")
    if row["profile"] == "hf":
        _require(isclose(seconds, row["tx_s"] + row["link_receipt_s"] + row["turnaround_s"]),
                 "HF airtime does not reconcile")


def _key(row):
    return (row["workload"], row["profile"], row["mode"], row["channel"],
            row["snr_db"], row["turnaround_ms"])


def _matrix():
    for turn in (550, 350):
        yield ("mail", "hf", "individual", "awgn", 20, turn)
        for dm in ("dm12", "dm32"):
            for mode in ("individual", "batch"):
                yield (dm, "hf", mode, "awgn", 20, turn)
    for snr in (10, 20):
        yield ("random4k", "hf", "individual", "awgn", snr, 550)
    yield ("repeat4k", "hf", "individual", "awgn", 20, 550)
    yield ("dm12", "hf", "batch", "awgn", 10, 550)
    for channel, snr in (("awgn", 20), ("awgn", 30), ("multipath", 20)):
        for profile in ("25k", "100k", "250k", "500k", "1m", "2m"):
            yield ("random8k", profile, "packet", channel, snr, None)
            if profile in ("1m", "2m"):
                yield ("random8k", profile, "individual", channel, snr, None)


def _setting(row):
    return row["workload"], row["profile"], row["channel"], row["snr_db"]


def _check_sweep(sweep):
    expected = {("dm12", "hf", "awgn", snr) for snr in (5, 10, 15, 20)}
    expected.update(("random8k", profile, channel, snr)
                    for profile in ("1m", "2m") for channel in ("awgn", "multipath")
                    for snr in (10, 20, 30))
    points = {_setting(point): point for point in sweep["summary"]}
    _require(points.keys() == expected and len(points) == len(sweep["summary"]),
             "Expected one summary for each sensitivity setting")
    count = sweep["trials_per_point"]
    _require(type(count) is int and 1 <= count <= 32768, "Invalid trial count")
    groups = {key: {} for key in expected}
    seed_pairs = {}
    for row in sweep["rows"]:
        _check(row)
        key = _setting(row)
        settings = ("batch", 550) if row["profile"] == "hf" else ("individual", None)
        _require(key in groups and (row["mode"], row["turnaround_ms"]) == settings,
                 "Unexpected sensitivity setting")
        trial = row["trial"]
        _require(type(trial) is int and 0 <= trial < count and trial not in groups[key],
                 "Expected one observation per trial and setting")
        pair = (row["forward_seed"], row["return_seed"])
        _require(all(type(s) is int and 0 <= s <= 0xffffffff for s in pair) and pair[0] != pair[1],
                 "Use distinct seeds for the return link")
        _require(seed_pairs.setdefault(trial, pair) == pair, "Seed pair changed across settings")
        groups[key][trial] = row
    _require(len({s for pair in seed_pairs.values() for s in pair}) == 2 * count,
             "Expected distinct channel seeds across trials")
    for key, point in points.items():
        members = groups[key].values()
        _require(len(members) == count == point["trials"] == point["verified"]
                 and point["retries"] == sum(r["retries"] for r in members)
                 and point["first_try"] == sum(r["retries"] == 0 for r in members)
                 and point["failed"] == point["failed_forward"] == point["failed_return"] == 0,
                 "Summary counts differ from raw data")
        # The HF table uses bit/s, while the wideband table reads decimal kB/s.
        bps = median(r["payload_bps"] for r in members)
        _require(isclose(bps, point["median_payload_bps"])
                 and isclose(bps / 8000, point["median_payload_kB_s"])
                 and isclose(median(r["seconds"] for r in members), point["median_seconds"]),
                 "Summary rates or airtime differ from raw data")


def checked(cases, sweep):
    _require(cases["schema"] == "fireball.bench.network.v1" and sweep["schema"] == "fireball.bench.sweep.v1",
             "Expected the Fireball Network benchmark and sweep")
    rows = cases["rows"]
    _require(len(rows) == len(set(_matrix())) and {_key(r) for r in rows} == set(_matrix()),
             "Expected the complete benchmark matrix")
    for row in rows:
        _check(row)
    _check_sweep(sweep)
    return dict(cases=cases, sweep=sweep)


def render(cases, sweep):
    template = Path(__file__).with_name("network_report.html").read_text(encoding="utf-8")
    payload = json.dumps(checked(cases, sweep), ensure_ascii=True, separators=(",",":"), allow_nan=False)
    return template.replace("__VERIFIED_RESULTS__", payload.replace("<", "\\u003c"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".html":
        parser.error("Choose a .html output file")
    result = render(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.cases, args.sweep)))
    args.output.write_text(result, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output.name} with validated times and receipt counts")


if __name__ == "__main__":
    main()
