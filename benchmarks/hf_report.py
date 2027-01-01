"""Build an offline, interactive report from a Fireball HF simulation sweep.

python benchmarks/hf_report.py INPUT.json OUTPUT.html [--endurance DIRECTORY] [--soak SUMMARY.json] ...
Add --impulse-pair BASELINE.json REPAIRED.json once per matched OFDM256 sweep.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


TARGET = 10_000
_FILE_COUNTS = ("confirmed_frames", "late_replies", "expired_replies", "ack_attempts", "ack_ok")
_TIMES = ("data_s", "turn_s", "ack_s", "timeout_s")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _check_row(row, settings, channels):
    _require(row["schema"] == "fireball.hfbench.v1" and row["operation"] == "trial"
             and row["bandwidth_hz"] == 2700 and row["sample_rate_hz"] == 48000,
             "Expected a 2.7 kHz PCM simulation trial")
    _require(row["channel"] in channels and isinstance(row["mode"], str) and row["mode"]
             and _number(row["snr_db"]) and 0 <= row["snr_db"] <= 45,
             "Invalid channel, waveform or SNR")
    _require(all(row[k] == settings[k] for k in (
        "frames", "window", "retries", "turnaround_ms", "impulses_per_s",
    )), "Trial settings differ from sweep")
    _require(all(type(row[k]) is int and row[k] >= 0 for k in (
        "seed", "frame_bytes", "frames", "payload_bytes", "confirmed_frames", "confirmed_bytes",
        "recovered_frames", "attempts", "retry_frames", "ack_attempts", "ack_ok",
    )), "Invalid trial counts")
    n = row["frames"]
    _require(0 < row["frame_bytes"] and row["payload_bytes"] == row["frame_bytes"] * n
             and row["confirmed_frames"] <= row["recovered_frames"] <= n
             and row["confirmed_bytes"] == row["frame_bytes"] * row["confirmed_frames"]
             and row["complete"] is (row["confirmed_frames"] == n),
             "Confirmed frames, payload and completion disagree")
    _require(row["attempts"] - n == row["retry_frames"] <= n * row["retries"]
             and row["ack_ok"] <= row["ack_attempts"] <= row["attempts"]
             and bool(row["ack_ok"]) == bool(row["confirmed_bytes"]),
             "Invalid retry or receipt counts")
    _require(all(_number(row[k]) and row[k] >= 0 for k in _TIMES + (
        "seconds", "cpu_s", "worst_reply_ms", "reply_budget_ms", "occupied_99_hz",
        "goodput_bps", "serial_bps",
    )) and _number(row["peak_dbfs"]) and row["data_s"] > 0
             and isclose(row["seconds"], sum(row[k] for k in _TIMES))
             and isclose(row["reply_budget_ms"], settings["turnaround_ms"] / 2),
             "Invalid airtime, audio or compute timing")
    bits = row["confirmed_bytes"] * 8
    _require(isclose(row["goodput_bps"], bits / row["seconds"])
             and isclose(row["serial_bps"], bits / (row["seconds"] + row["cpu_s"])),
             "Reported rate differs from confirmed bytes and time")


def _summarize(rows):
    """Compute from raw counts, including every partial or zero-byte transfer."""
    def total(field):
        return sum(row[field] for row in rows)

    bits = total("confirmed_bytes") * 8
    seconds = total("seconds")
    rates = [8 * r["confirmed_bytes"] / r["seconds"] for r in rows]
    return dict(
        rate=bits / seconds, serial=bits / (seconds + total("cpu_s")),
        bits=bits, seconds=seconds, retries=total("retry_frames"), runs=len(rows),
        full=sum(r["complete"] for r in rows),
        hits=sum(r["complete"] and rate > TARGET for r, rate in zip(rows, rates)),
        zero=rates.count(0), low=min(rates), median=median(rates), high=max(rates),
        data=total("data_s"), turn=total("turn_s"), ack=total("ack_s"), wait=total("timeout_s"),
        late=sum(r["worst_reply_ms"] > r["reply_budget_ms"] for r in rows),
    )


def groups(data):
    """Require the same seeds at each measured point. Missing points are allowed."""
    _require(data["schema"] == "fireball.hfbench.sweep.v1" and data["rows"],
             "Expected a nonempty Fireball HF sweep")
    settings, channels = data["settings"], data["channels"]
    _require(all(isinstance(data["versions"][k], str) for k in ("python", "numpy", "scipy")),
             "Missing runtime versions")
    _require(all(type(settings[k]) is int and settings[k] > 0
                 for k in ("trials", "workers", "frames", "window"))
             and all(type(settings[k]) is int and settings[k] >= 0
                     for k in ("seed", "turnaround_ms", "retries"))
             and _number(settings["impulses_per_s"]) and settings["impulses_per_s"] >= 0,
             "Invalid sweep settings")
    _require(all(name == c["name"] and c["snr_reference_hz"] == 2500
                 and all(_number(c[k]) for k in (
                     "delay_ms", "spread_hz", "cfo_hz", "wander_hz", "clock_ppm", "tilt_db"
                 )) and all(c[k] is None or _number(c[k]) for k in ("echo_db", "pa_headroom_db"))
                 and type(c["scattered_first_path"]) is bool
                 for name, c in channels.items()), "Invalid channel or 2,500 Hz SNR reference")
    index = defaultdict(list)
    rows = data["rows"]
    for i, row in enumerate(rows):
        _check_row(row, settings, channels)
        index[row["channel"], row["mode"], row["snr_db"]].append(i)
    result = []
    for (channel, mode, snr), ids in index.items():
        ids.sort(key=lambda i: rows[i]["seed"])
        members = [rows[i] for i in ids]
        _require(len(ids) == settings["trials"] and all(
            row["seed"] == settings["seed"] + i for i, row in enumerate(members)
        ),
                 "Each setting needs a full set of matching, unique seeds")
        result.append(dict(channel=channel, mode=mode, snr=snr, ids=ids, **_summarize(members)))
    return result


def _file_header(row):
    """Check the fields shared by detailed and continuous file reports."""
    _require(row["schema"] == "fireball.hfbench.v1" and row["operation"] == "endurance"
             and row["bandwidth_hz"] == 2700 and row["sample_rate_hz"] == 48000
             and type(row["realtime"]) is bool and _number(row["snr_db"])
             and 0 <= row["snr_db"] <= 45
             and all(isinstance(row[k], str) and row[k] for k in ("channel", "mode")),
             "Expected a 2.7 kHz PCM endurance test")
    _require(all(type(row[k]) is int and row[k] >= 0 for k in _FILE_COUNTS + (
        "seed", "frames", "attempts", "retry_frames", "retries",
        "payload_bytes", "confirmed_bytes", "frame_bytes",
    )), "Invalid file counts")
    size, capacity, n = row["payload_bytes"], row["frame_bytes"], row["frames"]
    received = row["confirmed_frames"]
    # Only the last piece can be shorter than capacity. A continuous
    # summary omits missing indexes, so check both possible byte counts.
    padding = n*capacity - size
    _require(0 < size <= 1048576 and capacity > 0 and (n-1)*capacity < size <= n*capacity
             and received <= n and row["confirmed_bytes"] <= size
             and received*capacity - row["confirmed_bytes"] in (0, padding)
             and row["attempts"] - n == row["retry_frames"] <= n*row["retries"]
             and row["ack_ok"] + row["expired_replies"] <= row["ack_attempts"] <= row["attempts"]
             and row["late_replies"] <= row["ack_attempts"] and bool(row["ack_ok"]) == bool(received),
             "Inconsistent file bytes, retries or replies")
    _require(row["complete"] is (received == n) and isinstance(row["tag"], str)
             and len(row["tag"]) == 32 and all(ch in "0123456789abcdef" for ch in row["tag"])
             and row["received_tag"] == (row["tag"] if row["complete"] else None),
             "File completion and digest disagree")
    spacing, charged = row.get("min_retry_s", 0), row.get("repair_wait_s", 0)
    _require(_number(spacing) and spacing >= 0 and _number(charged) and charged >= 0,
             "Invalid retry spacing")
    _require(("window" not in row or type(row["window"]) is int and 1 <= row["window"] <= 24)
             and _number(row.get("impulses_per_s", 0)) and 0 <= row.get("impulses_per_s", 0) <= 50
             and type(row.get("impulse_repair", False)) is bool, "Invalid file impulse settings")
    _repair_count(row, row.get("impulse_repair", False))
    _require(all(_number(row[k]) and row[k] >= 0 for k in _TIMES + ("seconds", "goodput_bps"))
             and row["data_s"] > 0 and isclose(row["seconds"], sum(row[k] for k in _TIMES) + charged)
             and isclose(row["goodput_bps"], 8*row["confirmed_bytes"]/row["seconds"])
             and _number(row["max_occupied_99_hz"]) and 0 <= row["max_occupied_99_hz"] <= 24000,
             "Inconsistent file airtime, goodput or bandwidth")


def _check_file(row):
    """Reconcile one uncompressed file, including a possibly short final piece."""
    _file_header(row)
    size, capacity, n = row["payload_bytes"], row["frame_bytes"], row["frames"]
    missing = row["missing"]
    _require(row["legs"] and all(type(i) is int and 0 <= i < n for i in missing)
             and len(set(missing)) == len(missing) == n-row["confirmed_frames"]
             and row["confirmed_bytes"] == size - sum(min(capacity, size-i*capacity) for i in missing),
             "Missing pieces and unique file bytes disagree")
    spacing, charged = row.get("min_retry_s", 0), row.get("repair_wait_s", 0)
    elapsed = bandwidth = waited = 0.
    remaining, gaps, attempt = n, 0, 1
    for leg in row["legs"]:
        delay = leg.get("repair_wait_s", 0)
        _require(_number(delay) and 0 <= delay <= spacing and (not delay or remaining == 0),
                 "Unexpected delay within a file pass")
        waited += delay
        elapsed += delay
        if remaining == 0:
            remaining, gaps, attempt = gaps, 0, attempt+1
        _require(all(type(leg[k]) is int and leg[k] >= 0 for k in _FILE_COUNTS + ("frames", "pass_number"))
                 and leg["pass_number"] == attempt <= row["retries"]+1
                 and 0 < leg["frames"] <= min(64, remaining)
                 and leg["confirmed_frames"] <= leg["frames"]
                 and leg["ack_ok"] + leg["expired_replies"] <= leg["ack_attempts"] <= leg["frames"]
                 and leg["late_replies"] <= leg["ack_attempts"]
                 and (row["realtime"] or not leg["expired_replies"]),
                 "Invalid file retry pass or reply counts")
        remaining -= leg["frames"]
        gaps += leg["frames"] - leg["confirmed_frames"]
        _require(all(_number(leg[k]) and leg[k] >= 0 for k in _TIMES + ("seconds", "start_s"))
                 and leg["data_s"] > 0 and isclose(leg["start_s"], elapsed)
                 and isclose(leg["seconds"], sum(leg[k] for k in _TIMES)),
                 "File leg times do not reconcile")
        elapsed += leg["seconds"]
        reply = leg["reply_occupied_99_hz"]
        _require(_number(leg["occupied_99_hz"]) and 0 <= leg["occupied_99_hz"] <= 24000
                 and (reply is None or (_number(reply) and 0 <= reply <= 24000)),
                 "Invalid file audio bandwidth")
        bandwidth = max(bandwidth, leg["occupied_99_hz"], reply or 0)

    def total(key):
        return sum(leg[key] for leg in row["legs"])

    if row.get("impulse_repair"):
        _require(all(type(leg["impulse_repaired_frames"]) is int
                     and 0 <= leg["impulse_repaired_frames"] <= leg["frames"] for leg in row["legs"])
                 and total("impulse_repaired_frames") == row["impulse_repaired_frames"],
                 "Inconsistent file impulse recoveries")
    _require(not remaining and gaps == len(missing) and (not gaps or attempt == row["retries"]+1)
             and total("frames") == row["attempts"] == n+row["retry_frames"]
             and all(total(k) == row[k] for k in _FILE_COUNTS)
             and all(isclose(row[k], total(k)) for k in _TIMES)
             and isclose(row["seconds"], elapsed) and isclose(waited, charged)
             and isclose(row["max_occupied_99_hz"], bandwidth),
             "File totals differ from recorded legs")
    bits = row["confirmed_bytes"] * 8
    _require(_number(row["wall_s"]) and row["wall_s"] > 0
             and (row["wall_bps"] is None if not row["realtime"] else
                  row["wall_s"] >= elapsed and _number(row["wall_bps"])
                  and isclose(row["wall_bps"], bits/row["wall_s"])),
             "File rate differs from confirmed bytes and time")


def _check_soak(data):
    """Verify the uninterrupted clock, per-file statistics and campaign totals."""
    _require(data["schema"] == "fireball.hfbench.soak.v1" and data["rows"],
             "Expected a nonempty continuous HF simulation")
    settings, profile, rows = data["settings"], data["profile"], data["rows"]
    duration = settings["seconds"]
    _require(_number(duration) and 0 < duration <= 86400 and type(settings["kib"]) is int
             and 1 <= settings["kib"] <= 1024 and profile["name"] == settings["channel"]
             and profile["snr_reference_hz"] == 2500 and profile["fs_hz"] == 9600
             and type(settings["window"]) is int and 1 <= settings["window"] <= 24
             and type(settings["turnaround_ms"]) is int and 0 <= settings["turnaround_ms"] <= 3000
             and _number(settings["impulses_per_s"]) and 0 <= settings["impulses_per_s"] <= 50,
             "Invalid continuous HF simulation settings")
    elapsed = 0.
    tags = set()
    for i, row in enumerate(rows):
        _file_header(row)
        _require(all(row[k] == settings[k] for k in (
            "mode", "channel", "snr_db", "seed", "window", "retries",
            "turnaround_ms", "min_retry_s", "impulses_per_s",
        )) and row["payload_bytes"] == settings["kib"]*1024
                 and row["frame_bytes"] == rows[0]["frame_bytes"]
                 and not row["realtime"] and row["wall_bps"] is None and not row["expired_replies"],
                 "Continuous simulation file differs from the configured link")
        _require(type(row["file"]) is int and row["file"] == i and row["tag"] not in tags
                 and _number(row["start_s"]) and abs(row["start_s"]-elapsed) <= 1e-6,
                 "Expected unique files on one continuous clock")
        tags.add(row["tag"])
        elapsed += row["seconds"]
        bits = 8*row["confirmed_bytes"]
        _require(all(_number(row[k]) and row[k] >= 0 for k in (
            "response_overrun_s", "cpu_s", "adjusted_bps", "serial_bps", "completed_bps",
        )) and isclose(row["adjusted_bps"], bits/(row["seconds"]+row["response_overrun_s"]))
                 and isclose(row["serial_bps"], bits/(row["seconds"]+row["cpu_s"]))
                 and isclose(row["completed_bps"], row["goodput_bps"] if row["complete"] else 0),
                 "Continuous file rates differ from reported bytes and elapsed time")
    _require(rows[-1]["start_s"] < duration <= elapsed,
             "Expected the run to finish the first file reaching the minimum duration")

    def total(key):
        return sum(row[key] for row in rows)

    intact = sum(r["confirmed_bytes"] for r in rows if r["complete"])
    bits = 8*total("confirmed_bytes")
    rates = [8*r["confirmed_bytes"]/r["seconds"] for r in rows]
    expected = {k: total(k) for k in (
        "complete", "payload_bytes", "confirmed_bytes", "retry_frames",
        "repair_wait_s", "late_replies", "ack_ok", "ack_attempts",
    )}
    expected.update(
        files=len(rows), seconds=elapsed, intact_bytes=intact, min_bps=min(rates), max_bps=max(rates),
        max_occupied_99_hz=max(r["max_occupied_99_hz"] for r in rows),
        over_10k=sum(r["complete"] and rate > TARGET for r, rate in zip(rows, rates)),
        goodput_bps=bits/elapsed, intact_bps=8*intact/elapsed,
        adjusted_bps=bits/(elapsed+total("response_overrun_s")),
        serial_bps=bits/(elapsed+total("cpu_s")),
    )
    for key, value in expected.items():
        actual = data["totals"].get(key)
        _require(_number(actual) and isclose(actual, value), f"Invalid continuous run total ({key})")


def _repair_count(row, enabled):
    count = row.get("impulse_repaired_frames", 0)
    _require(row.get("impulse_repair", False) is enabled and type(count) is int
             and 0 <= count <= row["attempts"]
             and (not enabled and count == 0 or enabled and row["mode"] == "ofdm256"
                  and "impulse_repaired_frames" in row), "Unexpected impulse receiver or frame count")
    return count


def _compare_impulses(pair):
    """Keep separate measurement sets. Only compare like-for-like OFDM256 rows."""
    base, repair = pair["baseline"], pair["repaired"]
    left, right = base["settings"], repair["settings"]
    # Worker counts can differ. Only scheduled link time is compared here.
    _require(left.get("impulse_repair", False) is False and right.get("impulse_repair") is True
             and all(r.get("impulse_repair", False) is False for r in base["rows"])
             and all(left[k] == right[k] for k in ("frames", "window", "retries", "turnaround_ms",
                                                    "seed", "trials", "impulses_per_s"))
             and 0 < left["impulses_per_s"] <= 50, "Expected matched standard and repair sweeps")

    def select(data):
        rows = [r for r in data["rows"] if r["mode"] == "ofdm256"]
        points = groups(dict(data, rows=rows))
        return {(p["channel"], p["snr"]): [rows[i] for i in p["ids"]] for p in points}

    before, after = select(base), select(repair)
    _require(before.keys() == after.keys(), "Mismatched OFDM256 conditions")

    def stats(rows, enabled, workers):
        counts = sum(_repair_count(r, enabled) for r in rows)
        summary = _summarize(rows)
        intact = sum(r["confirmed_bytes"] for r in rows if r["complete"])
        return dict(**summary, intact=8*intact/summary["seconds"], recovered=counts, workers=workers)

    for (channel, snr), controls in before.items():
        fixed = after[channel, snr]
        _require(base["channels"][channel] == repair["channels"][channel],
                 "Impulse comparison channel settings differ")
        for a, b in zip(controls, fixed, strict=True):
            _require(all(a[k] == b[k] for k in ("seed", "tag", "payload_bytes", "frame_bytes"))
                     and all(a.get(k) == b.get(k) for k in ("center_hz", "frame_s"))
                     and isinstance(a["tag"], str) and len(a["tag"]) == 16
                     and all(c in "0123456789abcdef" for c in a["tag"]),
                     "Impulse comparison payloads or seeds differ")
        yield dict(channel=channel, snr=snr, mode="ofdm256", seed=left["seed"], frames=left["frames"],
                   impulses=left["impulses_per_s"], window=left["window"], turnaround=left["turnaround_ms"],
                   retries=left["retries"], baseline=stats(controls, False, left["workers"]),
                   repaired=stats(fixed, True, right["workers"]))


def _load_files(paths):
    files = []
    for source in paths:
        entries = [source] if source.is_file() else sorted(source.glob("*.json"))
        _require(entries, "Choose an endurance directory or individual JSON file")
        files.extend(entries)
    _require(len({p.resolve() for p in files}) == len(files), "Duplicate endurance path")
    return [json.loads(p.read_text(encoding="utf-8-sig")) for p in files]


def _json(value):
    # Safely embed arbitrary metadata inside non-executable script elements.
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def render(data, endurance=None, soaks=None, impulse_pairs=None):
    template = Path(__file__).with_name("hf_report.html").read_text(encoding="utf-8")
    points = groups(data)
    if endurance is not None:
        data = dict(data, endurance=endurance)
    _require(isinstance(data.get("endurance", []), list), "Expected a list of file transfers")
    for row in data.get("endurance", []):
        _check_file(row)
    if soaks is not None:
        data = dict(data, soaks=soaks)
    _require(isinstance(data.get("soaks", []), list), "Expected continuous run summaries")
    for report in data.get("soaks", []):
        _check_soak(report)
    if impulse_pairs is not None:
        data = dict(data, impulse_pairs=impulse_pairs)
    model = dict(raw=data, points=points, target=TARGET)
    if "impulse_pairs" in data:
        _require(isinstance(data["impulse_pairs"], list), "Expected a list of impulse comparisons")
        model["comparisons"] = [p for pair in data["impulse_pairs"] for p in _compare_impulses(pair)]
    return template.replace("__SWEEP_DATA__", _json(model))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endurance", type=Path, action="append",
                        help="Directory or single endurance JSON. Repeat to combine sources.")
    parser.add_argument("--impulse-pair", type=Path, nargs=2, action="append",
                        metavar=("BASELINE", "REPAIRED"), help="Matched OFDM256 sweeps. May be repeated.")
    parser.add_argument("--soak", type=Path, action="append", metavar="SUMMARY.json",
                        help="Include one continuous run from hf_soak.py. Repeat to compare runs.")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".html" or args.output.resolve() == args.source.resolve():
        parser.error("Choose a separate .html output path")
    try:
        data = json.loads(args.source.read_text(encoding="utf-8-sig"))
        files = _load_files(args.endurance) if args.endurance else None
        soaks = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.soak] if args.soak else None
        pairs = [dict(baseline=json.loads(a.read_text(encoding="utf-8-sig")),
                      repaired=json.loads(b.read_text(encoding="utf-8-sig")))
                 for a, b in args.impulse_pair] if args.impulse_pair else None
        args.output.write_text(render(data, files, soaks, pairs), encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(f"Could not generate HF report ({error})")
    print(f"Wrote {args.output} with {len(data['rows']):,} simulated transfers")


if __name__ == "__main__":
    main()
