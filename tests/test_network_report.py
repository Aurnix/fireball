"""Generate tiny synthetic report inputs in memory. No modem or benchmark logs."""
import json
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import network_report
    return network_report


def measurement(workload, profile, mode, channel, snr, turn):
    size = {"mail": 39, "dm12": 427, "dm32": 1103, "repeat4k": 4096,
            "random4k": 4096, "random8k": 8192}[workload]
    packet = mode == "packet"
    count = int(workload[2:]) if workload.startswith("dm") else 1
    transfers = 1 if packet else 2 if mode == "batch" else 2 * count
    seconds = transfers * 2.0
    rate = size * 8 / seconds
    row = dict(workload=workload, profile=profile, mode=mode, channel=channel, snr_db=snr,
               turnaround_ms=turn, scope="one_way" if packet else "network", verified=True,
               payload_bytes=size, seconds=seconds, attempts=transfers, chunks=transfers,
               transfers=transfers, retries=0, error="", transport_bytes=size)
    if packet:
        row.update(packet_bps=rate, packet_kB_s=rate / 8000)
    else:
        forward = size + count * 47
        receipt = 95 * count
        row.update(messages=count, network_receipts=count, forward_s=seconds / 2,
                   receipt_exchange_s=seconds / 2, payload_bps=rate, payload_kB_s=rate / 8000,
                   forward_wire_bytes=forward, receipt_wire_bytes=receipt,
                   wire_bytes=forward + receipt, transport_bytes=forward + receipt)
    if profile == "hf":
        link = .15 * transfers
        switching = transfers * turn / 1000
        row.update(link_receipts=transfers, tx_s=seconds - link - switching,
                   turnaround_s=switching, link_receipt_s=link, mcs={5: 4, 10: 6, 15: 8, 20: 10}[snr])
    else:
        width = int(profile[:-1]) * (1000 if profile.endswith("k") else 1000000)
        row.update(occupied_hz=width, sample_rate_hz=width * 128 // 100,
                   mcs={10: "qpsk", 20: "16qam", 30: "64qam"}[snr])
    return row


@pytest.fixture
def inputs(report):
    cases = dict(schema="fireball.bench.network.v1", seed=42, versions={"python": "fixture"},
                 rows=[dict(measurement(*key), seed=42) for key in report._matrix()])
    points = [("dm12", "hf", "batch", "awgn", snr, 550) for snr in (5, 10, 15, 20)]
    points += [("random8k", profile, "individual", channel, snr, None)
               for profile in ("1m", "2m") for channel in ("awgn", "multipath") for snr in (10, 20, 30)]
    sweep = dict(schema="fireball.bench.sweep.v1", trials_per_point=2, rows=[], summary=[])
    for key in points:
        row = measurement(*key)
        for i in range(2):
            seed = 42 + 65536 * i
            sweep["rows"].append(dict(row, trial=i, forward_seed=seed, return_seed=seed + 2**31,
                                      forward_attempts=1, return_attempts=1, failed_leg=""))
        point = {k: row[k] for k in ("profile", "channel", "workload", "snr_db", "mcs", "payload_bytes")}
        point.update(trials=2, verified=2, failed=0, retries=0, first_try=2, failed_forward=0, failed_return=0,
                     median_payload_bps=row["payload_bps"], median_payload_kB_s=row["payload_kB_s"],
                     min_payload_bps=row["payload_bps"], max_payload_bps=row["payload_bps"],
                     median_seconds=row["seconds"])
        sweep["summary"].append(point)
    return cases, sweep


def test_report_round_trips_both_datasets_and_escapes_script_boundary(report, inputs):
    cases, sweep = inputs
    cases["versions"]["fixture"] = "Example </script> <draft> • 8 KiB"
    html = report.render(cases, sweep)
    assert len(cases["rows"]) == 38 and len(sweep["summary"]) == 16
    assert "__VERIFIED_RESULTS__" not in html and "Example </script>" not in html
    tag = '<script id="source" type="application/json">'
    assert html.count(tag) == 1
    embedded = html.split(tag, 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == {"cases": cases, "sweep": sweep}


@pytest.mark.parametrize("field,value", [
    ("verified", False), ("seconds", float("inf")), ("seconds", 0),
    ("network_receipts", 0), ("forward_s", 0), ("link_receipt_s", .01),
    ("turnaround_s", 0), ("payload_bps", 400), ("payload_kB_s", 99), ("wire_bytes", 1),
    ("attempts", 0), ("scope", "one_way"),
])
def test_rejects_unverified_or_inconsistent_confirmed_delivery(report, inputs, field, value):
    cases, sweep = inputs
    row = next(row for row in cases["rows"] if row["workload"] == "mail")
    row[field] = value
    with pytest.raises(ValueError):
        report.render(cases, sweep)


def test_rejects_binary_kib_per_second_in_decimal_packet_field(report, inputs):
    cases, sweep = inputs
    packet = next(row for row in cases["rows"] if row["scope"] == "one_way")
    packet["packet_kB_s"] = packet["packet_bps"] / 8192
    with pytest.raises(ValueError):
        report.checked(cases, sweep)


def test_rejects_duplicate_case_even_when_row_count_is_unchanged(report, inputs):
    cases, sweep = inputs
    cases["rows"][0] = dict(cases["rows"][1])
    with pytest.raises(ValueError):
        report.checked(cases, sweep)


@pytest.mark.parametrize("field", ["verified", "first_try", "retries", "median_payload_bps",
                                    "median_payload_kB_s", "median_seconds"])
def test_summary_must_match_individual_trials(report, inputs, field):
    cases, sweep = inputs
    sweep["summary"][-1][field] += 1
    with pytest.raises(ValueError):
        report.checked(cases, sweep)


def test_rejects_reusing_outbound_seed_for_receipt(report, inputs):
    cases, sweep = inputs
    row = sweep["rows"][0]
    row["return_seed"] = row["forward_seed"]
    with pytest.raises(ValueError):
        report.checked(cases, sweep)


def test_rejects_duplicate_summary_masking_a_missing_setting(report, inputs):
    cases, sweep = inputs
    sweep["summary"][0] = dict(sweep["summary"][1])
    with pytest.raises(ValueError):
        report.checked(cases, sweep)


@pytest.mark.parametrize("change", ["repeat", "swap", "global_repeat"])
def test_seed_mapping_is_paired_per_trial_across_settings(report, inputs, change):
    cases, sweep = inputs
    rows = sweep["rows"]
    # Leave the overall set of seed pairs intact for the first two cases.
    for field in ("forward_seed", "return_seed"):
        if change == "repeat":
            rows[1][field] = rows[0][field]
        elif change == "swap":
            rows[0][field], rows[1][field] = rows[1][field], rows[0][field]
        else:
            for row in rows:
                row[field] = rows[0][field]
    with pytest.raises(ValueError):
        report.checked(cases, sweep)


def test_order_does_not_determine_trial_pairing(report, inputs):
    cases, sweep = inputs
    sweep["rows"][0], sweep["rows"][1] = sweep["rows"][1], sweep["rows"][0]
    sweep["summary"].reverse()
    assert report.checked(cases, sweep)["sweep"] == sweep
