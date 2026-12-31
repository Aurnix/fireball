"""Exercise the benchmark accounting with generated traffic and no audio devices."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("bench_network", Path(__file__).parents[1] / "benchmarks/bench_network.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def fake_hf(data, sender, peer, **opts):
    return data, dict(wire_bytes=len(data), transport_bytes=len(data), verified=True, chunks=1,
                      attempts=2, seconds=2., receipt_s=.15, tx_s=1.30, turnaround_s=.55,
                      mcs=10, receipts=1, snr_db=opts["snr_db"], turnaround_ms=opts["turnaround_ms"])


def test_matched_traffic_reuses_identical_ids_and_counts_reverse_legs(monkeypatch):
    monkeypatch.setattr(bench.radio, "loopback", fake_hf)
    individual = bench.trial("dm12", "individual", "hf", 20, 550)
    grouped = bench.trial("dm12", "batch", "hf", 20, 550)
    assert grouped == bench.trial("dm12", "batch", "hf", 20, 550)
    assert grouped["payload_bytes"] == individual["payload_bytes"]
    assert grouped["transport_bytes"] < individual["transport_bytes"]
    assert grouped["wire_bytes"] == individual["wire_bytes"]
    for row, transfers in ((individual, 24), (grouped, 2)):
        assert row["verified"] and row["network_receipts"] == 12
        assert row["retries"] == row["transfers"] == row["link_receipts"] == transfers
        assert row["attempts"] == transfers * 2
        assert row["seconds"] == row["forward_s"] + row["receipt_exchange_s"] == transfers * 2
        assert row["wire_bytes"] == row["forward_wire_bytes"] + row["receipt_wire_bytes"]
        assert row["payload_bps"] == row["payload_bytes"] * 8 / row["seconds"]
        assert row["payload_kB_s"] == pytest.approx(row["payload_bps"] / 8000)
        assert "packet_bps" not in row


def test_identical_file_sizes_count_uncompressed_attachment_bytes(monkeypatch):
    monkeypatch.setattr(bench.radio, "loopback", fake_hf)
    raw, repeats = [bench.trial(name, "individual", "hf", 20, 550) for name in ("random4k", "repeat4k")]
    assert raw["payload_bytes"] == repeats["payload_bytes"] == 4096
    assert raw["wire_bytes"] > repeats["wire_bytes"]


def test_failed_receipt_never_gets_a_delivery_rate(monkeypatch, tmp_path):
    def corrupt(data, sender, peer, **opts):
        _, stats = fake_hf(data, sender, peer, **opts)
        return (data if sender == bench.SOURCE else data[:-1]), stats

    monkeypatch.setattr(bench.radio, "loopback", corrupt)
    monkeypatch.setattr(bench, "matrix", lambda _: [("mail", "individual", "hf", 20, 550)])
    assert bench.main(["--output", str(tmp_path)]) == 1
    failed = json.loads((tmp_path / "network.json").read_text())["rows"][0]
    assert not failed["verified"] and "not verified" in failed["error"]
    assert "payload_bps" not in failed
    with (tmp_path / "network.csv").open(newline="") as f:
        assert next(csv.DictReader(f))["error"] == failed["error"]


def test_actual_iq_separates_one_way_packet_and_confirmed_file():
    packet, mail = [bench.trial("random8k", mode, "1m", 20) for mode in ("packet", "individual")]
    assert packet["verified"] and mail["verified"]
    assert packet["payload_bytes"] == mail["payload_bytes"] == 8192
    assert packet["packet_bps"] > mail["payload_bps"]
    assert "packet_bps" not in mail and "payload_bps" not in packet
    assert "network_receipts" not in packet and mail["network_receipts"] == 1
