"""Deterministic sweep bookkeeping tests. Actual modem trials run from the benchmark CLI."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def sweep(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import network_sweep
    return network_sweep


def test_matrix_pairs_seeds_and_keeps_direct_token_fixed(sweep):
    assert len(set(sweep.settings())) == 16
    values = [n for index in range(16) for n in sweep.seeds(index)]
    assert len(set(values)) == 32
    assert {n & 0xFFFF for n in values} == {42}
    assert 0 <= sweep.seeds(32767)[1] < 2**32
    for invalid in (-1, 32768, True):
        with pytest.raises(ValueError):
            sweep.seeds(invalid)


def test_hf_retries_and_fixed_envelopes_in_both_directions(sweep, monkeypatch):
    seeds = []

    def direct(raw, sender, peer, snr, seed, row, leg):
        seeds.append(seed)
        attempts = 2 if leg == "forward" else 1
        row[leg + "_attempts"] = attempts
        return raw, dict(verified=True, wire_bytes=len(raw), attempts=attempts, chunks=1,
                         transport_bytes=len(raw), seconds=2., mcs=4, receipts=1, receipt_s=.15,
                         tx_s=1.3, turnaround_s=.55, turnaround_ms=550, snr_db=snr)

    monkeypatch.setattr(sweep, "_direct", direct)
    a, b = [sweep.trial("hf", "awgn", 5, i) for i in range(2)]
    assert seeds == [*sweep.seeds(0), *sweep.seeds(1)]
    assert a["forward_sha256"] == b["forward_sha256"]
    assert a["return_sha256"] == b["return_sha256"]
    assert a["network_receipts"] == a["messages"] == 12
    assert a["verified"] and a["retries"] == 1 and a["attempts"] == 3
    assert a["payload_bps"] == a["payload_bytes"] * 8 / 4
    result = sweep.summarize([a, b])
    assert result["first_try"] == 0 and result["retries"] == 2


def test_failed_native_packet_retains_exhausted_attempts(sweep, monkeypatch):
    def send(self, *args, **kwargs):
        return False

    def fail(*args, **kwargs):
        daemon = SimpleNamespace(metrics=SimpleNamespace(packet_attempts=3))
        assert not sweep.radio.FireballDaemon.send_packet(daemon, "TEST2", b"", mcs=4)
        raise RuntimeError("Direct packet 1 was not acknowledged")

    monkeypatch.setattr(sweep.radio.FireballDaemon, "send_packet", send)
    monkeypatch.setattr(sweep.radio, "loopback", fail)
    result = sweep.trial("hf", "awgn", 5, 0)
    assert not result["verified"] and result["failed_leg"] == "forward"
    assert result["retries"] == 2 and result["attempts"] == result["forward_attempts"] == 3
    assert result["return_attempts"] == 0
    assert "payload_bps" not in result and "seconds" not in result
    assert "not acknowledged" in result["error"]
    assert "median_payload_bps" not in sweep.summarize([result])
    assert sweep.radio.FireballDaemon.send_packet is send


def test_bad_return_in_raw_csv_json_no_rate_or_median_bias(sweep, monkeypatch, tmp_path):
    def wide(raw, sender, peer, **kwargs):
        if kwargs["seed"] == sweep.seeds(1)[1]:
            raise RuntimeError("Wideband packet failed verification (CRC)")
        return raw, dict(verified=True, wire_bytes=len(raw), transport_bytes=len(raw),
                         attempts=1, chunks=1, seconds=.005, mcs="16qam",
                         occupied_hz=1000000, sample_rate_hz=1280000)

    monkeypatch.setattr(sweep.wide, "loopback", wide)
    monkeypatch.setattr(sweep, "settings", lambda: [("1m", "multipath", 20)])
    assert sweep.main(["--output", str(tmp_path), "--trials", "2"]) == 1
    result = json.loads((tmp_path / "sweep.json").read_text())
    passed, failed = result["rows"]
    assert passed["verified"] and not failed["verified"]
    assert failed["failed_leg"] == "return" and "CRC" in failed["error"]
    assert "payload_kB_s" not in failed
    assert passed["forward_sha256"] == failed["forward_sha256"]
    assert passed["return_sha256"] == failed["return_sha256"]
    group = result["summary"][0]
    assert group["trials"] == 2 and group["verified"] == group["failed_return"] == 1
    assert group["median_payload_kB_s"] == 819.2
    with (tmp_path / "sweep.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["payload_kB_s"] == "" and rows[1]["error"] == failed["error"]
