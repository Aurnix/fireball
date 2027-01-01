"""Offline command, persistence and reproducible matrix checks."""
import base64
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from hf_ai_modem.hfbench import __main__ as cli, frames, stream


def call(capsys, *args):
    status = cli.main([*map(str, args), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert status == 0, result
    return result


def test_cli_wav_receipt_and_no_overwrite(tmp_path, capsys):
    tx, ack, retry = [tmp_path/n for n in ("signal.wav", "reply.wav", "repair.wav")]
    opts = ("--frames", "2", "--mode", "ofdm64", "--seed", "51")
    sent = call(capsys, "generate", *opts, "--output", tx)
    assert tx.read_bytes()[:4] == b"RIFF" and "wav_b64" not in sent
    recv = call(capsys, "analyze", "--input", tx, "--mode", "ofdm64", "--reply-output", ack)
    assert "reply_b64" not in recv and recv["complete"]
    report = call(capsys, "receipt", *opts, "--input", ack, "--retry-output", retry)
    assert report["complete"] and not retry.exists()
    assert report["tag"] == recv["tag"] == sent["tag"]
    before = tx.read_bytes()
    assert cli.main(["generate", "--frames", "1", "--output", str(tx), "--json"]) == 2
    assert "error" in json.loads(capsys.readouterr().out) and tx.read_bytes() == before


def test_cli_base64_and_errors(capsys, tmp_path):
    r = call(capsys, "generate", "--frames", "1")
    assert base64.b64decode(r["wav_b64"])[:4] == b"RIFF"
    assert cli.main(["generate", "--frames", "0", "--json"]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    bad = tmp_path/"test.txt"
    assert cli.main(["generate", "--frames", "1", "--output", str(bad)]) == 2
    assert not bad.exists() and ".wav" in capsys.readouterr().err
    assert cli.main(["generate"]) == 2
    assert "--output" in capsys.readouterr().err
    assert cli.main(["analyze", "--json", "--input", str(bad)]) == 2
    assert "error" in json.loads(capsys.readouterr().out)


def test_cli_trial_and_raw_payload_include_no_source_text(tmp_path, capsys):
    path = tmp_path/"file.bin"
    data = b"local-raw-content-1234\x00\xff"*115
    path.write_bytes(data)
    r = call(capsys, "endurance", "--payload", path, "--channel", "stable", "--window", 3)
    assert r["received_tag"] == r["tag"] == stream._digest(data).hex()
    assert r["confirmed_bytes"] == len(data) and path.read_bytes() == data
    assert "local-raw-content" not in json.dumps(r) and str(path) not in json.dumps(r)
    assert cli.main(["trial", "--frames", "1", "--turnaround-ms", "0"]) == 0
    text = capsys.readouterr().out
    assert "scheduled" in text and "late" in text and "Data TX" in text


def test_charged_repair_pause_uses_no_fade_or_payload_knowledge(monkeypatch):
    read = frames.read_receipt
    attempts = []

    def lose_first(*args):
        attempts.append(1)
        return set() if len(attempts) == 1 else read(*args)

    monkeypatch.setattr(frames, "read_receipt", lose_first)
    r = stream.endurance(kib=1, min_retry_s=8, channel="stable", retries=1)
    assert r["complete"] and r["retry_frames"] == 1
    assert r["legs"][1]["start_s"] == pytest.approx(8.)
    assert r["repair_wait_s"] == pytest.approx(8. - r["legs"][0]["seconds"])
    assert r["seconds"] == pytest.approx(sum(t["seconds"]+t["repair_wait_s"] for t in r["legs"]))
    assert r["goodput_bps"] == pytest.approx(8192/r["seconds"])
    with pytest.raises(ValueError):
        stream.endurance(min_retry_s=31)


def bench():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("hf_sustain", root/"benchmarks"/"hf_sustain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sweep_pairs_seeds_and_retains_zero_success(tmp_path):
    module = bench()
    assert len(module.study_cases()) == len(set(module.study_cases())) == 90
    directory = tmp_path/"test"
    assert module.main(["--frames", "1", "--retries", "0", "--seed", "22", "--trials", "2",
                        "--case", "ofdm256:stable:35", "--case", "ofdm256:awgn:0",
                        "--output", str(directory)]) == 0
    result = json.loads((directory/"sweep.json").read_text("utf-8"))
    rows = result["rows"]
    assert [r["seed"] for r in rows] == [22, 23, 22, 23]
    assert not any("observations" in r or "rounds" in r for r in rows)
    assert [row["complete"] for row in rows] == [True, True, False, False]
    assert len((directory/"runs.jsonl").read_text().splitlines()) == 4
    tables = list(csv.DictReader((directory/"summary.csv").read_text().splitlines()))
    assert float(tables[1]["goodput_bps"]) == 0 and float(tables[1]["seconds"]) > 0
    mixed, = module.summarize([rows[0], {**rows[2], "channel": "stable", "snr_db": 35}])
    assert mixed["goodput_bps"] == pytest.approx(rows[0]["confirmed_bytes"]*8 /
                                                 (rows[0]["seconds"]+rows[2]["seconds"]))


@pytest.mark.parametrize("args", [
    ["--trials", "0"], ["--case", "ofdm256:abc:3"], ["--case", "ofdm256:stable:nan"],
    ["--case", "sc64:stable:30", "--case", "sc64:stable:30"],
    ["--trials", "2", "--seed", str(2**31-1)],
])
def test_bad_sweeps_do_not_run(args, tmp_path):
    with pytest.raises(SystemExit):
        bench().main(["--output", str(tmp_path/"result"), *args])
    assert not (tmp_path/"result").exists()
