"""Provisional sender-side counters for live monitoring, never a delivery claim."""
import json
import math

import pytest

from hf_ai_modem.hfbench import __main__ as cli, stream


def _check(events, report):
    assert events
    last = events[-1]
    for k in ("attempts", "frames", "retry_frames", "confirmed_frames", "payload_bytes",
              "confirmed_bytes", "goodput_bps", "seconds"):
        assert last[k] == report[k]
    for turn, row in enumerate(events, 1):
        assert row["schema"] == "fireball.hfbench.progress.v1"
        assert not {"tag", "received_tag", "complete", "file_b64", "wall_bps"}.intersection(row)
        assert row["turns"] == turn
        assert row["confirmed_frames"] <= min(row["frames"], row["attempts"])
        assert row["confirmed_bytes"] <= min(row["payload_bytes"], row["confirmed_frames"]*report["frame_bytes"])
        assert row["goodput_bps"] == 8*row["confirmed_bytes"]/row["seconds"]
        assert row["retry_frames"] == max(0, row["attempts"]-row["frames"])
        if turn > 1:
            previous = events[turn-2]
            for k in ("confirmed_bytes", "confirmed_frames", "pass_number", "retry_frames"):
                assert row[k] >= previous[k]
            assert row["seconds"] > previous["seconds"]
            assert 1 <= row["attempts"]-previous["attempts"] <= report["window"]


def test_separate_progress_stream_and_short_last_piece(capsys):
    assert cli.main(["endurance", "--mode", "sc256", "--channel", "awgn", "--snr", "40",
                     "--window", "24", "--kib", "42", "--progress", "--json"]) == 0
    io = capsys.readouterr()
    events = [json.loads(line) for line in io.err.splitlines()]
    report = json.loads(io.out)
    _check(events, report)
    assert [r["confirmed_bytes"] for r in events] == [24*1705, 42*1024]
    assert report["complete"] and report["ack_ok"] == 2
    assert cli.main(["endurance", "--kib", "1", "--json"]) == 0
    assert capsys.readouterr().err == ""


def test_progress_reissue_does_not_double_count_or_award_padding():
    events = []
    r = stream.endurance("ofdm256", kib=36, window=6, seed=31291, snr_db=32,
                         channel="skywave", impulses_per_s=2, min_retry_s=8, progress=events.append)
    _check(events, r)
    assert r["retry_frames"] > 0 and events[-1]["pass_number"] >= 2


def test_zero_byte_acknowledgment_timeout_and_repair_wait():
    events = []
    r = stream.endurance("ofdm256", kib=1, window=24, seed=3115, snr_db=0,
                         channel="awgn", retries=1, min_retry_s=8, progress=events.append)
    _check(events, r)
    assert r["confirmed_bytes"] == 0 and r["repair_wait_s"] > 0
    assert len(events) == 2 and math.isclose(events[1]["seconds"]-events[0]["seconds"], 8.)


@pytest.mark.parametrize("bad", [0, 25, 24.5, True])
def test_window_rejected_before_any_progress(bad):
    with pytest.raises(ValueError):
        stream.endurance(window=bad, progress=lambda _: pytest.fail("unexpected update"))
