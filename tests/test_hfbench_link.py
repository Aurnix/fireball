"""End-to-end bidirectional waveform and airtime accounting checks."""
import json
import math

import numpy as np
import pytest

from hf_ai_modem.hfbench import FS, MODES, frames as wire, link, ofdm


def interfere(monkeypatch, forward=(), reverse=()):
    calls = {True: 0, False: 0}
    physical = link._path

    def path(*args, **kw):
        back = kw.get("reverse", False)
        calls[back] += 1
        y = physical(*args, **kw)
        if calls[back] in (reverse if back else forward):
            y[:] = 0
        return y

    monkeypatch.setattr(link, "_path", path)
    return calls


@pytest.mark.parametrize("mode", MODES)
def test_measured_link_clock_and_payload_accounting(mode):
    r = link.trial(mode, frames=6, window=3, snr_db=35, seed=410)
    assert r["complete"] and r["recovered_frames"] == r["confirmed_frames"] == 6
    assert r["retry_frames"] == 0 and r["attempts"] == 6 and r["ack_ok"] == 2
    assert r["data_s"] >= (6*wire.codec(mode).samples(mode) + 4*wire.GUARD)/FS - 1.e-9
    assert r["ack_s"] == pytest.approx(2*(ofdm.samples("ack")+2*wire.GUARD)/FS)
    assert r["turn_s"] == 1.1 and r["timeout_s"] == 0
    assert r["seconds"] == pytest.approx(sum(r[x] for x in ("data_s", "turn_s", "ack_s", "timeout_s")))
    assert r["seconds"] == pytest.approx(sum(t["seconds"] for t in r["rounds"]))
    assert r["goodput_bps"] == pytest.approx(8*6*wire.size(mode)/r["seconds"])
    assert r["serial_bps"] == pytest.approx(8*r["confirmed_bytes"]/(r["seconds"]+r["cpu_s"]))
    assert r["adjusted_bps"] <= r["goodput_bps"]
    assert r["reply_clip_pct"] == r["clip_pct"] == 0
    assert 2350 < r["reply_occupied_99_hz"] < 2700 and r["reply_outside_db"] < -45
    assert json.loads(json.dumps(r, allow_nan=False)) == r


def test_lost_first_receipt_is_repaired_by_cumulative_audio_before_retries(monkeypatch):
    calls = interfere(monkeypatch, reverse={1})
    r = link.trial(frames=4, window=2)
    assert calls == {True: 2, False: 2}
    assert r["complete"] and r["attempts"] == 4 and r["ack_ok"] == 1
    assert [t["confirmed"] for t in r["rounds"]] == [0, 4]
    assert r["timeout_s"] == pytest.approx(.25)


def test_last_receipt_lost_sends_only_the_outstanding_positions(monkeypatch):
    calls = interfere(monkeypatch, reverse={2})
    r = link.trial(frames=4, window=2)
    assert calls == {True: 3, False: 3}
    assert [s["indices"] for s in r["rounds"]] == [[0, 1], [2, 3], [2, 3]]
    assert r["rounds"][-1]["received"] == 0 and r["rounds"][-1]["confirmed"] == 2
    assert r["complete"] and r["confirmed_bytes"] == 4*wire.size(r["mode"])


def test_no_success_if_every_receipt_is_lost(monkeypatch):
    interfere(monkeypatch, reverse={1, 2})
    r = link.trial(frames=1, retries=1)
    assert r["recovered_frames"] == 1 and r["confirmed_frames"] == 0
    assert not r["complete"] and r["goodput_bps"] == r["completed_bps"] == 0
    assert r["attempts"] == r["ack_attempts"] == 2 and r["timeout_s"] == .5


def test_missing_header_causes_no_reply_but_charges_full_receiver_slot(monkeypatch):
    calls = interfere(monkeypatch, forward={1})
    r = link.trial(frames=2, retries=0)
    assert calls == {False: 1, True: 0}
    assert r["ack_s"] == 0 and r["reply_occupied_99_hz"] is None
    assert not r["complete"] and not r["confirmed_frames"]
    assert r["timeout_s"] == pytest.approx((ofdm.samples("ack")+2*wire.GUARD)/FS + .25)


def test_partial_transfer_has_distinct_confirmed_and_completed_rates(monkeypatch):
    interfere(monkeypatch, forward={2})
    r = link.trial(frames=3, window=2, retries=0, turnaround_ms=0)
    assert not r["complete"] and r["confirmed_frames"] == 2
    assert r["completed_bps"] == 0 < r["goodput_bps"]
    assert r["response_overrun_s"] > 0 and r["adjusted_bps"] < r["goodput_bps"]
    assert r["late_replies"] == 1


def test_unsent_positions_are_never_credited(monkeypatch):
    monkeypatch.setattr(wire, "read_receipt", lambda *args: {42})
    r = link.trial(frames=1, retries=0)
    assert r["recovered_frames"] == 1 and r["goodput_bps"] == 0


def test_truth_is_checked_after_receipt_without_crediting_wrong_bytes(monkeypatch):
    process = wire.Receiver.ingest

    def wrong(rx, *args):
        key = process(rx, *args)
        rx.groups[key][0] = b"corrupted"
        return key

    monkeypatch.setattr(wire.Receiver, "ingest", wrong)
    with pytest.raises(RuntimeError, match="did not agree"):
        link.trial(frames=1)


def test_no_receipt_for_wrong_digest_conflicts_or_empty_input():
    mode = "ofdm256"
    size = wire.size(mode)
    rx = wire.Receiver(mode)
    ident = wire.tag(bytes(size*2))

    def part(seq, byte):
        raw = wire._HEADER.pack(b"F1", 1, 2, seq, seq, 2, ident) + bytes([byte])*size
        return dict(start=seq*ofdm.samples(mode), payload=raw, cfo_hz=0., evm_pct=0.)

    key = rx.accept([part(0, 0)])
    assert key and not rx.verified(key)
    assert rx.accept([part(1, 3)]) is None
    assert key in rx.invalid and rx.best() == (b"", 0)
    with pytest.raises(ValueError, match="receipt"):
        rx.reply(key)
    rx = wire.Receiver(mode)
    assert rx.accept([part(0, 0), part(0, 1)]) is None and key in rx.invalid
    assert rx.accept([]) is None and not rx.verified(key)


def test_rejects_malformed_headers_indices_and_wrong_ack_mask():
    m = "ofdm256"
    data = wire.source(m, 3, 42)
    key = wire.tag(data)
    for indices in ([], [0, 0], [3], [-1], [True], [2, 1, 0, 2]):
        with pytest.raises(ValueError):
            wire.render(data, m, indices)
    for case in ((b"F2", 1, 3, 1, 1, 2), (b"F1", 2, 3, 1, 1, 2),
                 (b"F1", 1, 3, 3, 1, 2), (b"F1", 1, 3, 1, 2, 2),
                 (b"F1", 1, 3, 1, 1, 4), (b"F1", 1, 65, 1, 1, 4)):
        raw = wire._HEADER.pack(*case, key) + data[:wire.size(m)]
        assert wire.unpack(raw, m) is None
    tx = ofdm.encode(wire._ACK.pack(b"A1", 1, 3, key, 9), "ack")
    assert not wire.read_receipt(tx, m, key, 3)


def test_bitmap_top_position():
    data = wire.source("ofdm256", 64, 458)
    rx = wire.Receiver("ofdm256")
    key = rx.ingest(wire.render(data, "ofdm256", [0, 63]))
    assert key == (wire.tag(data), 64)
    assert wire.read_receipt(rx.reply(key), rx.mode, *key) == {0, 63}


@pytest.mark.parametrize("bad", [
    dict(mode="bad"), dict(frames=0), dict(frames=65), dict(frames=True), dict(seed=-1),
    dict(channel="invalid"), dict(seed=2**31), dict(window=0), dict(window=13), dict(retries=4),
    dict(turnaround_ms=-1), dict(turnaround_ms=3001), dict(snr_db=math.nan),
    dict(impulses_per_s=-.1), dict(impulses_per_s=51),
])
def test_rejects_invalid_settings(bad):
    with pytest.raises(ValueError):
        link.trial(**bad)


def test_strong_path_sustained_rate_counts_actual_feedback():
    r = link.trial("ofdm256", frames=24, window=8, channel="drift", snr_db=32, seed=7)
    assert r["complete"] and r["goodput_bps"] > 10_000
    assert r["seconds"] > 30 and r["ack_ok"] == 3
    assert r["payload_bytes"] == 46200 and r["turn_s"] == pytest.approx(1.65)
    assert r["max_sync_error_ms"] < 6
