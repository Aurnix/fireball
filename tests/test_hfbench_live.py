"""Check the listener without a signal-start cue or end-of-recording trigger."""
import numpy as np
import pytest

from hf_ai_modem.hfbench import AUDIO_FS, FS, MODES, audio, channel, frames as wire, link, live, stream


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lead_ms", [0, 100, 700, 1737])
def test_continuous_open_squelch_blind_arrivals(mode, lead_ms):
    data = wire.source(mode, 1, 91)
    burst = audio.to_pcm(wire.render(data, mode, [0]))
    lead = AUDIO_FS*lead_ms//1000
    expected = lead + len(burst)
    samples = np.pad(burst, (lead, AUDIO_FS))
    rx = wire.Receiver(mode)
    receiver = live.Listener(rx)
    step = AUDIO_FS//50
    for at in range(0, len(samples)-step, step):
        result = receiver.push(samples[at:at+step])
        if result:
            break
    assert result == (wire.tag(data), 1)
    assert expected <= at+step <= expected+2*step
    assert rx.verified(result)
    with pytest.raises(ValueError):
        receiver.push(np.zeros(step, np.int16))


@pytest.mark.parametrize("mode", MODES)
def test_stream_timing_uses_header_after_lost_final_frame(mode):
    data = wire.source(mode, 3, 4)
    iq = wire.render(data, mode, [0, 1, 2])
    iq[wire.GUARD+2*wire.codec(mode).samples(mode):] = 0
    pcm = np.pad(audio.to_pcm(iq), (1897, AUDIO_FS))
    rx = live.Listener(wire.Receiver(mode))
    for at in range(0, len(pcm)-997, 997):
        result = rx.push(pcm[at:at+997])
        if result:
            break
    assert result and rx.rx.groups[result].keys() == {0, 1}
    assert abs(at + 997 - (len(pcm)-AUDIO_FS)) < 1010


def test_idle_listener_is_bounded_and_stopping_input_is_not_permission_to_reply():
    listener = live.Listener(wire.Receiver("ofdm256"))
    for _ in range(30):
        assert listener.push(np.zeros(AUDIO_FS, np.int16)) is None
        assert listener.window.count-listener.window.origin < 3*AUDIO_FS
    assert not listener.window.finish()
    assert not listener.rx.groups
    with pytest.raises(ValueError):
        listener.push(np.zeros(100, np.int16))
    for invalid in (np.zeros(1920), np.zeros(0, np.int16),
                    np.zeros(AUDIO_FS+1, np.int16), np.zeros((100, 2), np.int16)):
        with pytest.raises(ValueError):
            live.Window("sc256").push(invalid)


def test_clock_rebuffering_retains_rate_phase_and_noise():
    x = np.pad(wire.render(wire.source("ofdm256", 1, 7), "ofdm256", [0]), 5000)
    options = dict(profile="drift", snr_db=30, seed=751, start_s=4400)
    raw = channel.apply(x, **options)
    buffered = channel.apply(x, burst_capture=True, **options)
    step = FS//25
    assert any(np.allclose(np.roll(raw, j*step)[2000:-2000], buffered[2000:-2000])
               for j in (-3, 3))
    assert wire.Receiver("ofdm256").ingest(buffered)


def test_selective_stream_file_repair_is_paid_and_padding_is_excluded(monkeypatch):
    original = link._path
    calls = 0

    def erase_second(*args, **kw):
        nonlocal calls
        result = original(*args, **kw)
        if not kw.get("reverse"):
            calls += 1
            if calls == 2:
                result[:] = 0
        return result

    monkeypatch.setattr(link, "_path", erase_second)
    payload = bytes(range(256))*20 + b"final!"
    report = stream.endurance(payload=payload, channel="stable", window=2, retries=1)
    assert report["frames"] == 3 and report["confirmed_bytes"] == len(payload)
    assert report["complete"] and report["tag"] == report["received_tag"]
    assert report["retry_frames"] == 1 and report["timeout_s"] > .5
    assert report["goodput_bps"] == pytest.approx(len(payload)*8/report["seconds"])
    assert report["legs"][1]["start_s"] == report["legs"][0]["seconds"]
    assert report["seconds"] == pytest.approx(sum(report[f] for f in ("data_s", "ack_s", "turn_s", "timeout_s")))
    assert report["wall_bps"] is None and report["max_clip_pct"] == 0


def test_unconfirmed_file_remains_incomplete_even_if_all_data_arrived(monkeypatch):
    monkeypatch.setattr(wire, "read_receipt", lambda *args: set())
    r = stream.endurance(kib=1, channel="stable", retries=1)
    assert r["retry_frames"] == 1 and r["missing"] == [0]
    assert not r["complete"] and r["received_tag"] is None
    assert r["confirmed_bytes"] == r["goodput_bps"] == r["completed_bps"] == 0


class FakeClock:
    """A deterministic scheduler for testing late replies without wall sleeps."""
    now = 0.

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.now += seconds


@pytest.mark.parametrize("delay,complete", [(0, True), (.4, True), (1., False)])
def test_paced_receiver_honors_second_turn_and_rejects_expired_acks(monkeypatch, delay, complete):
    fake = FakeClock()
    monkeypatch.setattr(live, "time", fake)
    monkeypatch.setattr(link, "time", fake)
    monkeypatch.setattr(stream, "time", fake)
    original = wire.Receiver.reply

    def reply(*args, **kw):
        fake.now += delay
        return original(*args, **kw)

    monkeypatch.setattr(wire.Receiver, "reply", reply)
    r = stream.endurance(kib=1, retries=0, channel="stable", realtime=True)
    assert r["complete"] is complete and r["expired_replies"] == int(not complete)
    assert r["late_replies"] == int(delay > .275)
    assert r["wall_s"] >= r["seconds"] + max(0., delay-.275) - 1.e-7
    assert r["wall_bps"] <= r["goodput_bps"] + 1.e-6
    if not complete:
        assert r["timeout_s"] >= .25 and r["wall_bps"] == 0


def test_reassembly_enforces_offsets_file_id_padding_and_digest():
    data = b"aaaaaZ"
    ident = stream._digest(data)
    a, b = (stream._pack(data, ident, 5, i) for i in range(2))
    f = stream._File(5)
    f.accept(b)
    f.accept(b)
    assert f.result() is None
    for invalid in (a[:-1], a[:2]+bytes(4)+a[6:], stream._pack(b"123456", b"A"*16, 5, 0),
                    b[:-1]+b"X", b[:-5]+b"a"+bytes(4)):
        with pytest.raises(ValueError):
            f.accept(invalid)
    f.accept(a[:-1]+b"y")
    with pytest.raises(RuntimeError, match="digest"):
        f.result()


@pytest.mark.parametrize("bad", [
    dict(kib=0), dict(kib=1025), dict(kib=True), dict(seed=-2), dict(retries=4), dict(window=0),
    dict(payload=b""), dict(payload=bytes(stream.MAX_BYTES+1)), dict(payload=123),
])
def test_bound_session_inputs(bad):
    with pytest.raises(ValueError):
        stream.endurance(**bad)
