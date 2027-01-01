"""No microphones or real audio devices are accessed by these tests."""
from contextlib import contextmanager
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from hf_ai_modem.hfbench import audio, record


class FakeAudio:
    class CallbackStop(Exception):
        pass

    class CallbackAbort(Exception):
        pass

    class PortAudioError(Exception):
        pass

    def __init__(self):
        self.data = None
        self.checked = []
        self.opened = []
        self.events = {}
        self.closed = False

    def query_devices(self):
        return [dict(name=f"Input {i}", hostapi=0, max_input_channels=n, default_samplerate=48000)
                for i, n in enumerate((0, 2, 1))]

    def query_hostapis(self):
        return [dict(name="Mock host")]

    def check_input_settings(self, **opts):
        self.checked.append(opts)

    @contextmanager
    def InputStream(self, *, callback, finished_callback, blocksize, latency, **opts):
        assert blocksize == 0 and latency == "high"
        assert self.checked[-1] == opts
        self.opened.append(opts)
        try:
            # Irregular size and an overlong last block exercise exact trimming.
            for i in range(0, len(self.data), 997):
                a = self.data[i:i + 997]
                state = self.events.get(i // 997, "")
                status = SimpleNamespace(input_overflow=state == "overflow", input_underflow=state == "underflow")
                callback(a, len(a), None, status)
        except (self.CallbackStop, self.CallbackAbort):
            pass
        finished_callback()
        try:
            yield
        finally:
            self.closed = True


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    backend = FakeAudio()
    monkeypatch.setitem(sys.modules, "sounddevice", backend)
    return backend


def _args(path):
    return ["--record", "--confirm", "--device", "1", "--seconds", "1", "--output", str(path), "--json"]


def test_listing_and_preflight_never_open_stream(fake, capsys):
    assert record.main(["--list", "--json"]) == 0
    assert [d["device"] for d in json.loads(capsys.readouterr().out)["devices"]] == [1, 2]
    assert not fake.checked and not fake.opened
    assert record.main(["--check", "--device", "1", "--channel", "right", "--rate", "44100"]) == 0
    assert "Driver supports" in capsys.readouterr().out
    assert fake.checked == [dict(device=1, channels=2, samplerate=44100, dtype="int16")]
    for device in ("0", "2", "3"):
        assert record.main(["--check", "--device", device, "--channel", "left"]) == 2
    assert len(fake.checked) == 1 and not fake.opened


@pytest.mark.parametrize("remove,replace", [
    ("--record", None), ("--confirm", None), ("--confirm", "--conf"),
    ("--device", None), ("1", "-1"), ("--seconds", None), ("--output", None),
    ("--record", "--list"), ("--record", "--check"),
])
def test_missing_confirmation_or_invalid_options_stop_before_import(
        tmp_path, monkeypatch, fake, remove, replace):
    monkeypatch.setattr(record, "_backend", lambda: pytest.fail("Device query before validation"))
    path = tmp_path / "should-never-exist.wav"
    opts = _args(path)
    i = opts.index(remove)
    size = 2 if remove in ("--device", "--seconds", "--output") else 1
    opts[i:i + size] = [replace] if replace is not None else []
    assert record.main(opts) == 2
    assert not path.exists()


@pytest.mark.parametrize("key,value", [
    ("--seconds", "0"), ("--seconds", "121"), ("--seconds", "nan"), ("--seconds", "0.25"),
    ("--channel", "both"), ("--rate", "32000"), ("--output", "capture.mp3"),
])
def test_invalid_limits(tmp_path, monkeypatch, key, value):
    monkeypatch.setattr(record, "_backend", lambda: pytest.fail("Should not import the device library"))
    args = _args(tmp_path / "test.wav")
    if key in args:
        args[args.index(key) + 1] = value
    else:
        args.extend([key, value])
    assert record.main(args) == 2


def test_existing_recording_is_never_replaced(fake, tmp_path):
    path = tmp_path / "saved.wav"
    path.write_bytes(b"previous")
    assert record.main(_args(path)) == 2
    assert path.read_bytes() == b"previous"
    assert not fake.checked and not fake.opened


def test_missing_audio_backend(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    assert record.main(["--list", "--json"]) == 2
    assert "PortAudio" in json.loads(capsys.readouterr().out)["error"]


def test_unsupported_device_format(tmp_path, fake, monkeypatch):
    def reject(**kwargs):
        raise fake.PortAudioError("invalid sample rate")

    monkeypatch.setattr(fake, "check_input_settings", reject)
    path = tmp_path / "test.wav"
    assert record.main(_args(path)) == 2
    assert not fake.opened and not path.exists()


@pytest.mark.parametrize("rate,channel,lane,total", [
    (44100, "mono", 0, 1), (48000, "left", 0, 2), (44100, "right", 1, 2),
])
def test_capture_exact_audio(tmp_path, fake, capsys, rate, channel, lane, total):
    path = tmp_path / "radio capture.WAV"
    fake.data = np.random.default_rng(72).integers(-14000, 14000, (rate + 300, total), dtype=np.int16)
    args = _args(path) + ["--channel", channel, "--rate", str(rate)]
    assert record.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frames"] == rate and result["channel"] == channel
    assert result["schema"] == record.SCHEMA and result["ok"] and not result["guidance"]
    assert fake.closed and len(fake.opened) == 1
    pcm, fs = audio.parse_wav(path.read_bytes())
    assert pcm.shape == (rate, 1) and fs == rate
    np.testing.assert_array_equal(fake.data[:rate, lane], pcm[:, 0])


def test_hf_capture_round_trip(tmp_path, fake, capsys):
    import base64
    import math

    from hf_ai_modem.hfbench import link

    tx = link.generate(mode="ofdm64", frames=2, seed=724)
    pcm, rate = audio.parse_wav(base64.b64decode(tx["wav_b64"]))
    seconds = math.ceil(len(pcm) / rate)
    fake.data = np.zeros((rate * seconds, 2), dtype=np.int16)
    fake.data[:len(pcm), 1] = pcm[:, 0]
    path = tmp_path / "capture.wav"
    args = _args(path) + ["--channel", "right"]
    args[args.index("--seconds") + 1] = str(seconds)
    assert record.main(args) == 0
    rx = link.analyze(path.read_bytes(), mode="ofdm64")
    assert rx["complete"] and rx["tag"] == tx["tag"] and rx["recovered_bytes"] == tx["payload_bytes"]


def test_bad_status_saved_for_diagnosis(tmp_path, fake, capsys):
    path = tmp_path / "troubled.wav"
    fake.data = np.zeros((48000, 1), dtype=np.int16)
    fake.data[200:202, 0] = [-32768, 32767]
    fake.events = {1: "overflow", 2: "underflow", 3: "overflow"}
    assert record.main(_args(path)) == 3
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and result["overflow_blocks"] == 2 and result["underflow_blocks"] == 1
    assert result["clipped_samples"] == 2 and result["peak_dbfs"] == pytest.approx(0)
    assert len(result["guidance"]) == 2 and path.is_file()


@pytest.mark.parametrize("level,expected", [(0, 3), (12, 0), (30000, 0)])
def test_level_guidance(tmp_path, fake, capsys, level, expected):
    fake.data = np.full((48000, 1), level, dtype=np.int16)
    assert record.main(_args(tmp_path / "level.wav")) == expected
    result = json.loads(capsys.readouterr().out)
    assert result["guidance"] and np.isfinite(result["rms_dbfs"])


def test_short_and_malformed_inputs(tmp_path, fake):
    path = tmp_path / "missing.wav"
    for data in [np.zeros((5000, 1), dtype=np.int16), np.zeros((48000, 2), dtype=np.int16)]:
        fake.data = data
        assert record.main(_args(path)) == 2
        assert not path.exists() and fake.closed


def test_timeout_closes_input(tmp_path, fake, monkeypatch):
    fake.data = np.empty((0, 1), dtype=np.int16)
    monkeypatch.setattr(record, "Event", lambda: SimpleNamespace(set=lambda: None, wait=lambda timeout: False))
    path = tmp_path / "timeout.wav"
    assert record.main(_args(path)) == 2
    assert not path.exists() and fake.closed


def test_longest_recording_fits_analyzer_limit(tmp_path, fake):
    path = tmp_path / "long.wav"
    # Broadcast a small repeating pattern to avoid a second large test buffer.
    samples = 120 * 48000
    fake.data = np.broadcast_to(np.array([1000], dtype=np.int16), (samples, 1))
    args = _args(path)
    args[args.index("--seconds") + 1] = "120"
    assert record.main(args) == 0
    assert path.stat().st_size == 44 + 2 * samples < audio.MAX_WAV
    pcm, rate = audio.parse_wav(path.read_bytes())
    assert rate == 48000 and len(pcm) == samples


def test_cancellation_and_output_race(tmp_path, fake, monkeypatch):
    path = tmp_path / "late.wav"
    fake.data = np.full((48000, 1), 3200, dtype=np.int16)

    def cancel(timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr(record, "Event", lambda: SimpleNamespace(set=lambda: None, wait=cancel))
    assert record.main(_args(path)) == 130 and fake.closed and not path.exists()

    def collision(timeout):
        path.write_bytes(b"another recording")
        return True

    monkeypatch.setattr(record, "Event", lambda: SimpleNamespace(set=lambda: None, wait=collision))
    assert record.main(_args(path)) == 2 and path.read_bytes() == b"another recording"
