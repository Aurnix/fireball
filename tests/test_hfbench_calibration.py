"""Real WAV containers and synthetic signal paths. No device I/O."""
import base64
import io
import json
import sys
import wave

import numpy as np
import pytest
from scipy import signal

from hf_ai_modem.hfbench import AUDIO_FS, audio, calibrate


@pytest.fixture(scope="module")
def reference():
    raw = calibrate.generate()
    channels, rate = audio.parse_wav(raw)
    assert rate == AUDIO_FS
    assert channels.shape == (6*AUDIO_FS, 1)
    return channels[:, 0].astype(float)/32768


def _wav(samples, rate=AUDIO_FS):
    pcm = np.clip(np.rint(samples*32768), -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1 if pcm.ndim == 1 else 2, 2, rate, len(pcm), "NONE", "not compressed"))
        f.writeframes(pcm.tobytes())
    return out.getvalue()


def _offset(x, ppm, hz):
    # Independently change whole-file duration and translate positive frequencies.
    n = round(len(x)/(1 + ppm*1e-6))
    y = signal.hilbert(signal.resample(x, n))
    shifted = (y*np.exp(2j*np.pi*hz*np.arange(n)/AUDIO_FS)).real
    return shifted, (len(x)/n-1)*1e6


def test_reference_duration_level_repeatability_and_unity_response(reference):
    assert _wav(reference) == calibrate.generate()
    assert np.max(np.abs(reference)) < .2
    assert np.all(reference[:AUDIO_FS//2] == 0) and np.all(reference[-AUDIO_FS//2:] == 0)
    result = calibrate.analyze(_wav(reference))
    assert result["guidance"] == []
    assert result["first_marker_s"] == pytest.approx(.5, abs=.0002)
    assert abs(result["carrier_hz"]) < .001 and abs(result["clock_ppm"]) < .01
    assert result["tracked_tones"] == 28 and result["tone_to_residual_db"] > 65
    assert [r["hz"] for r in result["response"]] == list(range(300, 3001, 100))
    assert abs(result["midband_gain_db"]) < .01 and result["ripple_db"] < .01
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("hz", "ppm", "pad"), [
    (12.312, 37, 1839), (-16.2, -87, 103093), (31.3, 190, 194107), (-34.1, -213, 0),
])
def test_offset_skew_noise_unknown_level_and_delay(reference, hz, ppm, pad):
    y, actual_ppm = _offset(reference, ppm, hz)
    y = np.pad(.41*y, (pad, 6543))
    y += np.random.default_rng(21).normal(0, .007, len(y))
    r = calibrate.analyze(_wav(y))
    assert r["first_marker_s"] == pytest.approx(.5/(1+actual_ppm*1e-6) + pad/AUDIO_FS, abs=.0003)
    assert r["carrier_hz"] == pytest.approx(hz, abs=.008)
    assert r["clock_ppm"] == pytest.approx(actual_ppm, abs=1.5)
    assert r["midband_gain_db"] == pytest.approx(20*np.log10(.41), abs=.1)
    assert r["ripple_db"] < .35
    notes = " ".join(r["guidance"])
    assert ("frequency error" in notes) == (abs(hz) > 15)
    assert ("sample-rate error" in notes) == (abs(ppm) > 50)


def test_tilt_and_weak_edge_in_second_44100_channel(reference):
    f = np.fft.rfftfreq(len(reference), 1/AUDIO_FS)
    gain = np.interp(f, [300, 3000], [-8., 2.])
    filtered = np.fft.irfft(np.fft.rfft(reference)*10**(gain/20))
    right = signal.resample_poly(filtered, 147, 160)
    left = np.random.default_rng(68).normal(0, .09, len(right))
    r = calibrate.analyze(_wav(np.column_stack([left, right]), 44100))
    assert r["input_channel"] == 2 and r["input_rate_hz"] == 44100
    assert r["weakest_hz"] == 300 and r["ripple_db"] == pytest.approx(10, abs=.05)
    assert r["midband_gain_db"] == pytest.approx(-3, abs=.04)
    assert r["response"][0]["relative_db"] == pytest.approx(-5, abs=.03)
    assert r["response"][-1]["relative_db"] == pytest.approx(5, abs=.03)
    assert any("Passband" in note for note in r["guidance"])


def test_rails_headroom_low_input_and_stereo_choice(reference):
    clipped = calibrate.analyze(_wav(7*reference))
    assert clipped["clipped_samples"] > 0
    assert any("full scale" in msg for msg in clipped["guidance"])
    high = calibrate.analyze(_wav(4*reference))
    assert not high["clipped_samples"] and any("headroom" in msg for msg in high["guidance"])
    low = calibrate.analyze(_wav(.03*reference))
    assert any("Low receive" in msg for msg in low["guidance"])
    stereo = calibrate.analyze(_wav(np.column_stack([reference, 7*reference])))
    assert stereo["input_channel"] == 1 and not stereo["clipped_samples"]


def test_unstable_fit_warning_for_real_noise_energy(reference):
    noisy = reference + np.random.default_rng(45).normal(0, .05, len(reference))
    r = calibrate.analyze(_wav(noisy))
    assert 10 < r["tone_to_residual_db"] < 20
    assert any("unstable" in msg for msg in r["guidance"])


@pytest.mark.parametrize("kind", [
    "silence", "noise", "tone", "markers", "single", "off grid", "cut", "too short",
])
def test_refuses_unrelated_audio_or_incomplete_pair(reference, kind):
    x = reference.copy()
    if kind == "silence":
        x[:] = 0
    elif kind == "noise":
        x = np.random.default_rng(4).normal(0, .08, len(x))
    elif kind == "tone":
        x = .1*np.sin(2*np.pi*1000*np.arange(len(x))/AUDIO_FS)
    elif kind == "markers":
        x[AUDIO_FS:-AUDIO_FS] = 0
    elif kind in ("single", "off grid"):
        hz = 1000 if kind == "single" else 1050
        x[AUDIO_FS:-AUDIO_FS] = .1*np.sin(2*np.pi*hz*np.arange(4*AUDIO_FS)/AUDIO_FS)
    elif kind == "cut":
        x[5*AUDIO_FS:] = 0
    else:
        x = x[:AUDIO_FS]
    with pytest.raises(ValueError, match="Calibration not found"):
        calibrate.analyze(_wav(x))


def test_cli_no_overwrite_and_json(tmp_path, capsys):
    dest = tmp_path / "calibration.wav"
    create = ["generate", "--output", str(dest), "--json"]
    assert calibrate.main(create) == 0
    assert json.loads(capsys.readouterr().out)["seconds"] == 6
    assert calibrate.main(["analyze", "--input", str(dest), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tracked_tones"] == 28
    assert calibrate.main(["analyze", "--input", str(dest)]) == 0
    assert "Audio response" in capsys.readouterr().out
    dest.write_bytes(b"keep this file")
    assert calibrate.main(create) == 2 and "error" in json.loads(capsys.readouterr().out)
    assert dest.read_bytes() == b"keep this file"
    assert calibrate.main(["analyze", "--input", str(dest), "--json"]) == 2
    assert "error" in json.loads(capsys.readouterr().out)
    other = tmp_path / "bad.mp3"
    assert calibrate.main(["generate", "--output", str(other)]) == 2 and not other.exists()


def test_cli_json_bridge_uses_raw_stdin_without_temp_files(capsys, monkeypatch):
    assert calibrate.main(["generate", "--json"]) == 0
    inline = json.loads(capsys.readouterr().out)
    raw = base64.b64decode(inline.pop("wav_b64"), validate=True)
    assert raw == calibrate.generate()
    assert inline == dict(schema=calibrate.SCHEMA, operation="generate", seconds=6, sample_rate_hz=48000)
    pipe = io.TextIOWrapper(io.BytesIO(raw))
    monkeypatch.setattr(sys, "stdin", pipe)
    assert calibrate.main(["analyze", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == calibrate.analyze(raw)
    assert calibrate.main(["analyze", "--json"]) == 2  # empty pipe
    assert "error" in json.loads(capsys.readouterr().out)
    assert calibrate.main(["analyze"]) == 2
    assert calibrate.main(["generate"]) == 2
