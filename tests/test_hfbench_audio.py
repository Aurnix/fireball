"""Capture format boundaries, spectral limits and independent reply files."""
import base64
import io
import wave

import numpy as np
import pytest
from scipy import signal

from hf_ai_modem.hfbench import AUDIO_FS, FS, MODES, audio, frames as wire, link


def wav(pcm, rate=AUDIO_FS, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1 if pcm.ndim == 1 else pcm.shape[1], width, rate, 0, "NONE", "pcm"))
        f.writeframes(pcm.tobytes())
    return buf.getvalue()


def raw(field, result):
    return base64.b64decode(result[field], validate=True)


@pytest.mark.parametrize("mode", MODES)
def test_pcm_spectrum_levels_and_reverse_audio(mode):
    tx = link.generate(mode, 3, 99)
    assert tx["seconds"] == pytest.approx(3*tx["frame_s"]+1)
    assert tx["payload_bytes"] == 3*wire.size(mode)
    assert tx["clip_pct"] == 0 and -14 < tx["peak_dbfs"] < -2
    assert 2250 < tx["occupied_99_hz"] < 2700
    assert 300 < tx["occupied_low_hz"] < tx["occupied_high_hz"] < 3000
    assert tx["outside_db"] < -52
    rx = link.analyze(raw("wav_b64", tx), mode)
    assert rx["complete"] and rx["recovered_frames"] == 3
    assert rx["tag"] == tx["tag"] and rx["transfer_count"] == 1
    result = link.receipt(raw("reply_b64", rx), mode, 3, 99)
    assert result["complete"] and result["missing"] == [] and not result["retry_b64"]
    stale = link.receipt(raw("reply_b64", rx), mode, 3, 98)
    assert not stale["complete"] and stale["confirmed_bytes"] == 0 and not stale["retry_b64"]


@pytest.mark.parametrize("mode", MODES)
def test_recover_44100_inverted_second_channel_with_leading_noise(mode):
    tx = link.generate(mode, 2, 100)
    pcm, _ = audio.parse_wav(raw("wav_b64", tx))
    right = signal.resample_poly(-pcm[:, 0].astype(float), 147, 160) * .35
    right = np.pad(right, (33987, 1003))
    rng = np.random.default_rng(45)
    left = rng.uniform(-17000, 17000, len(right))
    capture = wav(np.column_stack((left, right)).astype("<i2"), 44100)
    r = link.analyze(capture, mode)
    assert r["input_channel"] == 2 and r["input_rate_hz"] == 44100
    assert r["recovered_bytes"] == tx["payload_bytes"] and r["complete"]
    assert r["observations"][0]["start_s"] == pytest.approx(.5 + 33987/44100, abs=.002)


@pytest.mark.parametrize("mode", MODES)
def test_only_missing_frames_repeated_and_reassembled(mode):
    seed = 12
    tx = link.generate(mode, 5, seed)
    pcm, _ = audio.parse_wav(raw("wav_b64", tx))
    cut = pcm[:, 0].copy()
    stride = wire.codec(mode).samples(mode)*(AUDIO_FS//FS)
    start = AUDIO_FS//2 + stride
    cut[start:start+stride*2] = 0
    damaged = audio.wav_bytes(cut)
    partial = link.analyze(damaged, mode)
    assert partial["recovered_frames"] == 3 and not partial["complete"]
    receipt = link.receipt(raw("reply_b64", partial), mode, 5, seed)
    assert receipt["missing"] == [1, 2] and receipt["confirmed_frames"] == 3
    repair = raw("retry_b64", receipt)
    assert len(repair) == 44 + 2*(AUDIO_FS + stride*2)
    collected = link.analyze(repair, mode, earlier=(damaged, damaged))
    assert collected["complete"] and collected["recovered_frames"] == 5
    assert collected["prior_captures"] == 2
    final = link.receipt(raw("reply_b64", collected), mode, 5, seed)
    assert final["complete"] and final["confirmed_frames"] == 5


def test_no_receipt_for_multiple_transfers_and_no_cross_file_mixing():
    mode = "ofdm256"
    a, b = (raw("wav_b64", link.generate(mode, 1, s)) for s in (40, 41))
    data = [audio.parse_wav(f)[0][:, 0] for f in (a, b)]
    for combined in (np.stack(data, axis=1), np.concatenate(data)):
        analyzed = link.analyze(wav(combined), mode)
        assert analyzed["transfer_count"] == 2 and not analyzed["reply_b64"]
    with pytest.raises(ValueError, match="matching transfer"):
        link.analyze(a, mode, earlier=(b,))
    with pytest.raises(ValueError, match="seven"):
        link.analyze(a, mode, earlier=(a,)*8)


def test_levels_and_silence():
    silence = np.zeros(AUDIO_FS, np.int16)
    r = link.analyze(audio.wav_bytes(silence))
    assert not r["complete"] and not r["reply_b64"] and r["recovered_frames"] == 0
    assert r["outside_db"] is None and r["occupied_99_hz"] == 0
    m = audio.Levels()
    with pytest.raises(ValueError):
        m.report()
    m.add(np.array([-32768, 32767, 0, 50], np.int16))
    assert m.report()["clip_pct"] == 50 and m.report()["peak_dbfs"] == 0


@pytest.mark.parametrize("count,rate,n,width", [
    (47999, 48000, 1, 2), (48000, 9600, 1, 2), (48000, 48000, 3, 2),
    (48000, 48000, 1, 1), (120*44100+1, 44100, 1, 2),
])
def test_wav_format_bounds(count, rate, n, width):
    with pytest.raises(ValueError):
        audio.parse_wav(wav(np.zeros((count, n), dtype=f"<i{width}"), rate, width))


def test_truncated_invalid_or_oversized_audio_fails_closed():
    a = audio.wav_bytes(np.zeros(AUDIO_FS, np.int16))
    for blob in (b"bad", a[:-1], b"more"+a[4:], a[:20]+b"\x03\x00"+a[22:],
                 a[:40]+(AUDIO_FS*2+7).to_bytes(4, "little")+a[44:],
                 bytes(audio.MAX_WAV+1)):
        with pytest.raises(ValueError):
            audio.parse_wav(blob)
    with pytest.raises(ValueError):
        audio.from_pcm(np.zeros(40), 22050)
    with pytest.raises(ValueError):
        audio.wav_bytes(np.zeros((100, 2), np.int16))
