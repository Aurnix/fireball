"""List, check or record a selected receive audio input for the HF bench."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from threading import Event
import wave

import numpy as np

from . import AUDIO_FS
from .audio import Levels

SCHEMA = "fireball.hfbench.record.v1"
_CHANNELS = {"mono": (1, 0), "left": (2, 0), "right": (2, 1)}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _options(argv):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="List input devices without recording")
    mode.add_argument("--check", action="store_true", help="Ask the driver about one input format")
    mode.add_argument("--record", action="store_true", help="Capture a bounded mono PCM16 WAV")
    parser.add_argument("--confirm", action="store_true", help="Authorize recording from the selected input")
    parser.add_argument("--device", type=int, metavar="N", help="Explicit input index from --list")
    parser.add_argument("--seconds", type=int, help="Whole seconds, 1 through 120")
    parser.add_argument("--output", type=Path, help="New .wav file in an existing folder")
    parser.add_argument("--rate", type=int, choices=(44100, AUDIO_FS))
    parser.add_argument("--channel", choices=tuple(_CHANNELS), help="Single input or one side of stereo")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.record and (args.confirm or args.output is not None or args.seconds is not None):
        raise ValueError("--confirm, --output and --seconds are only for --record.")
    if args.list:
        if args.device is not None or args.rate is not None or args.channel:
            raise ValueError("Use --list alone or with --json.")
        return args
    if args.device is None or args.device < 0:
        raise ValueError("Choose an input with --device N from --list.")
    args.channel = args.channel or "mono"
    args.rate = args.rate or AUDIO_FS
    if args.record:
        if not args.confirm:
            raise ValueError("Recording needs --confirm after checking your selected device.")
        if args.seconds is None or not 1 <= args.seconds <= 120:
            raise ValueError("Select --seconds from 1 through 120.")
        if args.output is None or args.output.suffix.lower() != ".wav" or not args.output.parent.is_dir():
            raise ValueError("Choose --output capture.wav in an existing folder.")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("The output already exists. Choose a new filename.")
    return args


def _backend():
    try:
        import sounddevice
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install Fireball's audio extra and PortAudio to use input devices.") from exc
    return sounddevice


def _inputs(sd) -> list[dict]:
    hosts = sd.query_hostapis()
    return [
        dict(device=index, name=d["name"], host=hosts[d["hostapi"]]["name"],
             inputs=int(d["max_input_channels"]), default_rate=float(d["default_samplerate"]))
        for index, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
    ]


def _capture(sd, settings: dict, lane: int, seconds: int) -> tuple[np.ndarray, int, int]:
    # Preallocate the bounded destination. Keep disk and DSP work out of the callback.
    pcm = np.empty(settings["samplerate"] * seconds, dtype=np.int16)
    position = overflows = underflows = 0
    finished = Event()

    def receive(data, frames, _time, status):
        nonlocal position, overflows, underflows
        overflows += int(status.input_overflow)
        underflows += int(status.input_underflow)
        if data.shape != (frames, settings["channels"]) or data.dtype != pcm.dtype:
            raise sd.CallbackAbort
        take = min(frames, len(pcm) - position)
        pcm[position:position + take] = data[:take, lane]
        position += take
        if position == len(pcm):
            raise sd.CallbackStop

    with sd.InputStream(**settings, callback=receive, finished_callback=finished.set,
                        blocksize=0, latency="high"):
        print(f"Recording input {settings['device']} for {seconds} s. Ctrl+C cancels.", file=sys.stderr)
        if not finished.wait(timeout=seconds + 5):
            raise RuntimeError("Input timed out. Check the device and try again.")
    if position != len(pcm):
        raise RuntimeError("Input stopped before the requested duration.")
    return pcm, overflows, underflows


def _quality(pcm: np.ndarray, rate: int, overflows: int, underflows: int) -> dict:
    levels = Levels(rate)
    for start in range(0, len(pcm), 262144):
        levels.add(pcm[start:start + 262144])
    report = levels.report()
    notes = []
    if overflows or underflows:
        notes.append("Input lost samples. Reduce audio or CPU load and repeat before measuring throughput.")
    if levels.clipped:
        notes.append("Samples reached full scale. Reduce receive level and repeat.")
    elif report["peak_dbfs"] > -3:
        notes.append("Less than 3 dB of headroom. Reduce receive level to leave room for stronger peaks.")
    if levels.peak == 0:
        notes.append("Digital silence. Check the input, channel and receiver mute.")
    elif report["peak_dbfs"] < -30:
        notes.append("Low peak level. Check the selected channel and gain during a known signal.")
    return dict(**report, clipped_samples=levels.clipped, overflow_blocks=overflows,
                underflow_blocks=underflows, guidance=notes,
                ok=not (overflows or underflows or levels.clipped or levels.peak == 0))


def _run(args) -> dict:
    sd = _backend()
    try:
        devices = _inputs(sd)
        if args.list:
            return dict(mode="list", devices=devices, ok=True)
        device = next((d for d in devices if d["device"] == args.device), None)
        if not device:
            raise ValueError("No such input. Run --list again.")
        channels, lane = _CHANNELS[args.channel]
        if channels > device["inputs"]:
            raise ValueError("This input does not have two channels. Try --channel mono.")
        settings = dict(device=args.device, channels=channels, samplerate=args.rate, dtype="int16")
        sd.check_input_settings(**settings)
        info = dict(**device, channel=args.channel, rate=args.rate)
        if args.check:
            return dict(mode="check", **info, ok=True)
        pcm, overflows, underflows = _capture(sd, settings, lane, args.seconds)
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Audio driver error. Check --list and --check. {exc}") from exc

    result = _quality(pcm, args.rate, overflows, underflows)
    # Exclusive create also covers a file appearing after the preflight check.
    with args.output.open("xb") as dest, wave.open(dest, "wb") as wav:
        wav.setparams((1, 2, args.rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return dict(mode="record", **info, **result, frames=len(pcm), seconds=args.seconds,
                output=str(args.output))


def _display(result: dict):
    if result["mode"] == "list":
        if not result["devices"]:
            print("No audio inputs found.")
        for d in result["devices"]:
            print(f"{d['device']:3d}  {d['name']} ({d['host']})  "
                  f"{d['inputs']} in  {d['default_rate']:g} Hz default")
        return
    print(f"{result['name']} ({result['host']})  {result['rate']} Hz  {result['channel']}  PCM16")
    if result["mode"] == "check":
        print("Driver supports this input format. No recording made.")
        return
    print(f"Saved {result['seconds']} s to {result['output']}")
    print(f"Peak {result['peak_dbfs']:.1f} dBFS  RMS {result['rms_dbfs']:.1f} dBFS  "
          f"Full-scale samples {result['clipped_samples']}  "
          f"Overflow blocks {result['overflow_blocks']}  Underflow blocks {result['underflow_blocks']}")
    for note in result["guidance"]:
        print(note)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        result = _run(_options(args))
    except KeyboardInterrupt:
        print("Capture canceled.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        if "--json" in args:
            print(json.dumps(dict(schema=SCHEMA, ok=False, error=str(exc)[:512])))
        else:
            print(str(exc), file=sys.stderr)
        return 2
    if "--json" in args:
        print(json.dumps(dict(schema=SCHEMA, **result), allow_nan=False))
    else:
        _display(result)
    return 0 if result["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
