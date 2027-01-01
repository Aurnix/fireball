"""Receive one 48 kHz HF burst and save a receipt WAV without playing it."""
from __future__ import annotations

from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue, SimpleQueue
import sys
from threading import Thread
import time

import numpy as np

from . import AUDIO_FS, FS, MODES, audio, binary, frames, link, live, record

SCHEMA = "fireball.hfbench.listen.v1"
_BLOCK = AUDIO_FS // 50  # 20 ms


def _options(argv):
    p = record._Parser(description=__doc__, allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--stdin", action="store_true", help="Raw mono PCM16LE at 48000 Hz")
    source.add_argument("--device", type=int, help="Explicit input index from hfbench.record --list")
    p.add_argument("--confirm", action="store_true", help="Enable the selected receive input")
    p.add_argument("--channel", choices=tuple(record._CHANNELS), help="Device input lane")
    p.add_argument("--seconds", type=int, required=True, help="Maximum listen time, 1 to 120")
    p.add_argument("--mode", choices=MODES, default="ofdm256")
    p.add_argument("--impulse-repair", action="store_true", help="OFDM256 impulse suppression after CRC failure")
    p.add_argument("--reply-output", required=True, type=Path, help="New local receipt .wav")
    save = p.add_mutually_exclusive_group()
    save.add_argument("--payload-output", type=Path, help="New .bin with all verified bench bytes")
    save.add_argument("--file-output", type=Path, help="New .bin with the verified original FBW1 file")
    p.add_argument("--earlier", type=Path, action="append", default=[],
                   help="Earlier partial capture WAV for this transfer (up to seven)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if not 1 <= args.seconds <= 120:
        raise ValueError("Use --seconds 1 through 120.")
    if len(args.earlier) > 7:
        raise ValueError("Use at most seven earlier recordings.")
    if args.stdin:
        if args.confirm or args.channel:
            raise ValueError("--confirm and --channel apply only to --device.")
    elif args.device < 0 or not args.confirm:
        raise ValueError("Choose --device N and --confirm before opening an input.")
    for path, suffix in ((args.reply_output, ".wav"), (args.payload_output or args.file_output, ".bin")):
        if path is not None:
            if path.suffix.lower() != suffix or not path.parent.is_dir():
                raise ValueError(f"Choose a {suffix} file in an existing folder.")
            if path.exists() or path.is_symlink():
                raise ValueError(f"{path} already exists. Choose a new filename.")
    return args


def _raw_input():
    # A private unbuffered handle prevents a stalled pipe from locking
    # Python's standard buffered reader during interpreter shutdown.
    if sys.stdin is None:
        raise ValueError("No standard input. Pipe mono PCM16LE to the listener.")
    return os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)


@contextmanager
def _pipe():
    # One outstanding read. A pipe may stay open indefinitely after a burst.
    requests, results = SimpleQueue(), SimpleQueue()

    def worker():
        try:
            with _raw_input() as src:
                while requests.get():
                    chunk = bytearray()
                    while len(chunk) < 2 * _BLOCK:
                        part = src.read(2 * _BLOCK - len(chunk))
                        if not part:
                            break
                        chunk.extend(part)
                    results.put(chunk)
        except (OSError, ValueError) as exc:
            results.put(exc)

    def take(timeout):
        requests.put(True)
        raw = results.get(timeout=timeout)
        if isinstance(raw, Exception):
            raise raw
        if len(raw) % 2:
            raise ValueError("Truncated PCM16 sample.")
        return np.frombuffer(raw, dtype="<i2").astype(np.int16, copy=False)

    thread = Thread(target=worker, daemon=True)
    thread.start()
    try:
        yield take
    finally:
        requests.put(False)
        thread.join(timeout=.05)


@contextmanager
def _device(args):
    sd = record._backend()
    channels, lane = record._CHANNELS[args.channel or "mono"]
    settings = dict(device=args.device, channels=channels, samplerate=AUDIO_FS, dtype="int16")
    queue = Queue(maxsize=150)
    errors = []
    remaining = args.seconds * 50

    def receive(data, count, _time, status):
        nonlocal remaining
        if status.input_overflow or status.input_underflow:
            errors.append("Input overflow or underflow. The sample clock is discontinuous.")
        elif count != _BLOCK or data.shape != (count, channels) or data.dtype != np.int16:
            errors.append("Unexpected input block format.")
        else:
            try:
                queue.put_nowait(data[:, lane].copy())
            except Full:
                errors.append("Decoder fell behind the input.")
        if errors:
            raise sd.CallbackAbort
        remaining -= 1
        if not remaining:
            raise sd.CallbackStop

    def finished():
        with suppress(Full):
            queue.put_nowait(None)

    def take(timeout):
        block = queue.get(timeout=timeout)
        if errors or block is None:
            raise RuntimeError(errors[0] if errors else "Audio input stopped early.")
        return block

    try:
        if not any(d["device"] == args.device and d["inputs"] >= channels for d in record._inputs(sd)):
            raise ValueError("Input or channel unavailable. Check hfbench.record --list.")
        sd.check_input_settings(**settings)
        with sd.InputStream(**settings, blocksize=_BLOCK, latency="low",
                            callback=receive, finished_callback=finished):
            print(f"Listening on input {args.device} for up to {args.seconds} s. Ctrl+C cancels.",
                  file=sys.stderr)
            yield take
        if errors:
            raise RuntimeError(errors[0])
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Audio driver error. {exc}") from exc


def _merge(parts, incoming):
    for index, piece in incoming.items():
        if parts.setdefault(index, piece) != piece:
            raise ValueError("Recordings disagree on the frame contents.")


def _previous(args):
    # Decode earlier captures before opening the input. They can fill gaps
    # but can never trigger a receipt or supply timing to the listener.
    key, parts = None, {}
    for path in args.earlier:
        with path.open("rb") as src:
            report, old = link._capture(src.read(audio.MAX_WAV + 1), args.mode, time.perf_counter(),
                                        impulse_repair=args.impulse_repair)
        if (report["transfer_count"] != 1 or report["rejected_transfers"]
                or (key is not None and old.best() != key)):
            raise ValueError("Recordings must contain a single matching transfer.")
        key = old.best()
        _merge(parts, old.groups[key])
    return key, parts


def _run(args):
    previous, earlier = _previous(args)
    rx = frames.Receiver(args.mode, impulse_repair=args.impulse_repair)
    listener = live.Listener(rx)
    key = None
    status = "limit"
    with (_pipe() if args.stdin else _device(args)) as take:
        start = time.perf_counter()
        for i in range(args.seconds * 50):
            timeout = args.seconds - (time.perf_counter() - start)
            if timeout <= 0:
                break
            try:
                block = take(timeout)
            except Empty:
                status = "timeout"
                break
            if not len(block):
                status = "eof"
                break
            if (args.stdin and i == 0 and block[:2].tobytes() == b"RIFF"
                    and block[4:6].tobytes() == b"WAVE"):
                raise ValueError("Use headerless PCM16LE on stdin. For WAV use hfbench analyze.")
            key = listener.push(block)
            if key is not None:
                break
            if rx.groups and rx.reply_after_sample is None:
                status = "invalid" if rx.invalid else "ambiguous"
                break

    ident, total = (b"", 0) if status in ("invalid", "ambiguous") else key or rx.best()
    pieces = rx.groups.get((ident, total), {})
    if key is not None and previous is not None:
        if previous != key:
            raise ValueError("Recordings must contain a single matching transfer.")
        _merge(pieces, earlier)
    missing = sorted(set(range(total)) - pieces.keys())
    complete = key is not None and not missing
    reply = payload = file_output = None
    info = {}
    if complete:
        if not rx.verified(key):
            raise ValueError("Transfer digest failed.")
        data = b"".join(pieces[i] for i in range(total))
        contents, info = binary.extract(data, args.mode)
        if args.file_output and contents is None:
            raise ValueError("Expected a verified FBW1 file. No file was received.")
    if key is not None:
        status = "complete" if complete else "partial"
        wave = audio.wav_bytes(audio.to_pcm(rx.reply(key, guard=frames.WAV_GUARD)))
        with args.reply_output.open("xb") as out:
            out.write(wave)
        reply = str(args.reply_output)
        if complete and args.payload_output is not None:
            with args.payload_output.open("xb") as out:
                out.write(data)
            payload = str(args.payload_output)
        if complete and args.file_output is not None:
            with args.file_output.open("xb") as out:
                out.write(contents)
            file_output = str(args.file_output)

    return dict(schema=SCHEMA, operation="listen", mode=args.mode, status=status,
                source="stdin" if args.stdin else "device", device=args.device,
                audio_s=listener.window.count / AUDIO_FS, wall_s=time.perf_counter() - start,
                reply_at_s=rx.reply_after_sample / FS if key else None,
                tag=ident.hex() or None, frames=total, recovered_frames=len(pieces),
                missing=missing, complete=complete, prior_captures=len(args.earlier),
                reply_output=reply, payload_output=payload, file_output=file_output, **info, **rx.repair_stats())


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        r = _run(_options(argv))
    except KeyboardInterrupt:
        print("Listening canceled.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        if "--json" in argv:
            print(json.dumps(dict(schema=SCHEMA, status="error", error=str(exc)[:512])))
        else:
            print(str(exc), file=sys.stderr)
        return 2
    if "--json" in argv:
        print(json.dumps(r, allow_nan=False))
    else:
        print(f"{r['status']} | {r['tag'] or 'unknown ID'} | {r['recovered_frames']}/{r['frames']} frames"
              f" | missing (zero based) {r['missing']}")
        print(f"Input {r['audio_s']:.3f} s | elapsed {r['wall_s']:.3f} s")
        if r.get("impulse_repair"):
            print(f"Frames recovered by impulse repair: {r['impulse_repaired_frames']}")
        if r["reply_output"]:
            print(f"Window ended at {r['reply_at_s']:.3f} s. Unplayed receipt {r['reply_output']}")
        if r["payload_output"]:
            print(f"Verified data {r['payload_output']}")
        if "file_bytes" in r:
            print(f"Verified FBW1 file | {r['file_bytes']} bytes | {r['file_tag']}")
        if r["file_output"]:
            print(f"Saved original bytes to {r['file_output']}")
    return 0 if r["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
