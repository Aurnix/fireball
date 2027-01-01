"""Simulate a 2.7 kHz link, test a file, or verify WAV recordings without device access."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

from . import MODES, audio, binary, channel, link, stream


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for op in ("trial", "endurance", "generate", "analyze", "receipt"):
        p = commands.add_parser(op)
        p.add_argument("--mode", choices=MODES, default="ofdm256")
        p.add_argument("--json", action="store_true")
        if op in ("trial", "endurance", "analyze"):
            p.add_argument("--impulse-repair", action="store_true",
                           help="Try impulse suppression after a failed OFDM256 frame")
        if op in ("generate", "receipt"):
            source = p.add_mutually_exclusive_group()
            source.add_argument("--frames", type=int, default=8, help="Seeded synthetic frames")
            source.add_argument("--payload", type=Path,
                                help="Unencrypted local test bytes. Use - for stdin. Frame count inferred.")
        elif op == "trial":
            p.add_argument("--frames", type=int, default=24)
        if op != "analyze":
            p.add_argument("--seed", type=int, default=42)
        if op in ("trial", "endurance"):
            long = op == "endurance"
            p.add_argument("--channel", choices=tuple(channel.PROFILES), default="skywave" if long else "stable")
            p.add_argument("--snr", dest="snr_db", type=int, default=32)
            p.add_argument("--window", type=int, default=12 if long else 8,
                           help="Frames per turn (1-24, default 12)" if long else "Frames per turn (1-12, default 8)")
            p.add_argument("--turnaround-ms", type=int, default=550)
            p.add_argument("--retries", type=int, default=3 if long else 1)
            p.add_argument("--impulses-per-s", type=float, default=0.)
            if long:
                p.add_argument("--min-retry-s", type=float, default=0.,
                               help="Minimum separation between copies of a file piece, 0-30 s")
                p.add_argument("--realtime", action="store_true",
                               help="Pace 20 ms audio blocks on the host clock, without playback")
                p.add_argument("--progress", action="store_true",
                               help="Emit one provisional JSON row per completed turn on stderr")
                data = p.add_mutually_exclusive_group()
                data.add_argument("--kib", type=int, default=1024, help="Uncompressed test bytes in KiB")
                data.add_argument("--payload", type=Path, help="Simulate a local file, up to 1 MiB")
        elif op == "generate":
            p.add_argument("--output", type=Path, help="New PCM16 WAV (otherwise base64 in JSON)")
        else:
            p.add_argument("--input", type=Path, help="PCM16 WAV (otherwise send WAV on stdin)")
            if op == "analyze":
                save = p.add_mutually_exclusive_group()
                save.add_argument("--include-file", action="store_true",
                                  help="Include verified file bytes in JSON")
                save.add_argument("--file-output", type=Path, help="New .bin path for a verified file")
                p.add_argument("--earlier", type=Path, action="append", default=[],
                               help="Earlier partial data capture (repeat up to seven times)")
                p.add_argument("--reply-output", type=Path, help="New return WAV, if data was verified")
            else:
                p.add_argument("--retry-output", type=Path, help="New missing-frame WAV on a partial ACK")
    return parser


def _text(r: dict) -> str:
    if r["operation"] == "receipt":
        return (f"Test {r['tag']} | {r['confirmed_frames']}/{r['frames']} frames confirmed\n"
                f"Missing (zero based) {r['missing']}" if r["confirmed_frames"]
                else f"No matching receipt for {r['tag']}")
    msg = [f"Fireball HF bench  |  {r['mode']}  |  {r['operation']}",
           f"{r['frames']} frames, {r['payload_bytes']:,} payload bytes, {r['seconds']:.3f} s",
           f"Content ID {r['tag'] or 'unknown'}"]
    if "file_bytes" in r:
        msg.append(f"Unencrypted file - {r['file_bytes']:,} bytes - {r['file_tag']}")
    if r.get("impulse_repair"):
        msg.append(f"Frames recovered by impulse repair: {r['impulse_repaired_frames']}")
    if r["operation"] == "endurance":
        msg.extend((f"Simulated {r['channel']} at {r['snr_db']:+} dB, {r['turnaround_ms']} ms turnaround",
                    f"{r['confirmed_bytes']:,} user bytes confirmed, {r['retry_frames']} repeats, "
                    f"{r['ack_ok']} decoded receipts, {r['repair_wait_s']:.3f} s extra repair wait",
                    f"{r['goodput_bps']:,.0f} bit/s scheduled, {r['serial_bps']:,.0f} bit/s "
                    "if the entire simulation runtime is also charged",
                    f"Maximum 99% TX audio bandwidth {r['max_occupied_99_hz']:.0f} Hz",
                    f"Slowest streaming reply {r['worst_reply_ms']:.1f} ms of {r['reply_budget_ms']:.1f} ms",
                    f"{r['late_replies']} late replies, {r['expired_replies']} expired, "
                    f"{r['adjusted_bps']:,.0f} bit/s with reply overruns",
                    "File verified byte for byte" if r["complete"] else "Incomplete file"))
        if r["realtime"]:
            msg.append(f"Wall clock {r['wall_s']:.3f} s, {r['wall_bps']:,.0f} bit/s including host work")
        return "\n".join(msg)
    if r["operation"] == "trial":
        msg.extend((f"Simulated {r['channel']} at {r['snr_db']:+} dB, {r['turnaround_ms']} ms turnaround",
                    f"{r['confirmed_frames']}/{r['frames']} confirmed, {r['retry_frames']} repeats, "
                    f"{r['ack_ok']}/{len(r['rounds'])} return windows decoded",
                    f"{r['goodput_bps']:,.0f} bit/s scheduled, {r['serial_bps']:,.0f} bit/s "
                    "if the entire simulation runtime is also charged"))
        msg.append(f"Slowest batch reply {r['worst_reply_ms']:.1f} ms of {r['reply_budget_ms']:.1f} ms, "
                   f"{r['late_replies']} late, {r['adjusted_bps']:,.0f} bit/s with overruns")
    if r["operation"] == "analyze":
        msg.append(f"Recovered {r['recovered_frames']} frames on input {r['input_channel']}")
    if r["operation"] != "generate":
        msg.append("Complete and verified" if r["complete"] else "Incomplete transfer")
    side = "RX" if r["operation"] == "analyze" else "Data TX"
    msg.append(f"{side} peak {r['peak_dbfs']:.1f} dBFS, {r['clip_pct']:.4f}% rail samples, "
               f"{r['occupied_99_hz']:.0f} Hz 99% audio bandwidth")
    return "\n".join(msg)


def _input(path: Path | None) -> bytes:
    return _bounded(path, audio.MAX_WAV)


def _bounded(path: Path | None, limit: int) -> bytes:
    if path is None or path == Path("-"):
        return sys.stdin.buffer.read(limit+1)
    with path.open("rb") as f:
        return f.read(limit+1)


def _write(path: Path | None, result: dict, key: str) -> None:
    if path is not None and result[key]:
        if path.suffix.lower() != ".wav":
            raise ValueError("Use a new .wav output file")
        with path.open("xb") as f:
            f.write(base64.b64decode(result.pop(key)))


def _progress(row: dict) -> None:
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=sys.stderr, flush=True)


def main(argv=None) -> int:
    options = vars(_parser().parse_args(argv))
    op = options.pop("operation")
    as_json = options.pop("json")
    try:
        if op in ("generate", "receipt") and options["payload"] is not None:
            if op == "receipt" and options["payload"] == Path("-") and options["input"] in (None, Path("-")):
                raise ValueError("Use --input reply.wav when reading original bytes from stdin")
            options["payload"] = _bounded(options["payload"], binary.capacity(options["mode"]))
        if op == "trial":
            result = link.trial(**options)
        elif op == "endurance":
            options["progress"] = _progress if options["progress"] else None
            path = options.pop("payload")
            if path is not None:
                with path.open("rb") as f:
                    options["payload"] = f.read(stream.MAX_BYTES+1)
            result = stream.endurance(**options)
        elif op == "generate":
            path = options.pop("output")
            if path is None and not as_json:
                raise ValueError("Use --output test.wav or --json")
            result = link.generate(**options)
            _write(path, result, "wav_b64")
        else:
            raw = _input(options.pop("input"))
            if op == "analyze":
                path = options.pop("reply_output")
                previous = options.pop("earlier")
                data_path = options.pop("file_output")
                if options["include_file"] and not as_json:
                    raise ValueError("--include-file requires --json")
                if data_path:
                    if data_path.suffix.lower() != ".bin":
                        raise ValueError("Use a new .bin file for verified test bytes")
                    options["include_file"] = True
                result = link.analyze(raw, earlier=(_input(p) for p in previous), **options)
                if data_path and "file_b64" in result:
                    with data_path.open("xb") as f:
                        f.write(base64.b64decode(result.pop("file_b64"), validate=True))
                elif data_path and result["complete"]:
                    raise ValueError("No unambiguous verified file in this recording")
                _write(path, result, "reply_b64")
            else:
                path = options.pop("retry_output")
                result = link.receipt(raw, **options)
                _write(path, result, "retry_b64")
        print(json.dumps(result, allow_nan=False, separators=(",", ":")) if as_json else _text(result))
        return 0
    except (OSError, ValueError, RuntimeError) as err:
        if as_json:
            print(json.dumps({"error": str(err)}))
        else:
            print(f"Fireball HF bench: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
