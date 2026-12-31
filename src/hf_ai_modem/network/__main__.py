"""Operate a station offline, inspect an exchange or run the in-memory Direct modem."""
from __future__ import annotations

import argparse
import base64
from functools import partial
import json
from pathlib import Path
import sqlite3
import sys

from .airtime import estimate, packet_budget
from .exchange import sync
from .store import Store, station_file, stations
from .wire import MAX_FILE_BYTES, MAX_WIRE, callsign


def _radio(parser, *, wide=False):
    parser.add_argument("--snr", type=int, choices=[5, 10, 15, 20, 30] if wide else [5, 10, 15, 20], default=20)
    parser.add_argument("--turnaround-ms", type=int, default=550)
    parser.add_argument("--seed", type=int, default=42)


def parser():
    p = argparse.ArgumentParser(prog="python -m hf_ai_modem.network",
        description="Fireball Network • Skywave-compatible local station. No RF or Internet access.")
    p.add_argument("--root", type=Path, default=Path.home() / ".hf-signal-lab" / "network")
    p.add_argument("--station", type=callsign, help="Your local station callsign")
    cmds = p.add_subparsers(dest="command", required=True)
    cmds.add_parser("stations", help="List local profiles")
    cmds.add_parser("init", help="Create a local station profile if it does not exist")
    cmds.add_parser("status", help="Inspect queue, routing, contacts and recent events")
    view = cmds.add_parser("list", help="List visible messages, oldest first")
    view.add_argument("--kind", choices=["mail", "dm", "post", "reaction"])
    read = cmds.add_parser("read", help="Read one visible message")
    read.add_argument("id")
    read.add_argument("--attachment", type=int, help="Extract this zero-based file index with --out")
    read.add_argument("--out", type=Path, help="Explicit new local file path")
    send = cmds.add_parser("queue", help="Queue callsign mail, DM or channel post")
    addr = send.add_mutually_exclusive_group(required=True)
    addr.add_argument("--to", type=callsign)
    addr.add_argument("--topic")
    send.add_argument("--dm", action="store_true")
    send.add_argument("--subject", default="")
    send.add_argument("--body", default="")
    send.add_argument("--reply", default="")
    send.add_argument("--file", action="append", default=[], type=Path)
    send.add_argument("--priority", type=int, choices=[0, 1, 2], default=1)
    send.add_argument("--ttl-days", type=int, default=14)
    send.add_argument("--hop-limit", type=int, default=5)
    for name in ("join", "leave"):
        cmds.add_parser(name, help=f"{name.title()} a community/channel").add_argument("topic")
    route = cmds.add_parser("route", help="Set a next hop or remove with --direct")
    route.add_argument("destination", help="Destination callsign or * for a default route")
    group = route.add_mutually_exclusive_group(required=True)
    group.add_argument("--via", type=callsign)
    group.add_argument("--direct", action="store_true", help="Remove this rule. A default route may still apply.")
    cmds.add_parser("relay", help="Opt in or out of forwarding other stations' mail").add_argument(
        "mode", choices=["on", "off"])
    cmds.add_parser("retry", help="Requeue an unconfirmed message").add_argument("id")
    pair = cmds.add_parser("sync", help="Exchange with an existing profile on this computer only")
    pair.add_argument("peer", type=callsign, help="Existing local peer, created with init")
    link = pair.add_mutually_exclusive_group()
    link.add_argument("--modem", action="store_true", help="Use simulated passband Direct packets")
    link.add_argument("--resume", action="store_true", help="Advance a resumable file exchange over simulated Direct packets")
    link.add_argument("--wideband", choices=("25k","100k","250k","500k","1m","2m"),
                      help="Use a simulated wideband IQ link, supporting up to +30 dB")
    pair.add_argument("--channel", choices=("awgn","multipath"), default="awgn", help="Wideband channel")
    pair.add_argument("--individual", action="store_true", help="Compare one transmission per envelope")
    pair.add_argument("--limit", type=int, help="Envelopes per direction (default 100, unavailable in --resume)")
    pair.add_argument("--rounds", type=int, choices=range(1,5), help="Rounds per --resume call (default 2)")
    transfers = cmds.add_parser("progress", help="Saved Sync prefixes for one peer")
    transfers.add_argument("peer", type=callsign)
    _radio(pair, wide=True)
    out = cmds.add_parser("export", help="Write one offline bundle for a peer")
    out.add_argument("peer", type=callsign)
    out.add_argument("path", type=Path)
    out.add_argument("--topic", action="append", default=[], help="Also offer this joined channel")
    out.add_argument("--max-bytes", type=int, default=262144)
    inp = cmds.add_parser("import", help="Accept one offline bundle from a named peer")
    inp.add_argument("peer", type=callsign)
    inp.add_argument("path", type=Path)
    cmds.add_parser("inspect", help="Inspect a bundle without importing it").add_argument("path", type=Path)
    for name, label in (("trial", "envelope or batch"), ("trial-bundle", "Sync bundle")):
        trial = cmds.add_parser(name, help=f"Skywave bridge. Read one {label} on stdin and simulate Direct")
        trial.add_argument("sender", type=callsign)
        trial.add_argument("peer", type=callsign)
        _radio(trial)
    return p


def _read(path: Path, limit: int) -> bytes:
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Expected a regular file within {limit} bytes")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds size limit")
    return data


def _write(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


def _transport(args):
    from .radio import loopback
    return partial(loopback, snr_db=args.snr, turnaround_ms=args.turnaround_ms, seed=args.seed)


def run(args):
    cmd = args.command
    args.root = args.root.expanduser()
    if cmd in ("trial", "trial-bundle"):
        if cmd == "trial-bundle":
            from .bundle import inspect_bundle
            limit = packet_budget(args.snr)
            raw = sys.stdin.buffer.read(limit + 1)
            info = inspect_bundle(raw)
            if (not info["records"] or len(raw) > limit or info["sender"] != args.sender
                    or info["recipient"] != args.peer):
                raise ValueError("Expected a nonempty, correctly addressed, single-packet Sync bundle")
        else:
            from .batch import decode_batch
            raw = sys.stdin.buffer.read(MAX_WIRE + 1)
            decode_batch(raw, sender=args.sender)
        received, stats = _transport(args)(raw, args.sender, args.peer)
        return {"stats": stats, "received": base64.b64encode(received).decode("ascii")}
    if cmd == "stations":
        return stations(args.root)
    if cmd in ("export", "import", "inspect"):
        from .bundle import MAX_BUNDLE, export_bundle, import_bundle, inspect_bundle
        if cmd == "inspect":
            return inspect_bundle(_read(args.path, MAX_BUNDLE))
    if not args.station:
        raise ValueError("Specify --station CALL before the command")
    if cmd == "sync":
        if not station_file(args.root, args.peer).is_file():
            raise ValueError(f"No local peer {args.peer}. For a simulation, create it with --station {args.peer} init. "
                             "For another computer use export/import, TNC or a mailbox node.")
        if not args.wideband and (args.snr == 30 or args.channel != "awgn"):
            raise ValueError("30 dB and multipath require --wideband")
        if args.resume and (args.individual or args.limit is not None):
            raise ValueError("Use --rounds with --resume, without --individual or --limit")
        if not args.resume and args.rounds is not None:
            raise ValueError("--rounds requires --resume")
        if args.modem or args.resume:
            estimate(1, snr_db=args.snr, turnaround_ms=args.turnaround_ms)
        if not 0 <= args.seed <= 0xffffffff:
            raise ValueError("Use a 32-bit unsigned seed")
    store = Store.at(args.root, args.station)
    if cmd == "init":
        return {"station": store.call, "local": True}
    if cmd == "progress":
        from .resume import progress
        return progress(store, args.peer)
    if cmd == "queue":
        if (args.dm and args.topic) or len(args.file) > 4:
            raise ValueError("Use --dm with --to, and up to four attachments")
        files = []
        remaining = MAX_FILE_BYTES
        for path in args.file:
            data = _read(path, remaining)
            files.append({"name": path.name, "data": base64.b64encode(data).decode()})
            remaining -= len(data)
        msg = store.queue(dict(kind="post" if args.topic else "dm" if args.dm else "mail",
            to=args.to or "", topic=args.topic or "", subject=args.subject, body=args.body,
            parent=args.reply, files=files, priority=args.priority, ttl_days=args.ttl_days,
            hop_limit=args.hop_limit))
        return {"message": msg, "first_attempt": estimate(msg["wire_bytes"])}
    if cmd == "list":
        return [m for m in store.snapshot()["messages"] if not args.kind or m["kind"] == args.kind]
    if cmd == "read":
        message = next((m for m in store.snapshot()["messages"] if m["id"] == args.id), None)
        if not message:
            raise ValueError("Message not found")
        if args.attachment is not None or args.out is not None:
            if args.attachment is None or args.out is None:
                raise ValueError("Specify --attachment INDEX and --out PATH together")
            _write(args.out, store.attachment(args.id, args.attachment).data)
        store.flag([args.id], {"read": True})
        return dict(message, read=True)
    if cmd == "sync":
        other = Store.at(args.root, args.peer)
        if args.resume:
            from .resume import resume
            return resume(store, other, transport=_transport(args), snr_db=args.snr,
                          turnaround_ms=args.turnaround_ms, rounds=args.rounds or 2)
        transport = None
        if args.wideband:
            from .wide import loopback
            transport = partial(loopback, profile=args.wideband, snr_db=args.snr, seed=args.seed,
                                channel=args.channel)
        elif args.modem:
            transport = _transport(args)
        limit = 100 if args.limit is None else args.limit
        link = "wideband" if args.wideband else "hf"
        if not transport or args.individual:
            return sync(store, other, limit=limit, transport=transport, link=link)
        from .batch import sync_batch
        budget = 65536 if args.wideband else packet_budget(args.snr)
        return sync_batch(store, other, limit=limit, transport=transport, packet_bytes=budget, link=link)
    if cmd == "export":
        data = export_bundle(store, args.peer, topics=args.topic, max_bytes=args.max_bytes,
                             publish=lambda raw: _write(args.path, raw))
        return inspect_bundle(data)
    if cmd == "import":
        return import_bundle(store, _read(args.path, MAX_BUNDLE), peer=args.peer)
    if cmd in ("join", "leave"):
        store.topic(args.topic, join=cmd == "join")
    if cmd == "route":
        store.configure(destination=args.destination, via=args.via)
    if cmd == "relay":
        store.configure(relay=args.mode == "on")
    if cmd == "retry":
        store.retry(args.id)
    info = store.snapshot()
    info["drafts"] = len(info["drafts"])
    messages = info.pop("messages")
    info["unread"] = sum(store.unread().values())
    info["pending"] = sum(m["status"] in ("failed", "queued") and not m["trashed"] for m in messages)
    return info


def main(argv=None):
    p = parser()
    try:
        data = run(p.parse_args(argv))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        p.exit(2, f"{exc}\n")
    print(json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False))
    if isinstance(data, dict) and data.get("errors"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
