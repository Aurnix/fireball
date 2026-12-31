"""One operator-initiated Network exchange through a dedicated connected-mode TNC."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path
import secrets
import socket
import sqlite3
import struct
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import zlib

from . import bundle, exchange
from .store import Store, station_file
from .wire import callsign


_MAGIC = b"FTN\x01"
_HEADER = struct.Struct("!4sBBB8s8s8sH")
_CHECK = struct.Struct("!I")
_HELLO, _READY, _OFFER, _REPLY = range(1, 5)
_MAX_LINE = 8192


@dataclass(frozen=True)
class Options:
    rounds: int = 4
    max_bytes: int = 2048
    timeout_s: float = 180
    topics: tuple[str, ...] = ()

    def validate(self, store: Store, peer: str) -> None:
        if callsign(peer) != peer or store.call == peer:
            raise ValueError("Select a distinct, normalized peer")
        if type(self.rounds) is not int or not 1 <= self.rounds <= 32:
            raise ValueError("Choose 1..32 rounds")
        if type(self.max_bytes) is not int or not bundle.MIN_BUNDLE <= self.max_bytes <= 16384:
            raise ValueError("Choose 1024..16384 bytes per turn")
        if not isfinite(self.timeout_s) or not 1 <= self.timeout_s <= 900:
            raise ValueError("Choose a session timeout of 1..900 seconds")
        if (not isinstance(self.topics, tuple) or len(self.topics) > 16
                or not set(self.topics).issubset(exchange.subscriptions(store))):
            raise ValueError("Select up to 16 channels already joined at this station")

    def agreement(self) -> bytes:
        topics = "\n".join(sorted(set(self.topics))).encode("ascii")
        return struct.pack("!BH", self.rounds, self.max_bytes) + hashlib.blake2s(topics, digest_size=16).digest()


class _Link:
    """One command/data TCP pair. Every operation shares one finite deadline."""

    def __init__(self, command, data, call: str, peer: str, deadline: float):
        self.command, self.data = command, data
        self.call, self.peer = call, peer
        self.deadline = deadline
        self.sid = None
        self.nonce = None
        self._buffer = bytearray()
        self.sent = self.received = 0

    def remaining(self) -> float:
        left = self.deadline - monotonic()
        if left <= 0:
            raise TimeoutError("TNC session deadline reached")
        return left

    def line(self) -> str:
        while b"\n" not in self._buffer:
            if len(self._buffer) >= _MAX_LINE:
                raise ValueError("Oversized TNC command line")
            self.command.settimeout(self.remaining())
            more = self.command.recv(_MAX_LINE - len(self._buffer))
            if not more:
                raise ConnectionError("TNC command port closed")
            self._buffer.extend(more)
        end = self._buffer.index(b"\n") + 1
        raw = self._buffer[:end]
        del self._buffer[:end]
        return raw.decode("ascii").rstrip("\r\n")

    def request(self, command: str, expected: str) -> str:
        self.command.settimeout(self.remaining())
        self.command.sendall((command + "\r\n").encode("ascii"))
        while True:
            line = self.line()
            if line.startswith(expected):
                return line
            if line.startswith(("ERR", "OK", "STATUS")):
                raise RuntimeError(f"Unexpected TNC response to {command}: {line[:120]}")
            # Asynchronous PTT, state, byte-count and SNR notifications can
            # precede a command response. STATUS is the authoritative snapshot.

    def status(self) -> dict:
        info = json.loads(self.request("STATUS", "STATUS ")[7:])
        if (not isinstance(info, dict) or info.get("callsign") != self.call
                or info.get("packet_mode") is not False):
            raise RuntimeError("Expected the named local connected-mode station")
        if info.get("state") != "IDLE":
            sid = info.get("session_id")
            if (info.get("peer") != self.peer or type(sid) is not int or not 1 <= sid <= 255
                    or (self.sid is not None and self.sid != sid)):
                raise RuntimeError("Unexpected TNC peer or changed session")
        return info

    def connected(self) -> None:
        if self.status().get("state") != "CONNECTED":
            raise RuntimeError("The expected TNC session is no longer connected")

    def establish(self, caller: bool) -> None:
        if caller:
            self.request(f"CONNECT {self.peer}", f"OK CONNECTING {self.peer}")
        while True:
            status = self.status()
            if status["state"] == "CONNECTED":
                self.sid = status["session_id"]
                return
            if status["state"] != ("CALLING" if caller else "IDLE"):
                raise RuntimeError("TNC connection did not complete")
            if caller:
                self.sid = status["session_id"]
            sleep(min(0.05, self.remaining()))

    def finish(self, caller: bool) -> None:
        if caller:
            self.connected()
            self.request("DISCONNECT", "OK DISCONNECTING")
        while self.status()["state"] != "IDLE":
            sleep(min(0.05, self.remaining()))

    def send(self, kind: int, turn: int, payload: bytes) -> None:
        self.connected()
        head = _HEADER.pack(_MAGIC, kind, turn, self.sid, self.nonce,
                            self.call.encode(), self.peer.encode(), len(payload))
        raw = head + payload
        frame = raw + _CHECK.pack(zlib.crc32(raw))
        self.data.settimeout(self.remaining())
        self.data.sendall(frame)
        self.sent += len(frame)

    def _read(self, size: int) -> bytes:
        out = bytearray()
        while len(out) < size:
            self.data.settimeout(min(self.remaining(), 0.5))
            try:
                block = self.data.recv(size - len(out))
            except socket.timeout:
                self.connected()
                continue
            if not block:
                raise ConnectionError("TNC data stream ended inside a frame")
            out.extend(block)
        self.received += len(out)
        return bytes(out)

    def read(self, kind: int, turn: int, limit: int) -> bytes:
        head = self._read(_HEADER.size)
        magic, tag, seq, sid, nonce, sender, dest, length = _HEADER.unpack(head)
        if (magic != _MAGIC or kind != tag or turn != seq or self.sid != sid
                or sender != self.peer.encode().ljust(8, b"\0") or dest != self.call.encode().ljust(8, b"\0")
                or (self.nonce is not None and nonce != self.nonce) or not 0 < length <= limit):
            raise ValueError("Unexpected TNC frame identity, turn or size")
        payload = self._read(length)
        if _CHECK.unpack(self._read(_CHECK.size))[0] != zlib.crc32(head + payload):
            raise ValueError("TNC frame CRC mismatch")
        self.connected()
        self.nonce = nonce
        return payload


@contextmanager
def _open(store: Store, peer: str, options: Options, cmd_port: int, data_port: int):
    options.validate(store, peer)
    if cmd_port == data_port or any(not 1 <= port <= 65535 for port in (cmd_port, data_port)):
        raise ValueError("Choose two distinct local TNC ports")
    deadline = monotonic() + options.timeout_s
    with ExitStack() as stack:
        def connect(port):
            sock = socket.create_connection(("127.0.0.1", port), timeout=min(3, deadline - monotonic()))
            return stack.enter_context(sock)

        command = connect(cmd_port)
        link = _Link(command, None, store.call, peer, deadline)
        greeting = link.line().split()
        if len(greeting) != 4 or greeting[:2] != ["OK", "FIREBALL"] or greeting[3] != store.call:
            raise RuntimeError("Unexpected TNC greeting or local callsign")
        state = link.status()
        if state.get("state") != "IDLE" or state.get("ptt") is not False or state.get("tx_buffer_bytes") != 0:
            raise RuntimeError("A dedicated idle TNC with no queued data is required")
        link.data = connect(data_port)
        yield link


def _exchange(link: _Link, store: Store, caller: bool, options: Options) -> dict:
    link.establish(caller)
    agreement = options.agreement()
    if caller:
        link.nonce = secrets.token_bytes(8)
        link.send(_HELLO, 0, agreement)
    if link.read(_READY if caller else _HELLO, 0, len(agreement)) != agreement:
        raise ValueError("Both operators must select the same rounds, byte budget and topics")
    if not caller:
        link.send(_READY, 0, agreement)

    result = dict(station=store.call, peer=link.peer, received=0, receipts=0, acked=0,
                  partial_bytes=0, relayed=0, duplicates=0, quiet=False)
    for turn in range(1, options.rounds + 1):
        chunks = 0
        for outgoing in (caller, not caller):
            if outgoing:
                raw = bundle.export_bundle(store, link.peer, topics=options.topics, max_bytes=options.max_bytes)
                link.send(_OFFER if caller else _REPLY, turn, raw)
            else:
                raw = link.read(_REPLY if caller else _OFFER, turn, options.max_bytes)
                report = bundle.import_bundle(store, raw, peer=link.peer, allowed_topics=options.topics, link="tnc")
                if report["errors"]:
                    raise ValueError("Rejected bundle record: " + report["errors"][0])
                for field in ("received", "receipts", "acked", "relayed", "duplicates"):
                    result[field] += report[field]
                result["partial_bytes"] = report["partial_bytes"]
            chunks += bundle.inspect_bundle(raw)["chunks"]
        if chunks == 0:
            result["quiet"] = True
            break
    link.finish(caller)
    result.update(rounds=turn, sent_bytes=link.sent, received_bytes=link.received)
    return result


def _run(link: _Link, store: Store, caller: bool, options: Options) -> dict:
    try:
        return _exchange(link, store, caller, options)
    except BaseException:
        # Never abort a different peer or an unrelated pre-existing session.
        if link.sid is not None:
            link.deadline = monotonic() + 2
            try:
                if link.status().get("state") in ("CALLING", "CONNECTED"):
                    link.request("ABORT", "OK ABORTED")
            except (ValueError, RuntimeError, OSError):
                pass
        raise


def simulate(a: Store, b: Store, *, options: Options = Options(), snr_db: int = 20, seed: int = 42) -> dict:
    """Exchange between supplied stores using two temporary software TNCs and virtual audio."""
    from hf_ai_modem.arq import DaemonConfig, FireballDaemon
    from hf_ai_modem.cli import make_passband_channel_hub
    from hf_ai_modem.io.rigctld import NullPTTController
    from hf_ai_modem.io.tnc_server import FireballTNCServer

    options.validate(a, b.call)
    options.validate(b, a.call)
    hub = make_passband_channel_hub(snr_db, seed=seed)
    with ExitStack() as stack:
        def station(store, peer, audio):
            cfg = DaemonConfig(callsign=store.call, use_l4=False, fast_control=True,
                               realtime_pacing=False, burst_subframes=1)
            daemon = stack.enter_context(FireballDaemon(audio, NullPTTController(), cfg))
            tnc = stack.enter_context(FireballTNCServer(daemon, cmd_port=0, data_port=0))
            link = stack.enter_context(_open(store, peer, options, tnc.cmd_port, tnc.data_port))
            return daemon, link

        tx, first = station(a, b.call, hub.station_a)
        rx, second = station(b, a.call, hub.station_b)
        with ThreadPoolExecutor(max_workers=1) as pool:
            answer = pool.submit(_run, second, b, False, options)
            caller = _run(first, a, True, options)
            responder = answer.result()
        return dict(mode="simulation", caller=caller, responder=responder, seconds=tx.metrics.total_air_s,
                    data_bursts=tx.metrics.tx_data_bursts + rx.metrics.tx_data_bursts)


def session(
    store: Store, peer: str, *, caller: bool, allow_live: bool = False,
    cmd_port: int = 8300, data_port: int = 8301, options: Options = Options(),
) -> dict:
    """Use one dedicated local TNC. Both roles can transmit and require explicit opt-in."""
    if allow_live is not True or type(caller) is not bool:
        raise ValueError("A named call or answer role and explicit live authorization are required")
    with _open(store, callsign(peer), options, cmd_port, data_port) as link:
        return _run(link, store, caller, options)


def _copy_station(root: Path, scratch: Path, call: str) -> Store:
    """Run previews and simulations on disposable snapshots, including uncheckpointed WAL data."""
    source = station_file(root, call)
    if source.is_file():
        with (closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src,
              closing(sqlite3.connect(station_file(scratch, call))) as dst):
            src.backup(dst)
    return Store.at(scratch, call)


def _command(args) -> dict:
    options = Options(args.rounds, args.max_bytes, args.timeout, tuple(args.topic))
    if args.call or args.answer:
        if not args.allow_live:
            raise ValueError("Both --call and --answer can transmit. Explicitly supply --allow-live")
        if not station_file(args.root, args.station).is_file():
            raise ValueError("Live mode requires an existing Network station")
        return session(Store.at(args.root, args.station), args.peer, caller=args.call,
                       allow_live=True, cmd_port=args.cmd_port, data_port=args.data_port, options=options)
    if args.allow_live:
        raise ValueError("--allow-live requires one of --call or --answer")
    with TemporaryDirectory(prefix="fireball-tnc-") as scratch:
        a = _copy_station(args.root, Path(scratch), args.station)
        options.validate(a, args.peer)
        if args.simulate:
            b = _copy_station(args.root, Path(scratch), args.peer)
            return simulate(a, b, options=options, snr_db=args.snr, seed=args.seed)
        count = size = 0
        for offer in exchange.offers(a, args.peer, options.topics, limit=64):
            count += 1
            size += len(offer.raw)
        return dict(mode="preview", station=a.call, peer=args.peer, topics=options.topics,
                    eligible_first_64=count, envelope_bytes=size,
                    max_turn_bytes=options.max_bytes, rounds=options.rounds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preview one named Network exchange. Both live roles can cause radio transmissions."
    )
    parser.add_argument("--root", type=Path, default=Path.home() / ".hf-signal-lab" / "network")
    parser.add_argument("--station", required=True, type=callsign)
    parser.add_argument("--peer", required=True, type=callsign)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--simulate", action="store_true", help="Use temporary stores and two test TNCs")
    modes.add_argument("--call", action="store_true", help="Initiate one live exchange")
    modes.add_argument("--answer", action="store_true", help="Wait for the named live caller once")
    parser.add_argument("--allow-live", action="store_true", help="Authorize use of a live local TNC")
    parser.add_argument("--cmd-port", type=int, default=8300)
    parser.add_argument("--data-port", type=int, default=8301)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--max-bytes", type=int, default=2048, help="Bundle byte budget per turn")
    parser.add_argument("--timeout", type=int, default=180, help="Total session deadline in seconds")
    parser.add_argument("--topic", action="append", default=[], help="Joined channel to include, repeatable")
    parser.add_argument("--snr", type=int, choices=[5, 10, 15, 20], default=20, help="Simulation only")
    parser.add_argument("--seed", type=int, default=42, help="Simulation only")
    args = parser.parse_args(argv)
    args.root = args.root.expanduser()
    try:
        print(json.dumps(_command(args), allow_nan=False))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)[:300]}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
