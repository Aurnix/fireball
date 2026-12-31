"""Bounded Network transfers over verified, simulated wideband IQ packets."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Iterable, Iterator
from hashlib import blake2s
import json
import math
import struct
import sys

from .. import wideband
from .wire import MAX_WIRE, callsign


_MAGIC = b"FQ\x01"
_HEADER = struct.Struct("!3s8sHHI")  # version, transfer checksum/ID, index, count, total
PART_BYTES = wideband.MAX_PAYLOAD - _HEADER.size


def _count(size: int) -> int:
    if type(size) is not int or not 1 <= size <= MAX_WIRE:
        raise ValueError(f"Expected 1..{MAX_WIRE} transfer bytes")
    return 1 if size <= wideband.MAX_PAYLOAD else (size + PART_BYTES - 1) // PART_BYTES


def _checksum(data: bytes) -> bytes:
    return blake2s(data, digest_size=8).digest()


def fragments(data: bytes) -> Iterator[bytes]:
    """Single packets are transparent, including arbitrary data starting with FQ/1."""
    if not isinstance(data, bytes):
        raise ValueError("Expected binary input")
    count = _count(len(data))
    if count == 1:
        yield data
        return
    ident = _checksum(data)
    for index in range(count):
        header = _HEADER.pack(_MAGIC, ident, index, count, len(data))
        yield header + data[index * PART_BYTES:(index + 1) * PART_BYTES]


def reassemble(packets: Iterable[bytes], *, wire_bytes: int) -> bytes:
    """Accept exactly one transfer, in any order. Its size is known to the adapter.

    The length distinguishes arbitrary one-packet input from an incomplete
    fragmented transfer. No data-dependent allocation uses unchecked headers.
    """
    count = _count(wire_bytes)
    parts = {}
    checksum = None
    for packet in packets:
        if len(parts) >= count:
            raise ValueError("Too many wideband packets")
        if not isinstance(packet, bytes) or not 1 <= len(packet) <= wideband.MAX_PAYLOAD:
            raise ValueError("Invalid wideband packet size")
        if count == 1:
            if len(packet) != wire_bytes:
                raise ValueError("Incorrect single-packet length")
            parts[0] = packet
            continue
        if len(packet) <= _HEADER.size:
            raise ValueError("Truncated wideband fragment")
        magic, ident, index, n, size = _HEADER.unpack_from(packet)
        if magic != _MAGIC or n != count or size != wire_bytes or index >= count:
            raise ValueError("Invalid wideband fragment metadata")
        if checksum is not None and checksum != ident:
            raise ValueError("Mixed wideband transfers")
        if index in parts:
            raise ValueError("Duplicate wideband fragment")
        if len(packet) - _HEADER.size != min(PART_BYTES, wire_bytes - index * PART_BYTES):
            raise ValueError("Incorrect wideband fragment length")
        checksum = ident
        parts[index] = packet[_HEADER.size:]
    if len(parts) != count:
        raise ValueError("Incomplete wideband transfer")
    data = b"".join(parts[i] for i in range(count))
    if checksum is not None and _checksum(data) != checksum:
        raise ValueError("Wideband transfer checksum mismatch")
    return data


def loopback(data: bytes, sender: str, peer: str, *, profile: str = "1m", snr_db: float = 20,
             channel: str = "awgn", seed: int = 42) -> tuple[bytes, dict]:
    """Run actual CP-OFDM TX/RX for each packet. No RF, retries or radio switching."""
    sender, peer = callsign(sender), callsign(peer)
    if sender == peer:
        raise ValueError("Choose two distinct stations")
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Choose a 32-bit unsigned seed")
    if type(snr_db) not in (float, int) or not -60 <= snr_db <= 80:
        raise ValueError("Choose SNR in -60..80 dB")
    if not isinstance(profile, str) or profile not in wideband.PROFILES or channel not in ("awgn", "multipath"):
        raise ValueError("Unknown wideband profile or channel")

    packets = []
    samples = transport_bytes = 0
    first = None
    selected = wideband.PROFILES[profile]
    for index, packet in enumerate(fragments(data)):
        try:
            received, stats = wideband.loopback(packet, sender, peer, profile=profile, snr_db=snr_db,
                                                channel=channel, seed=(seed + index) & 0xFFFFFFFF)
        except RuntimeError as exc:
            raise RuntimeError(f"Wideband packet {index + 1} failed: {exc}") from exc
        if (stats["verified"] is not True or stats["crc_ok"] is not True or received != packet
                or stats["wire_bytes"] != len(packet) or stats["sample_rate_hz"] != selected.sample_rate_hz
                or stats["samples"] <= 0 or not math.isclose(stats["seconds"], stats["samples"] / selected.sample_rate_hz)
                or (first is not None and stats["mcs"] != first["mcs"])):
            raise RuntimeError(f"Wideband packet {index + 1} failed verification")
        if first is None:
            first = stats
        packets.append(received)
        samples += stats["samples"]
        transport_bytes += len(packet)

    recovered = reassemble(packets, wire_bytes=len(data))
    if recovered != data:
        raise RuntimeError("Wideband transfer did not recover the original bytes")
    if len(packets) == 1:
        return recovered, first
    seconds = samples / selected.sample_rate_hz
    bps = len(data) * 8 / seconds
    # Packet-specific measurements such as CFO and PAPR do not describe
    # the whole transfer. Only expose totals and invariant settings.
    return recovered, dict(
        verified=True, crc_ok=True, sender=sender, peer=peer, seed=seed, snr_db=snr_db,
        profile=profile, channel=channel, mcs=first["mcs"], sample_rate_hz=selected.sample_rate_hz,
        occupied_hz=selected.occupied_hz, samples=samples, seconds=seconds, wire_bytes=len(data),
        transport_bytes=transport_bytes, chunks=len(packets), attempts=len(packets),
        raw_bps=bps, net_bps=bps, bytes_per_second=bps / 8,
    )


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stdin", action="store_true", required=True, help="Read one binary transfer")
    parser.add_argument("--json", action="store_true", required=True, help="Print stats and verified base64 data")
    parser.add_argument("--sender", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--profile", default="1m", choices=tuple(wideband.PROFILES))
    parser.add_argument("--snr", type=float, default=20)
    parser.add_argument("--channel", default="awgn", choices=("awgn", "multipath"))
    parser.add_argument("--seed", type=int, default=42)
    try:
        args = parser.parse_args(argv)
        received, stats = loopback(sys.stdin.buffer.read(MAX_WIRE + 1), args.sender, args.peer,
                                   profile=args.profile, snr_db=args.snr, channel=args.channel, seed=args.seed)
        print(json.dumps(dict(stats=stats, received=base64.b64encode(received).decode("ascii")),
                         allow_nan=False, separators=(",", ":")))
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"error": str(exc)[:250]}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
