"""Network v1 interchange fixtures, message semantics and bounds on untrusted input."""

from dataclasses import replace
import random
import struct
import zlib

import pytest

from hf_ai_modem.network import wire
from hf_ai_modem.network.wire import Attachment, Envelope, callsign, decode, encode, new_id


BASE = Envelope("00" * 16, "dm", "W1AW", "TEST", 1760000000, 1760010000, body="Hi")
PARENT = "af" * 16


def _crc(raw):
    return raw + struct.pack("!I", zlib.crc32(raw))


def test_portable_dm_vector_and_relay_identity():
    encoded = bytes.fromhex(
        "464e01090000000000000000000000000000000068e7780068e79f1050"
        "5dc0570000005054d4000000000048699a3aaafe"
    )
    assert encode(BASE) == encoded
    assert decode(encoded) == BASE
    relayed = replace(BASE, hops=("GATE-1", "M0XYZ/P"))
    assert decode(encode(relayed)) == relayed
    assert relayed.id == BASE.id
    assert len({new_id() for _ in range(32)}) == 32
    assert callsign(" k6pgv/p ") == "K6PGV/P"


@pytest.mark.parametrize("changes", [
    dict(kind="mail", subject="Héllo ☀", priority=2, body="", files=(Attachment("résumé.bin", b"\0\xff"),)),
    dict(kind="dm", parent=PARENT, body="Hello 🌍" * 10, priority=0, hops=("AB1C",), hop_limit=1),
    dict(kind="post", to="", topic="local/weather-reports", body="今日の天気", hop_limit=0),
    dict(kind="reaction", parent=PARENT, body="👍🏿"),
    dict(kind="reaction", to="", topic="hf/news_23", parent=PARENT, body="❤️"),
    dict(kind="receipt", parent=PARENT, body=""),
])
def test_roundtrip_message_kinds(changes):
    msg = replace(BASE, **changes)
    assert decode(encode(msg)) == msg


def test_maximum_attachment_roundtrip_and_compression():
    raw = random.Random(42).randbytes(1 << 20)
    msg = replace(BASE, body="é" * 16384, subject="é" * 90, files=(Attachment("é" * 60, raw),))
    assert decode(encode(msg)) == msg
    compressible = replace(msg, files=(Attachment("zeros", bytes(1 << 20)),))
    packed = encode(compressible)
    assert len(packed) < 2048
    assert decode(packed) == compressible
    with pytest.raises(ValueError):
        encode(replace(msg, files=msg.files + (Attachment("x", b"x"),)))


@pytest.mark.parametrize("changes", [
    dict(id="1" * 31), dict(id="AB" * 16), dict(parent=BASE.id), dict(parent="not-an-id"),
    dict(sender="ß"), dict(sender="bad@"), dict(sender=" --/"), dict(sender="a12"),
    dict(to="123456789"), dict(to=""), dict(topic="local/news"),
    dict(kind="post", to="", topic="Local/news"), dict(kind="post", to="", topic="news"),
    dict(kind="post", to="", topic="x/" + "a" * 33), dict(kind="post"),
    dict(priority=True), dict(priority=3), dict(priority=-1),
    dict(hops=("GATE", "GATE")), dict(hops=(BASE.sender,)), dict(hops=(BASE.to,)),
    dict(hops=("R1",), hop_limit=0), dict(hop_limit=9), dict(hop_limit=-1),
    dict(expires=BASE.created), dict(expires=BASE.created + 90 * 86400 + 1),
    dict(body=""), dict(body="é" * 16385), dict(subject="é" * 91),
    dict(kind="reaction"), dict(kind="reaction", parent=PARENT, body="ok\n"),
    dict(kind="reaction", parent=PARENT, body="😀" * 17), dict(kind="receipt"),
    dict(kind="receipt", parent=PARENT, files=(Attachment("x", b""),)),
    dict(files=(Attachment("x", b""),) * 5), dict(files=(Attachment("é" * 61, b""),)),
    dict(files=(Attachment("../x", b""),)), dict(files=(Attachment("..\\x", b""),)),
    dict(files=(Attachment(".", b""),)), dict(files=(Attachment("a\x00b", b""),)),
])
def test_invalid_envelope_values(changes):
    with pytest.raises(ValueError):
        encode(replace(BASE, **changes))


def test_crc_and_structural_validation():
    packed = encode(BASE)
    raw = packed[:-4]
    for n in range(len(packed)):
        with pytest.raises(ValueError):
            decode(packed[:n])
    # Recomputing the checksum on a shorter, nonempty body makes a new
    # valid DM, so test the structural prefix up to the empty body.
    for n in range(len(raw) - 1):
        with pytest.raises(ValueError):
            decode(_crc(raw[:n]))
    malformed = [
        packed[:-1] + bytes((packed[-1] ^ 1,)),
        _crc(b"FN\x02" + raw[3:]),
        _crc(raw[:3] + b"\x07" + raw[4:]),
        _crc(raw[:29] + b"\xff" + raw[30:]),
        _crc(raw[:-1] + b"\xff"),
        _crc(raw[:42] + b"\x05" + raw[43:]),
        bytes(wire.MAX_WIRE + 1),
    ]
    for value in malformed:
        with pytest.raises(ValueError):
            decode(value)


def test_deflate_limit_and_trailing_streams_even_when_crc_is_valid():
    compressed = encode(replace(BASE, body="abc" * 1024))[:-4]
    assert compressed[3] & 0x40
    compressor = zlib.compressobj(wbits=-15)
    oversized = compressor.compress(bytes(wire.MAX_WIRE * 2)) + compressor.flush()
    for raw in (compressed + b"extra", compressed[:-1], compressed[:41] + oversized):
        with pytest.raises(ValueError, match="compressed"):
            decode(_crc(raw))
