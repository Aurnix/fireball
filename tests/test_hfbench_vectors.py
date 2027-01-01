"""Stable v1 byte, coded-bit and receipt vectors for independent implementations."""
import hashlib

import numpy as np
import pytest

from hf_ai_modem.hfbench import binary, fec, frames, scfde

# Hex of first 15 bytes and of A1 with the second frame missing. The two hashes
# cover MSB-first, interleaved, whitened data and ACK bits before modulation.
_VECTORS = {
    "ofdm256": (
        "46310103000003b8fcdc8f68afe914", "41310103b8fcdc8f68afe9140000000000000005",
        "e8b2564cd5f7715b50e2790d20b3f341e72e6d7380b3eb7d46997f037edfb346",
        "862575962d79f423baeefd390fc99d638489d19842c2f6dddad436177a088fe4",
    ),
    "ofdm64": (
        "46310203000003cad784b962817582", "41310203cad784b9628175820000000000000005",
        "cc5b1ed96b09e51ca8e630321ec1050a54bffb0b86acaf7fd916c4ebda3fe1b8",
        "33507b3879d9f4e0c9f6a5790e3fe255940b567ea68a1964dd41d7edf49243b3",
    ),
    "sc256": (
        "463103030000032f227aab1ca44b94", "413103032f227aab1ca44b940000000000000005",
        "f06da8dba45c5a5833ae8535dbebeaab83e1f9b8f78e4920b4fe9fb902368fa5",
        "97201ff665be8c7587614d1432a218ba33f3cac124f1e306c466136c8bd3ece6",
    ),
    "sc64": (
        "46310404000004580697130249f710", "41310404580697130249f710000000000000000d",
        "08486ca5d78e0f89fd73e257b9451b051b51be0c32d4fd0e73988d7de0acc0a3",
        "2ad478903f011d0b6df554a5c2214a087d95d769022bd943b71596f42c6dcb07",
    ),
}


def _hash(bits):
    return hashlib.sha256(np.packbits(bits).tobytes()).hexdigest()


@pytest.mark.parametrize("mode", _VECTORS)
def test_v1_framing_and_coded_bits(mode, monkeypatch):
    data = bytes((37*i + 23) % 256 for i in range(4101))
    block, _ = binary.prepare(mode, 8, 2027, data)
    assert block[:28].hex() == "4642573100001005000007eb4132d14a1df91804eb78bc8266333127"
    assert block[28:4129] == data and not any(block[4129:])
    want_header, want_ack, want_data_bits, want_ack_bits = _VECTORS[mode]
    seen = []
    encode = fec.Code.encode
    map_bytes = scfde.map_bytes

    def observe_ofdm(code, raw):
        bits = encode(code, raw)
        seen.append((raw, _hash(bits)))
        return bits

    def observe_sc(raw, code):
        points = map_bytes(raw, code)
        labels = {v: i for i, v in enumerate(code.mapper)}
        ids = np.array([labels[v] for v in points], dtype=np.uint8)
        bits = np.unpackbits(ids[:, None], axis=1)[:, -code.bits:]
        seen.append((raw, _hash(bits)))
        return points

    monkeypatch.setattr(fec.Code, "encode", observe_ofdm)
    monkeypatch.setattr(scfde, "map_bytes", observe_sc)
    n = len(block) // frames.size(mode)
    iq = frames.render(block, mode, list(range(n)))
    assert len(seen) == n
    assert seen[0] == (bytes.fromhex(want_header) + block[:frames.size(mode)], want_data_bits)

    # Remove sequence 1 from a clean capture without modifying its neighbours.
    start = frames.GUARD + frames.codec(mode).samples(mode)
    iq[start:2*start-frames.GUARD] = 0
    rx = frames.Receiver(mode)
    key = rx.ingest(iq)
    assert key == (frames.tag(block), n)
    assert set(rx.groups[key]) == set(range(n)) - {1}
    reply = rx.reply(key)
    assert seen[-1] == (bytes.fromhex(want_ack), want_ack_bits)
    assert frames.read_receipt(reply, mode, *key) == set(range(n)) - {1}
