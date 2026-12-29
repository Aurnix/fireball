"""Deterministic lossless byte-level BPE tokenizer (4,096 vocab, zero runtime deps).

Vocabulary layout (pinned for 1-to-1 Python <-> X6100 C99 portability):
  - IDs 0..255   : Raw single bytes 0x00..0xFF (guarantees 100% lossless round-trip
                   on arbitrary UTF-8, code, JSON, symbols, and raw binary).
  - ID  256      : <EOS> (enables ts_sms-style zero-length-header short frames).
  - IDs 257..V-1 : Ordered BPE merges (each merge combines two earlier token IDs).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Iterable, Sequence

EOS_TOKEN_ID: int = 256
FIRST_MERGE_ID: int = 257
DEFAULT_VOCAB_SIZE: int = 4096

# Exhaustive byte-partition pre-splitter (15-line ctype loop in C99; covers 0x00..0xFF losslessly)
_PIECE_RE = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


@dataclass
class ByteBPETokenizer:
    """Self-contained deterministic byte-level BPE tokenizer."""

    merges: list[tuple[int, int]]  # ordered merge pairs; index k -> token ID (257 + k)

    def __post_init__(self) -> None:
        self.vocab_size: int = FIRST_MERGE_ID + len(self.merges)
        self._pair_to_id: dict[tuple[int, int], int] = {
            pair: FIRST_MERGE_ID + i for i, pair in enumerate(self.merges)
        }
        self._id_to_bytes: list[bytes] = [bytes([b]) for b in range(256)] + [b""]
        for a, b in self.merges:
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])
        self._piece_cache: dict[bytes, tuple[int, ...]] = {}

    def _encode_piece(self, piece: bytes) -> tuple[int, ...]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached

        tokens = list(piece)
        pair_to_id = self._pair_to_id
        if pair_to_id:
            while len(tokens) >= 2:
                best_rank = 1 << 30
                best_pair: tuple[int, int] | None = None
                prev = tokens[0]
                for cur in tokens[1:]:
                    p = (prev, cur)
                    tid = pair_to_id.get(p)
                    if tid is not None and tid < best_rank:
                        best_rank = tid
                        best_pair = p
                    prev = cur
                if best_pair is None:
                    break
                a, b = best_pair
                merged: list[int] = []
                i = 0
                n = len(tokens)
                while i < n:
                    if i + 1 < n and tokens[i] == a and tokens[i + 1] == b:
                        merged.append(best_rank)
                        i += 2
                    else:
                        merged.append(tokens[i])
                        i += 1
                tokens = merged

        res = tuple(tokens)
        if len(piece) <= 64 and len(self._piece_cache) < 65536:
            self._piece_cache[piece] = res
        return res

    def encode(self, data: bytes, *, add_eos: bool = False) -> list[int]:
        """Deterministically encode arbitrary bytes into token IDs (100% lossless)."""
        if not data:
            return [EOS_TOKEN_ID] if add_eos else []
        out: list[int] = []
        for m in _PIECE_RE.finditer(data):
            piece = m.group(0)
            if len(piece) <= 128:
                out.extend(self._encode_piece(piece))
            else:
                for off in range(0, len(piece), 128):
                    out.extend(self._encode_piece(piece[off : off + 128]))
        if add_eos:
            out.append(EOS_TOKEN_ID)
        return out

    def encode_chunked(
        self,
        data: bytes,
        *,
        chunk_bytes: int = 256,  # kept for API compatibility
        add_eos: bool = False,
    ) -> list[int]:
        """Alias to fast piece-wise deterministic `encode()`."""
        return self.encode(data, add_eos=add_eos)

    def decode(self, tokens: Sequence[int]) -> bytes:
        """Deterministically decode token IDs back to exact raw bytes (stops at <EOS>)."""
        parts: list[bytes] = []
        table = self._id_to_bytes
        for tid in tokens:
            if tid == EOS_TOKEN_ID:
                break
            if tid < 0 or tid >= self.vocab_size:
                raise ValueError(f"Out-of-range token ID: {tid}")
            parts.append(table[tid])
        return b"".join(parts)

    def token_bytes(self, tid: int) -> bytes:
        return self._id_to_bytes[tid]

    def save(self, path: str | Path) -> str:
        """Save tokenizer to deterministic JSON and return its SHA-256 hex digest."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "hf_ai_modem_byte_bpe_v1",
            "eos_id": EOS_TOKEN_ID,
            "vocab_size": self.vocab_size,
            "merges": self.merges,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        p.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        raw = Path(path).read_bytes()
        obj = json.loads(raw.decode("utf-8"))
        if obj.get("format") != "hf_ai_modem_byte_bpe_v1":
            raise ValueError(f"Unknown tokenizer format: {obj.get('format')!r}")
        merges = [(int(a), int(b)) for a, b in obj["merges"]]
        return cls(merges=merges)

    @classmethod
    def train_from_corpus(
        cls,
        chunks: Iterable[bytes],
        *,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        min_pair_freq: int = 4,
        max_unique_pieces: int = 60_000,
    ) -> "ByteBPETokenizer":
        """Fast incremental-heap frequency-weighted byte-BPE trainer (zero external deps)."""
        num_merges = max(0, vocab_size - FIRST_MERGE_ID)
        if num_merges == 0:
            return cls(merges=[])

        piece_counter: Counter[bytes] = Counter()
        for chunk in chunks:
            if not chunk:
                continue
            for m in _PIECE_RE.finditer(chunk):
                p = m.group(0)
                if len(p) <= 64:
                    piece_counter[p] += 1

        top_pieces = piece_counter.most_common(max_unique_pieces)
        words: list[list[int]] = [list(p) for p, _ in top_pieces]
        freqs: list[int] = [f for _, f in top_pieces]

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wi, w in enumerate(words):
            f = freqs[wi]
            for j in range(len(w) - 1):
                p = (w[j], w[j + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wi)

        # Max-heap with deterministic tie-breaking on (pair[0], pair[1])
        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, p) for p, cnt in pair_counts.items() if cnt >= min_pair_freq
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        for step in range(num_merges):
            best_pair: tuple[int, int] | None = None
            best_cnt = 0
            while heap:
                neg_c, p = heapq.heappop(heap)
                cur_c = pair_counts.get(p, 0)
                if cur_c == -neg_c and cur_c >= min_pair_freq:
                    best_pair = p
                    best_cnt = cur_c
                    break
            if best_pair is None or best_cnt < min_pair_freq:
                break

            new_id = FIRST_MERGE_ID + step
            merges.append(best_pair)
            a, b = best_pair

            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            dirty_pairs: set[tuple[int, int]] = set()

            for wi in affected:
                w = words[wi]
                f = freqs[wi]
                # Remove old pair contributions for this word
                for j in range(len(w) - 1):
                    op = (w[j], w[j + 1])
                    if op != best_pair:
                        pair_counts[op] -= f
                        dirty_pairs.add(op)
                        s = pair_to_words.get(op)
                        if s is not None:
                            s.discard(wi)

                # Apply merge (a, b) -> new_id
                nw: list[int] = []
                i = 0
                n = len(w)
                while i < n:
                    if i + 1 < n and w[i] == a and w[i + 1] == b:
                        nw.append(new_id)
                        i += 2
                    else:
                        nw.append(w[i])
                        i += 1
                words[wi] = nw

                # Add new pair contributions for this word
                for j in range(len(nw) - 1):
                    np_ = (nw[j], nw[j + 1])
                    pair_counts[np_] += f
                    pair_to_words[np_].add(wi)
                    dirty_pairs.add(np_)

            for dp in dirty_pairs:
                c = pair_counts.get(dp, 0)
                if c >= min_pair_freq:
                    heapq.heappush(heap, (-c, dp))

        return cls(merges=merges)
