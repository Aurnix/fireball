"""Bounded streaming PCM acquisition and optional wall-clock playback simulation.

No audio device is opened. The receiver consumes PCM16 blocks just as it
would from a queue fed by an input callback. Demodulation runs in a worker,
never in an audio callback. See docs/HF_BENCH.md for timing conventions.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from . import AUDIO_FS, FS, audio, frames, ofdm

_DECIMATE = AUDIO_FS // FS
_BLOCK = AUDIO_FS // 50  # 20 ms
_PAD = 4 * _BLOCK
_FIR = _BLOCK // 2


@dataclass
class Clock:
    """In paced mode wait until each block would actually be available."""
    realtime: bool = False
    waited: float = 0.

    def until(self, deadline: float) -> None:
        if self.realtime:
            now = time.perf_counter()
            if deadline > now:
                time.sleep(deadline-now)
                self.waited += time.perf_counter()-now


class Window:
    """Blind sync across arbitrary chunk boundaries on one half-duplex leg.

    The scanner keeps a little history behind each detected frame edge. When
    a preamble is lost, one full frame plus filter margin is retained. No
    sample index, frame count, expected level or oscillator estimate is needed.
    """

    def __init__(self, mode: str, *, impulse_repair: bool = False):
        self.mode = mode
        self.impulse_repair = impulse_repair
        self.phy = frames.codec(mode)
        self.size = self.phy.samples(mode)*_DECIMATE
        self.next = self.size + _PAD
        self.count = self.origin = 0
        self.parts = []
        self.finished = False

    def push(self, pcm: np.ndarray) -> list[dict]:
        if self.finished:
            raise ValueError("Window already finished")
        if pcm.ndim != 1 or pcm.dtype != np.int16 or not 1 <= len(pcm) <= AUDIO_FS:
            raise ValueError("Use mono PCM16 blocks of at most one second")
        self.count += len(pcm)
        self.parts.append(pcm.copy())
        return self._scan(False) if self.count >= self.next else []

    def finish(self) -> list[dict]:
        self.finished = True
        return self._scan(True) if self.count-self.origin >= self.size-_PAD else []

    def _scan(self, final: bool) -> list[dict]:
        pcm = np.concatenate(self.parts)
        out = []
        consumed = self.count - self.size - _PAD
        # A blind search every half frame until we know where the next
        # preamble ought to be. The margin covers clock skew and filter tails.
        self.next = self.count + self.size//2
        opts = {"partials": True} if self.phy is ofdm and not final else {}
        if self.impulse_repair:
            opts["impulse_repair"] = True
        for d in self.phy.scan(audio.from_pcm(pcm), self.mode, **opts):
            start = self.origin + d["start"]*_DECIMATE
            end = start + self.size
            if not final and end + _FIR > self.count:
                self.next = min(self.next, end + _FIR)
                continue
            if end > self.count + _BLOCK:
                continue
            out.append(dict(d, start=start//_DECIMATE))
            consumed = max(consumed, end-_PAD)
            self.next = end + self.size + _FIR
        trim = max(0, consumed - self.origin)
        trim -= trim % _DECIMATE
        self.parts = [pcm[trim:].copy()]
        self.origin += trim
        return out


class Listener:
    """Determine when it is time to reply using only samples received so far.

    Feed continuous audio, including silence or idle receiver noise. The caller
    may time out or stop listening, but ending input never prompts a reply.
    """

    def __init__(self, rx: frames.Receiver, elapsed: float = 0.):
        self.rx, self.elapsed = rx, elapsed
        self.window = Window(rx.mode, impulse_repair=rx.impulse_repair)
        self.key = rx.accept([])
        self.done = False

    def push(self, pcm: np.ndarray) -> tuple[bytes, int] | None:
        if self.done:
            raise ValueError("Start a new listener after a reply")
        records = self.window.push(pcm)
        if records:
            self.key = self.rx.accept(records, self.elapsed, append=True)
        if self.key and self.window.count >= self.rx.reply_after_sample*_DECIMATE:
            self.done = True
            return self.key
        return None


def receive(pcm: np.ndarray, rx: frames.Receiver, elapsed: float, clock: Clock,
            anchor: float) -> tuple[tuple[bytes, int] | None, float, float]:
    """Return the response key, measured work and time still owed after the tail.

    In accelerated mode replay actual measured work on a single serial worker
    with PCM arrivals 20 ms apart. In paced mode also count scheduler jitter
    and any backlog carried into the final block.
    """
    listener = Listener(rx, elapsed)
    work = ready = 0.
    for i in range(0, len(pcm), _BLOCK):
        block = pcm[i:i+_BLOCK]
        available = (i+len(block))/AUDIO_FS
        clock.until(anchor+available)
        tic = time.perf_counter()
        key = listener.push(block)
        cost = time.perf_counter()-tic
        work += cost
        ready = max(ready, available) + cost
        if key is not None:
            if clock.realtime:
                ready = max(ready, time.perf_counter()-anchor)
            return key, work, max(0., ready - rx.reply_after_sample/FS)
    return None, work, 0.
