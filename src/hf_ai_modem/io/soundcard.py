"""Audio I/O backends: live soundcard (sounddevice) and deterministic loopback hub."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import threading
import time
from typing import Callable

import numpy as np

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional runtime fallback
    sd = None  # type: ignore[assignment]


def list_audio_devices() -> list[dict]:
    """Return available audio devices via sounddevice, or [] if unavailable."""
    if sd is None:
        return []
    try:
        raw = sd.query_devices()
    except Exception:
        return []
    devices: list[dict] = []
    for idx, dev in enumerate(raw):
        entry = dict(dev)
        entry.setdefault("index", idx)
        devices.append(entry)
    return devices


def _resolve_device(spec: int | str | None, *, kind: str) -> int | str | None:
    """Resolve a sounddevice index or case-insensitive substring name."""
    if spec is None or isinstance(spec, int):
        return spec
    target = spec.lower()
    chan_key = "max_input_channels" if kind == "input" else "max_output_channels"
    for dev in list_audio_devices():
        name = str(dev.get("name", "")).lower()
        if target in name and int(dev.get(chan_key, 0)) > 0:
            return int(dev["index"])
    raise ValueError(f"No {kind} audio device matching substring {spec!r}")


class _SampleQueue:
    """Thread-safe FIFO sample buffer backed by deque[np.ndarray] with cap."""

    def __init__(self, max_samples: int) -> None:
        self._max_samples = max(1, int(max_samples))
        self._chunks: deque[np.ndarray] = deque()
        self._available = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

    @property
    def available(self) -> int:
        with self._lock:
            return self._available

    def push(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        with self._cond:
            self._chunks.append(arr.copy())
            self._available += arr.size
            while self._available > self._max_samples and self._chunks:
                excess = self._available - self._max_samples
                head = self._chunks[0]
                if head.size <= excess:
                    self._chunks.popleft()
                    self._available -= head.size
                else:
                    self._chunks[0] = head[excess:].copy()
                    self._available -= excess
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._chunks.clear()
            self._available = 0
            self._cond.notify_all()

    def wake_all(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def pop_available(self, max_samples: int) -> np.ndarray:
        """Non-blocking pop of up to `max_samples` currently buffered samples."""
        if max_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            take = min(int(max_samples), self._available)
            return self._pop_locked(take)

    def pop_exact(
        self,
        num_samples: int,
        timeout_s: float,
        stop_check: Callable[[], bool] | None = None,
    ) -> np.ndarray | None:
        """Block until `num_samples` are available or timeout/stop occurs."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._available < num_samples:
                if stop_check is not None and stop_check():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)
            return self._pop_locked(num_samples)

    def wait_for_data(
        self,
        num_samples: int,
        timeout_s: float,
        stop_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Wait up to timeout_s for `num_samples`, returning whatever arrived."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._available < num_samples:
                if stop_check is not None and stop_check():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)
            take = min(int(num_samples), self._available)
            return self._pop_locked(take)

    def _pop_locked(self, count: int) -> np.ndarray:
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        parts: list[np.ndarray] = []
        need = count
        while need > 0 and self._chunks:
            head = self._chunks[0]
            if head.size <= need:
                parts.append(self._chunks.popleft())
                self._available -= head.size
                need -= head.size
            else:
                parts.append(head[:need])
                self._chunks[0] = head[need:]
                self._available -= need
                need = 0
        if len(parts) == 1:
            return parts[0].astype(np.float32, copy=False)
        return np.concatenate(parts).astype(np.float32, copy=False)


class AudioBackend(ABC):
    """Abstract real-audio mono float32 transceiver transport."""

    @property
    @abstractmethod
    def fs_audio(self) -> int:
        """Audio sample rate in Hz."""

    @abstractmethod
    def start(self) -> None:
        """Open and start audio capture/playback."""

    @abstractmethod
    def stop(self) -> None:
        """Stop audio capture/playback and release resources."""

    @abstractmethod
    def read_audio(self, num_samples: int, timeout_s: float = 1.0) -> np.ndarray | None:
        """Read `num_samples` float32 mono samples, or None on timeout/stop."""

    @abstractmethod
    def write_audio(self, samples: np.ndarray) -> None:
        """Transmit `samples` (float32 mono)."""

    @abstractmethod
    def flush_rx(self) -> None:
        """Discard any queued RX audio samples."""

    def __enter__(self) -> AudioBackend:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class SoundcardAudioBackend(AudioBackend):
    """Live soundcard backend wrapping sounddevice InputStream + OutputStream.

    Provides thread-safe RX buffering and half-duplex TX gating (drops RX
    samples captured while TX is active plus a configurable post-TX mute tail).
    """

    def __init__(
        self,
        *,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        fs_audio: int = 48000,
        blocksize: int = 960,
        post_tx_mute_ms: float = 30.0,
        max_rx_buffer_s: float = 30.0,
    ) -> None:
        if fs_audio <= 0:
            raise ValueError(f"fs_audio must be positive, got {fs_audio}")
        if blocksize <= 0:
            raise ValueError(f"blocksize must be positive, got {blocksize}")
        self._fs_audio = int(fs_audio)
        self._blocksize = int(blocksize)
        self._input_device_spec = input_device
        self._output_device_spec = output_device
        self._post_tx_mute_s = max(0.0, float(post_tx_mute_ms) / 1000.0)
        self._rx_queue = _SampleQueue(int(round(max_rx_buffer_s * self._fs_audio)))

        self._tx_lock = threading.Lock()
        self._tx_active = False
        self._mute_until = 0.0
        self._running = False

        self._in_stream = None
        self._out_stream = None

    @property
    def fs_audio(self) -> int:
        return self._fs_audio

    def _is_rx_gated(self) -> bool:
        return self._tx_active or (time.monotonic() < self._mute_until)

    def _on_rx(self, indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ARG002
        if self._is_rx_gated():
            return
        self._rx_queue.push(indata[:, 0])

    def start(self) -> None:
        if self._running:
            return
        if sd is None:
            raise RuntimeError("sounddevice is not installed")
        in_dev = _resolve_device(self._input_device_spec, kind="input")
        out_dev = _resolve_device(self._output_device_spec, kind="output")
        self._rx_queue.clear()
        self._in_stream = sd.InputStream(
            device=in_dev,
            samplerate=self._fs_audio,
            blocksize=self._blocksize,
            channels=1,
            dtype="float32",
            callback=self._on_rx,
        )
        self._out_stream = sd.OutputStream(
            device=out_dev,
            samplerate=self._fs_audio,
            blocksize=self._blocksize,
            channels=1,
            dtype="float32",
        )
        try:
            self._in_stream.start()
            self._out_stream.start()
        except Exception:
            self.stop()
            raise
        self._running = True

    def stop(self) -> None:
        self._running = False
        self._rx_queue.wake_all()
        for attr in ("_in_stream", "_out_stream"):
            stream = getattr(self, attr)
            setattr(self, attr, None)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass

    def read_audio(self, num_samples: int, timeout_s: float = 1.0) -> np.ndarray | None:
        if not self._running and num_samples > 0:
            return None
        return self._rx_queue.pop_exact(
            int(num_samples),
            timeout_s,
            stop_check=lambda: not self._running,
        )

    def write_audio(self, samples: np.ndarray) -> None:
        if not self._running or self._out_stream is None:
            raise RuntimeError("SoundcardAudioBackend is not started")
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        with self._tx_lock:
            self._tx_active = True
            try:
                self._out_stream.write(arr.reshape(-1, 1))
            finally:
                self._mute_until = time.monotonic() + self._post_tx_mute_s
                self._tx_active = False

    def flush_rx(self) -> None:
        self._rx_queue.clear()


class LoopbackAudioHub:
    """Deterministic two-station real-audio virtual cable for tests & benchmarks.

    Audio written by station A is passed through `channel_fn` (when set) and
    delivered to station B's RX queue (and vice versa). When a peer is silent,
    continuous Gaussian background noise of std `noise_std` is synthesized so
    RX detectors always observe a realistic continuous noise floor.
    """

    def __init__(
        self,
        *,
        fs_audio: int = 48000,
        channel_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        noise_std: float = 0.0,
        seed: int | None = 0,
        realtime: bool = False,
        max_buffer_s: float = 60.0,
    ) -> None:
        if fs_audio <= 0:
            raise ValueError(f"fs_audio must be positive, got {fs_audio}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be non-negative, got {noise_std}")
        self.fs_audio = int(fs_audio)
        self.channel_fn = channel_fn
        self.noise_std = float(noise_std)
        self.realtime = bool(realtime)

        max_samples = int(round(max_buffer_s * self.fs_audio))
        self._queues = {
            "A": _SampleQueue(max_samples),
            "B": _SampleQueue(max_samples),
        }
        base_seed = None if seed is None else int(seed)
        self._rngs = {
            "A": np.random.default_rng(None if base_seed is None else base_seed),
            "B": np.random.default_rng(None if base_seed is None else base_seed + 1),
        }
        self._rng_locks = {"A": threading.Lock(), "B": threading.Lock()}
        self.station_a = VirtualAudioEndpoint(self, "A")
        self.station_b = VirtualAudioEndpoint(self, "B")

    def _peer_name(self, name: str) -> str:
        return "B" if name == "A" else "A"

    def _deliver(self, sender: str, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        if self.channel_fn is not None:
            out = np.asarray(self.channel_fn(arr.copy()), dtype=np.float32).ravel()
        else:
            out = arr
        peer = self._peer_name(sender)
        self._queues[peer].push(out)

    def _sample_noise(self, receiver: str, count: int) -> np.ndarray:
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        if self.noise_std == 0.0:
            return np.zeros(count, dtype=np.float32)
        with self._rng_locks[receiver]:
            return self._rngs[receiver].normal(0.0, self.noise_std, size=count).astype(np.float32)

    def _receive(
        self,
        receiver: str,
        num_samples: int,
        timeout_s: float,
        stop_check: Callable[[], bool],
    ) -> np.ndarray | None:
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        q = self._queues[receiver]
        if self.realtime:
            target_wait = min(max(0.0, float(timeout_s)), float(num_samples) / float(self.fs_audio))
            data = q.wait_for_data(num_samples, target_wait, stop_check=stop_check)
        else:
            data = q.pop_available(num_samples)
        if stop_check():
            return None
        shortfall = num_samples - data.size
        if shortfall <= 0:
            return data
        if not self.realtime and data.size == 0:
            # Yield briefly when peer is silent in fast-loopback mode so idle noise synthesis
            # does not spin at 100% CPU and starve peer / L4 worker threads on the Python GIL.
            time.sleep(0.002)
        noise = self._sample_noise(receiver, shortfall)
        if data.size == 0:
            return noise
        return np.concatenate([data, noise]).astype(np.float32, copy=False)

    def flush(self, name: str) -> None:
        self._queues[name].clear()

    def wake(self, name: str) -> None:
        self._queues[name].wake_all()


class VirtualAudioEndpoint(AudioBackend):
    """One station endpoint attached to a `LoopbackAudioHub`."""

    def __init__(self, hub: LoopbackAudioHub, name: str) -> None:
        self._hub = hub
        self.name = name
        self._running = False
        self._next_tx_done = 0.0

    @property
    def fs_audio(self) -> int:
        return self._hub.fs_audio

    def start(self) -> None:
        self._running = True
        self._next_tx_done = time.monotonic()

    def stop(self) -> None:
        self._running = False
        self._hub.wake(self.name)

    def read_audio(self, num_samples: int, timeout_s: float = 1.0) -> np.ndarray | None:
        if not self._running and num_samples > 0:
            return None
        return self._hub._receive(
            self.name,
            int(num_samples),
            timeout_s,
            stop_check=lambda: not self._running,
        )

    def write_audio(self, samples: np.ndarray) -> None:
        if not self._running:
            raise RuntimeError(f"VirtualAudioEndpoint({self.name}) is not started")
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        self._hub._deliver(self.name, arr)
        if self._hub.realtime:
            now = time.monotonic()
            dur = float(arr.size) / float(self.fs_audio)
            deadline = max(now, self._next_tx_done) + dur
            self._next_tx_done = deadline
            sleep_s = deadline - now
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    def flush_rx(self) -> None:
        self._hub.flush(self.name)
