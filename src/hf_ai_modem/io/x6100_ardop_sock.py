"""OpenX6X00 radio bridge: `/run/ardop.sock` (SOCK_SEQPACKET) + `rigctld` (127.0.0.1:4532).

On OpenX6X00 Turbo, `x6100_gui` owns the radio's audio path and exposes a single
`SOCK_SEQPACKET` Unix socket at `/run/ardop.sock` for external Winlink/digital
modems (`ardopcf`, `Mercury`, `XARA`), avoiding ALSA contention and the STM32
`HW_RECORD` built-in speaker mux conflict.
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
import threading
import time

import numpy as np

from hf_ai_modem.io.audio_dsp import generate_cwid_audio
from hf_ai_modem.io.rigctld import PTTController, RigctldClient
from hf_ai_modem.io.soundcard import AudioBackend, _SampleQueue


DEFAULT_ARDOP_SOCK = "/run/ardop.sock"
DEFAULT_RIGCTLD_HOST = "127.0.0.1"
DEFAULT_RIGCTLD_PORT = 4532


def is_seqpacket_supported() -> bool:
    """Return True when this Python/OS build supports AF_UNIX + SOCK_SEQPACKET."""
    return hasattr(socket, "AF_UNIX") and hasattr(socket, "SOCK_SEQPACKET")


def pcm16_to_float32(data: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit PCM bytes into float32 mono [-1, 1]."""
    if len(data) % 2 != 0:
        raise ValueError(f"PCM16 byte length must be even, got {len(data)}")
    if not data:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / np.float32(32768.0)


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert float32 mono samples [-1, 1] into little-endian signed 16-bit PCM bytes."""
    arr = np.asarray(samples, dtype=np.float32).ravel()
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


@dataclass(frozen=True)
class X6100RadioConfig:
    ardop_sock_path: str = DEFAULT_ARDOP_SOCK
    rigctld_host: str = DEFAULT_RIGCTLD_HOST
    rigctld_port: int = DEFAULT_RIGCTLD_PORT
    callsign: str = "N0CALL"
    enable_cwid_on_close: bool = True
    fs_audio: int = 12000
    packet_samples: int = 240
    tx_watchdog_s: float = 20.0
    post_tx_mute_ms: float = 30.0
    max_rx_buffer_s: float = 30.0
    connect_timeout_s: float = 5.0


class X6100ArdopSocketBridge(AudioBackend):
    """Live OpenX6X00 `/run/ardop.sock` (SOCK_SEQPACKET) audio + `rigctld` PTT bridge.

    On platforms without `AF_UNIX`/`SOCK_SEQPACKET` (such as Windows), importing
    and instantiating the bridge succeeds, and `start()`/`connect()` raises a
    clear `RuntimeError`.
    """

    def __init__(
        self,
        cfg: X6100RadioConfig | None = None,
        *,
        rig: PTTController | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else X6100RadioConfig()
        self.rig: PTTController = (
            rig
            if rig is not None
            else RigctldClient(
                host=self.cfg.rigctld_host,
                port=self.cfg.rigctld_port,
                timeout_s=self.cfg.connect_timeout_s,
                tx_watchdog_s=self.cfg.tx_watchdog_s,
            )
        )
        self._rx_queue = _SampleQueue(int(round(self.cfg.max_rx_buffer_s * self.cfg.fs_audio)))
        self._post_tx_mute_s = max(0.0, float(self.cfg.post_tx_mute_ms) / 1000.0)
        self._tx_lock = threading.Lock()
        self._tx_active = False
        self._mute_until = 0.0
        self._running = False
        self._sock: socket.socket | None = None
        self._rx_thread: threading.Thread | None = None

    @property
    def fs_audio(self) -> int:
        return int(self.cfg.fs_audio)

    def _is_rx_gated(self) -> bool:
        return self._tx_active or (time.monotonic() < self._mute_until)

    def connect(self) -> None:
        """Connect to `/run/ardop.sock` and `rigctld` (alias for `start()`)."""
        self.start()

    def start(self) -> None:
        if self._running:
            return
        if not is_seqpacket_supported():
            raise RuntimeError(
                "AF_UNIX/SOCK_SEQPACKET is not supported on this platform; "
                "X6100ArdopSocketBridge requires Linux/OpenX6X00."
            )
        af_unix = getattr(socket, "AF_UNIX")
        sock_seqpacket = getattr(socket, "SOCK_SEQPACKET")

        if isinstance(self.rig, RigctldClient):
            self.rig.connect()

        sock = socket.socket(af_unix, sock_seqpacket)
        sock.settimeout(self.cfg.connect_timeout_s)
        try:
            sock.connect(self.cfg.ardop_sock_path)
            sock.settimeout(0.2)
        except Exception:
            sock.close()
            self.rig.close()
            raise

        self._rx_queue.clear()
        self._sock = sock
        self._running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()

    def _rx_loop(self) -> None:
        max_bytes = max(4096, int(self.cfg.packet_samples) * 4 * 2)
        while self._running and self._sock is not None:
            try:
                pkt = self._sock.recv(max_bytes)
            except socket.timeout:
                continue
            except OSError:
                break
            if not pkt:
                break
            if self._is_rx_gated():
                continue
            if len(pkt) % 2 != 0:
                continue
            self._rx_queue.push(pcm16_to_float32(pkt))
        self._running = False
        self._rx_queue.wake_all()

    def stop(self) -> None:
        was_running = self._running
        self._running = False
        self._rx_queue.wake_all()
        if was_running:
            try:
                self.rig.set_ptt(False)
            except Exception:
                pass
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.0)
            self._rx_thread = None
        try:
            self.rig.close()
        except Exception:
            pass

    def close(self) -> None:
        self.stop()

    def set_ptt(self, on: bool) -> None:
        self.rig.set_ptt(on)

    def get_ptt(self) -> bool:
        return self.rig.get_ptt()

    def read_audio(self, num_samples: int, timeout_s: float = 1.0) -> np.ndarray | None:
        if not self._running and num_samples > 0:
            return None
        return self._rx_queue.pop_exact(
            int(num_samples),
            timeout_s,
            stop_check=lambda: not self._running,
        )

    def write_audio(self, samples: np.ndarray) -> None:
        if not self._running or self._sock is None:
            raise RuntimeError("X6100ArdopSocketBridge is not connected")
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        pkt_n = max(1, int(self.cfg.packet_samples))
        with self._tx_lock:
            self._tx_active = True
            try:
                for off in range(0, arr.size, pkt_n):
                    pkt = float32_to_pcm16(arr[off : off + pkt_n])
                    self._sock.send(pkt)
            finally:
                self._mute_until = time.monotonic() + self._post_tx_mute_s
                self._tx_active = False

    def send_cwid(self, *, wpm: float = 20.0, tone_hz: float = 750.0, gain: float = 0.25) -> None:
        """Transmit shaped Morse CW ID using `cfg.callsign`."""
        audio = generate_cwid_audio(
            self.cfg.callsign,
            wpm=wpm,
            tone_hz=tone_hz,
            fs_audio=self.cfg.fs_audio,
            gain=gain,
        )
        if audio.size > 0:
            self.write_audio(audio)

    def flush_rx(self) -> None:
        self._rx_queue.clear()
