"""Hamlib `rigctld` TCP client, PTT controller abstractions, and mock server."""

from __future__ import annotations

from abc import ABC, abstractmethod
import socket
import threading
from typing import TextIO


class RigctldError(RuntimeError):
    """Raised when a rigctld command fails or the connection breaks."""


class PTTController(ABC):
    """Abstract transceiver PTT controller."""

    @abstractmethod
    def set_ptt(self, on: bool) -> None:
        """Key (True) or unkey (False) transmitter PTT."""

    @abstractmethod
    def get_ptt(self) -> bool:
        """Return current PTT state."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources, leaving PTT unkeyed."""

    def __enter__(self) -> PTTController:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.set_ptt(False)
        except Exception:
            pass
        self.close()


class NullPTTController(PTTController):
    """No-op / VOX PTT controller tracking local state only."""

    def __init__(self) -> None:
        self._ptt = False

    def set_ptt(self, on: bool) -> None:
        self._ptt = bool(on)

    def get_ptt(self) -> bool:
        return self._ptt

    def close(self) -> None:
        self._ptt = False


class RigctldClient(PTTController):
    """TCP client for Hamlib `rigctld` with automatic background TX watchdog.

    Supports PTT (`T`/`t`), VFO frequency (`F`/`f`), mode/passband (`M`/`m`),
    and S-meter strength (`l STRENGTH`). A daemon watchdog timer forcibly sends
    `T 0` if PTT remains asserted longer than `tx_watchdog_s`.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4532,
        timeout_s: float = 2.0,
        tx_watchdog_s: float = 20.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.tx_watchdog_s = float(tx_watchdog_s)

        self._lock = threading.RLock()
        self._sock: socket.socket | None = None
        self._reader: TextIO | None = None
        self._ptt_on = False
        self._ptt_gen = 0
        self._watchdog_timer: threading.Timer | None = None
        self.watchdog_tripped = False

    def connect(self) -> None:
        """Open TCP connection to rigctld (idempotent)."""
        with self._lock:
            if self._sock is not None:
                return
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            sock.settimeout(self.timeout_s)
            self._sock = sock
            self._reader = sock.makefile("r", encoding="ascii", newline="\n")

    def _ensure_connected(self) -> tuple[socket.socket, TextIO]:
        if self._sock is None or self._reader is None:
            self.connect()
        assert self._sock is not None and self._reader is not None
        return self._sock, self._reader

    def _send_lines(self, cmd: str, num_lines: int) -> list[str]:
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                sock, reader = self._ensure_connected()
                try:
                    sock.sendall((cmd.rstrip("\n") + "\n").encode("ascii"))
                    lines: list[str] = []
                    for _ in range(num_lines):
                        line = reader.readline()
                        if not line:
                            raise OSError(f"rigctld closed connection on command {cmd!r}")
                        lines.append(line.strip())
                    return lines
                except OSError as exc:
                    self._drop_socket_locked()
                    last_exc = exc
                    if attempt == 0:
                        continue
            raise RigctldError(f"rigctld I/O error on command {cmd!r}: {last_exc}") from last_exc

    def _check_rprt(self, cmd: str, line: str) -> None:
        if line.startswith("RPRT"):
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "0":
                return
            raise RigctldError(f"rigctld rejected {cmd!r}: {line}")
        raise RigctldError(f"unexpected rigctld response to {cmd!r}: {line!r}")

    def _cancel_watchdog_locked(self) -> None:
        timer = self._watchdog_timer
        self._watchdog_timer = None
        if timer is not None:
            timer.cancel()

    def _arm_watchdog_locked(self, gen: int) -> None:
        self._cancel_watchdog_locked()
        if self.tx_watchdog_s <= 0.0:
            return
        timer = threading.Timer(self.tx_watchdog_s, self._on_watchdog, args=(gen,))
        timer.daemon = True
        self._watchdog_timer = timer
        timer.start()

    def _on_watchdog(self, gen: int) -> None:
        with self._lock:
            if gen != self._ptt_gen or not self._ptt_on:
                return
            self._watchdog_timer = None
            try:
                if self._sock is not None and self._reader is not None:
                    self._send_lines("T 0", 1)
            except Exception:
                pass
            finally:
                self._ptt_on = False
                self._ptt_gen += 1
                self.watchdog_tripped = True

    def set_ptt(self, on: bool) -> None:
        want_on = bool(on)
        with self._lock:
            self._cancel_watchdog_locked()
            self._ptt_gen += 1
            gen = self._ptt_gen
            cmd = "T 1" if want_on else "T 0"
            (resp,) = self._send_lines(cmd, 1)
            self._check_rprt(cmd, resp)
            self._ptt_on = want_on
            if want_on:
                self.watchdog_tripped = False
                self._arm_watchdog_locked(gen)

    def get_ptt(self) -> bool:
        (resp,) = self._send_lines("t", 1)
        if resp.startswith("RPRT"):
            raise RigctldError(f"rigctld get_ptt error: {resp}")
        try:
            return int(resp) != 0
        except ValueError as exc:
            raise RigctldError(f"invalid get_ptt response: {resp!r}") from exc

    def get_freq(self) -> float:
        (resp,) = self._send_lines("f", 1)
        if resp.startswith("RPRT"):
            raise RigctldError(f"rigctld get_freq error: {resp}")
        try:
            return float(resp)
        except ValueError as exc:
            raise RigctldError(f"invalid get_freq response: {resp!r}") from exc

    def set_freq(self, freq_hz: float) -> None:
        cmd = f"F {int(round(float(freq_hz)))}"
        (resp,) = self._send_lines(cmd, 1)
        self._check_rprt(cmd, resp)

    def get_mode(self) -> tuple[str, int]:
        lines = self._send_lines("m", 2)
        if lines[0].startswith("RPRT"):
            raise RigctldError(f"rigctld get_mode error: {lines[0]}")
        try:
            return lines[0], int(round(float(lines[1])))
        except ValueError as exc:
            raise RigctldError(f"invalid get_mode response: {lines!r}") from exc

    def set_mode(self, mode: str, passband_hz: int = 0) -> None:
        cmd = f"M {mode} {int(passband_hz)}"
        (resp,) = self._send_lines(cmd, 1)
        self._check_rprt(cmd, resp)

    def get_s_meter(self) -> float:
        (resp,) = self._send_lines("l STRENGTH", 1)
        if resp.startswith("RPRT"):
            raise RigctldError(f"rigctld get_s_meter error: {resp}")
        try:
            return float(resp)
        except ValueError as exc:
            raise RigctldError(f"invalid get_s_meter response: {resp!r}") from exc

    def _drop_socket_locked(self) -> None:
        reader = self._reader
        sock = self._sock
        self._reader = None
        self._sock = None
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._cancel_watchdog_locked()
            self._ptt_gen += 1
            if self._ptt_on and self._sock is not None:
                try:
                    self._send_lines("T 0", 1)
                except Exception:
                    pass
            self._ptt_on = False
            self._drop_socket_locked()

    def __enter__(self) -> RigctldClient:
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        with self._lock:
            if self._ptt_on and self._sock is not None:
                try:
                    self.set_ptt(False)
                except Exception:
                    pass
        self.close()


class MockRigctldServer:
    """Lightweight localhost TCP server speaking the Hamlib rigctld text protocol."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        freq_hz: float = 14074000.0,
        mode: str = "PKTUSB",
        passband_hz: int = 2400,
        s_meter_db: float = -6.0,
    ) -> None:
        self.host = str(host)
        self._requested_port = int(port)
        self.port = int(port)

        self._lock = threading.Lock()
        self.ptt: bool = False
        self.freq_hz: float = float(freq_hz)
        self.mode: str = str(mode)
        self.passband_hz: int = int(passband_hz)
        self.s_meter_db: float = float(s_meter_db)
        self.command_log: list[str] = []

        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []

    def start(self) -> MockRigctldServer:
        if self._server_sock is not None:
            return self
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self._requested_port))
        srv.listen(8)
        srv.settimeout(0.05)
        self.port = int(srv.getsockname()[1])
        self._server_sock = srv
        self._stop_event.clear()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        srv = self._server_sock
        self._server_sock = None
        if srv is not None:
            try:
                srv.close()
            except Exception:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=1.0)
            self._accept_thread = None
        for t in self._client_threads:
            t.join(timeout=0.5)
        self._client_threads.clear()

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            srv = self._server_sock
            if srv is None:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            t.start()
            self._client_threads.append(t)

    def _handle_command(self, line: str) -> str | None:
        parts = line.split()
        if not parts:
            return None
        cmd = parts[0]
        with self._lock:
            self.command_log.append(line)
            if cmd == "T" and len(parts) >= 2:
                try:
                    self.ptt = int(parts[1]) != 0
                except ValueError:
                    return "RPRT -1\n"
                return "RPRT 0\n"
            if cmd == "t":
                return "1\n" if self.ptt else "0\n"
            if cmd == "F" and len(parts) >= 2:
                try:
                    self.freq_hz = float(parts[1])
                except ValueError:
                    return "RPRT -1\n"
                return "RPRT 0\n"
            if cmd == "f":
                return f"{int(round(self.freq_hz))}\n"
            if cmd == "M" and len(parts) >= 2:
                self.mode = parts[1]
                if len(parts) >= 3:
                    try:
                        self.passband_hz = int(round(float(parts[2])))
                    except ValueError:
                        return "RPRT -1\n"
                return "RPRT 0\n"
            if cmd == "m":
                return f"{self.mode}\n{self.passband_hz}\n"
            if cmd == "l" and len(parts) >= 2 and parts[1].upper() == "STRENGTH":
                return f"{int(round(self.s_meter_db))}\n"
            if cmd in ("q", "quit"):
                return None
            return "RPRT -1\n"

    def _handle_client(self, conn: socket.socket) -> None:
        conn.settimeout(0.2)
        buf = bytearray()
        try:
            with conn:
                while not self._stop_event.is_set():
                    try:
                        chunk = conn.recv(1024)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while b"\n" in buf:
                        idx = buf.index(b"\n")
                        line = bytes(buf[:idx]).decode("ascii", errors="replace").strip()
                        del buf[: idx + 1]
                        if not line:
                            continue
                        if line in ("q", "quit"):
                            return
                        reply = self._handle_command(line)
                        if reply is None:
                            return
                        conn.sendall(reply.encode("ascii"))
        except OSError:
            pass

    def __enter__(self) -> MockRigctldServer:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
