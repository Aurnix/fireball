"""TCP TNC Command + Data server for Fireball (VARA/ARDOP-style localhost interface).

Ports (configurable, bind 127.0.0.1 by default):
  - Command port (default 8300): line-oriented ASCII control & async status events
      Commands:
        MYCALL <call>
        CONNECT <peer_call>
        DISCONNECT
        ABORT
        PING <peer_call>
        BW <500|1200|2400|2700>
        L4 <ON|OFF>
        BURST <1..5>
        STATUS
        DEVICES
        QUIT
      Async status lines pushed to connected command clients:
        STATE <IDLE|CALLING|CONNECTED|DISCONNECTING> [peer]
        CONNECTED <peer> MCS <id> SNR <db>
        DISCONNECTED <peer>
        PTT <ON|OFF>
        SNR <db> MCS <id> ACK <bitmap>
        PING <src> SNR <db>
        PONG <src> SNR <db>
        RX <n> BYTES
        CWID <call>
  - Data port (default 8301): raw byte stream (or length/chunked frames); bytes written
    by the host app are queued via `daemon.send_data()`, and received ARQ messages are
    forwarded immediately to connected data clients.
"""

from __future__ import annotations

import json
import socket
import threading
from typing import TYPE_CHECKING

from hf_ai_modem.io.soundcard import list_audio_devices

if TYPE_CHECKING:
    from hf_ai_modem.arq.session import FireballDaemon


class FireballTNCServer:
    """Dual-port localhost TCP TNC server wrapping a `FireballDaemon`."""

    def __init__(
        self,
        daemon: FireballDaemon,
        *,
        host: str = "127.0.0.1",
        cmd_port: int = 8300,
        data_port: int = 8301,
    ) -> None:
        self.daemon = daemon
        self.host = host
        self._req_cmd_port = int(cmd_port)
        self._req_data_port = int(data_port)
        self.cmd_port: int = self._req_cmd_port
        self.data_port: int = self._req_data_port

        self._stop_ev = threading.Event()
        self._cmd_sock: socket.socket | None = None
        self._data_sock: socket.socket | None = None
        self._clients_lock = threading.Lock()
        self._cmd_clients: list[socket.socket] = []
        self._data_clients: list[socket.socket] = []
        self._threads: list[threading.Thread] = []

        # Hook daemon callbacks (chaining any existing callbacks cleanly)
        self._prev_on_event = daemon._on_event
        self._prev_on_rx = daemon._on_rx_data
        daemon._on_event = self._handle_daemon_event
        daemon._on_rx_data = self._handle_daemon_rx

    def start(self) -> None:
        self._stop_ev.clear()
        self._cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._cmd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._cmd_sock.bind((self.host, self._req_cmd_port))
        self._cmd_sock.listen(8)
        self._cmd_sock.settimeout(0.25)
        self.cmd_port = int(self._cmd_sock.getsockname()[1])

        self._data_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._data_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._data_sock.bind((self.host, self._req_data_port))
        self._data_sock.listen(8)
        self._data_sock.settimeout(0.25)
        self.data_port = int(self._data_sock.getsockname()[1])

        t_cmd = threading.Thread(target=self._accept_loop, args=(self._cmd_sock, True), daemon=True)
        t_data = threading.Thread(target=self._accept_loop, args=(self._data_sock, False), daemon=True)
        self._threads = [t_cmd, t_data]
        t_cmd.start()
        t_data.start()

    def stop(self) -> None:
        self._stop_ev.set()
        for s in (self._cmd_sock, self._data_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        with self._clients_lock:
            all_clients = list(self._cmd_clients) + list(self._data_clients)
            self._cmd_clients.clear()
            self._data_clients.clear()
        for c in all_clients:
            try:
                c.close()
            except OSError:
                pass
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads.clear()

    def __enter__(self) -> "FireballTNCServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Broadcast helpers
    # ------------------------------------------------------------------

    def _broadcast_cmd(self, line: str) -> None:
        raw = (line.rstrip("\r\n") + "\r\n").encode("ascii", errors="replace")
        dead: list[socket.socket] = []
        with self._clients_lock:
            targets = list(self._cmd_clients)
        for sock in targets:
            try:
                sock.sendall(raw)
            except OSError:
                dead.append(sock)
        if dead:
            with self._clients_lock:
                for d in dead:
                    if d in self._cmd_clients:
                        self._cmd_clients.remove(d)
                    try:
                        d.close()
                    except OSError:
                        pass

    def _broadcast_data(self, payload: bytes) -> None:
        if not payload:
            return
        dead: list[socket.socket] = []
        with self._clients_lock:
            targets = list(self._data_clients)
        for sock in targets:
            try:
                sock.sendall(payload)
            except OSError:
                dead.append(sock)
        if dead:
            with self._clients_lock:
                for d in dead:
                    if d in self._data_clients:
                        self._data_clients.remove(d)
                    try:
                        d.close()
                    except OSError:
                        pass

    def _handle_daemon_event(self, event: str, payload: dict) -> None:
        if self._prev_on_event is not None:
            try:
                self._prev_on_event(event, payload)
            except Exception:
                pass
        if event == "STATE":
            peer = payload.get("peer", "")
            self._broadcast_cmd(f"STATE {payload['state']}" + (f" {peer}" if peer else ""))
        elif event == "CONNECTED":
            self._broadcast_cmd(
                f"CONNECTED {payload['peer']} MCS {payload['mcs']} SNR {payload['snr_db']}"
            )
        elif event == "DISCONNECTED":
            self._broadcast_cmd(f"DISCONNECTED {payload.get('peer', '')}".strip())
        elif event == "PTT":
            self._broadcast_cmd(f"PTT {payload['state']}")
        elif event == "SNR":
            self._broadcast_cmd(
                f"SNR {payload['snr_db']} MCS {payload['mcs']} ACK 0x{payload['ack_bitmap']:02x}"
            )
        elif event == "PING":
            self._broadcast_cmd(f"PING {payload['src']} SNR {payload['snr_db']}")
        elif event == "PONG":
            self._broadcast_cmd(f"PONG {payload['src']} SNR {payload['snr_db']}")
        elif event == "RX":
            self._broadcast_cmd(f"RX {payload['bytes']} BYTES")
        elif event == "CWID":
            self._broadcast_cmd(f"CWID {payload['callsign']}")

    def _handle_daemon_rx(self, data: bytes) -> None:
        if self._prev_on_rx is not None:
            try:
                self._prev_on_rx(data)
            except Exception:
                pass
        self._broadcast_data(data)

    # ------------------------------------------------------------------
    # Socket accept & client loops
    # ------------------------------------------------------------------

    def _accept_loop(self, srv: socket.socket, is_cmd: bool) -> None:
        while not self._stop_ev.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.5)
            with self._clients_lock:
                if is_cmd:
                    self._cmd_clients.append(conn)
                else:
                    self._data_clients.append(conn)
            target = self._cmd_client_loop if is_cmd else self._data_client_loop
            t = threading.Thread(target=target, args=(conn,), daemon=True)
            t.start()

    def _cmd_client_loop(self, conn: socket.socket) -> None:
        buf = bytearray()
        try:
            conn.sendall(f"OK FIREBALL v0.2 {self.daemon.cfg.callsign}\r\n".encode("ascii"))
            while not self._stop_ev.is_set():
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
                    raw_line = bytes(buf[:idx]).decode("ascii", errors="replace").strip()
                    del buf[: idx + 1]
                    if not raw_line:
                        continue
                    resp, close_client = self._dispatch_command(raw_line)
                    if resp:
                        conn.sendall((resp + "\r\n").encode("ascii", errors="replace"))
                    if close_client:
                        return
        except OSError:
            pass
        finally:
            with self._clients_lock:
                if conn in self._cmd_clients:
                    self._cmd_clients.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _data_client_loop(self, conn: socket.socket) -> None:
        try:
            while not self._stop_ev.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                try:
                    self.daemon.send_data(chunk)
                    self._broadcast_cmd(f"TX {len(chunk)} BYTES")
                except Exception as exc:
                    self._broadcast_cmd(f"ERR {exc}")
        except OSError:
            pass
        finally:
            with self._clients_lock:
                if conn in self._data_clients:
                    self._data_clients.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch_command(self, line: str) -> tuple[str, bool]:
        parts = line.split()
        cmd = parts[0].upper()
        args = parts[1:]
        try:
            if cmd == "MYCALL" and len(args) == 1:
                self.daemon.set_callsign(args[0])
                return f"OK MYCALL {self.daemon.cfg.callsign}", False
            if cmd == "CONNECT" and len(args) == 1:
                self.daemon.connect(args[0], wait=False)
                return f"OK CONNECTING {args[0].upper()}", False
            if cmd == "DISCONNECT":
                self.daemon.disconnect(wait=False)
                return "OK DISCONNECTING", False
            if cmd == "ABORT":
                self.daemon.abort()
                return "OK ABORTED", False
            if cmd == "PING" and len(args) == 1:
                self.daemon.ping(args[0], wait=False)
                return f"OK PING {args[0].upper()}", False
            if cmd == "BW" and len(args) == 1:
                self.daemon.set_bandwidth(int(args[0]))
                return f"OK BW {self.daemon.cfg.max_bw_hz}", False
            if cmd == "L4" and len(args) == 1:
                on = args[0].upper() in ("ON", "1", "TRUE")
                self.daemon.set_use_l4(on)
                return f"OK L4 {'ON' if self.daemon.cfg.use_l4 else 'OFF'}", False
            if cmd == "BURST" and len(args) == 1:
                n = max(1, min(5, int(args[0])))
                self.daemon.cfg.burst_subframes = n
                return f"OK BURST {n}", False
            if cmd == "STATUS":
                return "STATUS " + json.dumps(self.daemon.status_dict(), separators=(",", ":")), False
            if cmd == "DEVICES":
                devs = [
                    {
                        "index": d.get("index"),
                        "name": d.get("name"),
                        "in": d.get("max_input_channels"),
                        "out": d.get("max_output_channels"),
                        "fs": d.get("default_samplerate"),
                    }
                    for d in list_audio_devices()
                ]
                return "DEVICES " + json.dumps(devs, separators=(",", ":")), False
            if cmd == "QUIT":
                return "OK BYE", True
            return f"ERR UNKNOWN COMMAND {line}", False
        except Exception as exc:
            return f"ERR {exc}", False
