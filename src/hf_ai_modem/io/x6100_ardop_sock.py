"""OpenX6X00 radio bridge: `/run/ardop.sock` (SOCK_SEQPACKET) + `rigctld` (127.0.0.1:4532).

On OpenX6X00 Turbo, `x6100_gui` owns the radio's audio path and exposes a single
`SOCK_SEQPACKET` Unix socket at `/run/ardop.sock` for external Winlink/digital
modems (`ardopcf`, `Mercury`, `XARA`), avoiding ALSA contention and the STM32
`HW_RECORD` built-in speaker mux conflict.
"""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_ARDOP_SOCK = "/run/ardop.sock"
DEFAULT_RIGCTLD_HOST = "127.0.0.1"
DEFAULT_RIGCTLD_PORT = 4532


@dataclass(frozen=True)
class X6100RadioConfig:
    ardop_sock_path: str = DEFAULT_ARDOP_SOCK
    rigctld_host: str = DEFAULT_RIGCTLD_HOST
    rigctld_port: int = DEFAULT_RIGCTLD_PORT
    callsign: str = "N0CALL"
    enable_cwid_on_close: bool = True


class X6100ArdopSocketBridge:
    """Phase 5 live X6100 audio/PTT transport bridge."""

    def __init__(self, cfg: X6100RadioConfig) -> None:
        self.cfg = cfg

    def connect(self) -> None:
        raise NotImplementedError("Live /run/ardop.sock bridge scheduled for Phase 5")
