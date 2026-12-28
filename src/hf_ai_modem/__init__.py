"""Open-source AI-powered HF digital modem (v0.2 — X6100-ready)."""

from .constants import (
    BASEBAND_FS_HZ,
    BW_PROFILES,
    CodecID,
    MCS_TABLE,
    Regime,
    SNR_REF_BW_HZ,
)

__all__ = [
    "BASEBAND_FS_HZ",
    "BW_PROFILES",
    "CodecID",
    "MCS_TABLE",
    "Regime",
    "SNR_REF_BW_HZ",
]

__version__ = "0.2.0-dev0"
