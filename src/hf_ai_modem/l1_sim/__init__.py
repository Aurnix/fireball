"""Layer 1: Realistic HF Watterson + SSB filter + SFO/CFO + QRN/QRM simulation harness."""

from .noise_mixer import add_awgn_snr2500, add_middleton_qrn
from .watterson import WATTERSON_PROFILES, WattersonProfile, apply_cfo_sfo

__all__ = [
    "WATTERSON_PROFILES",
    "WattersonProfile",
    "add_awgn_snr2500",
    "add_middleton_qrn",
    "apply_cfo_sfo",
]
