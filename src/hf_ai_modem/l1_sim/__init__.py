"""Layer 1: Realistic HF Watterson + SSB filter + SFO/CFO + QRN/QRM simulation harness."""

from .noise_mixer import (
    add_awgn_snr2500,
    add_cw_qrm,
    add_middleton_qrn,
    load_x6100_wav_capture,
)
from .watterson import (
    WATTERSON_PROFILES,
    WattersonProfile,
    apply_cfo_sfo,
    apply_hf_channel,
    apply_ssb_filter,
    apply_watterson_channel,
)

__all__ = [
    "WATTERSON_PROFILES",
    "WattersonProfile",
    "add_awgn_snr2500",
    "add_cw_qrm",
    "add_middleton_qrn",
    "apply_cfo_sfo",
    "apply_hf_channel",
    "apply_ssb_filter",
    "apply_watterson_channel",
    "load_x6100_wav_capture",
]
