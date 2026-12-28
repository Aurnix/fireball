"""Layer 2: Dual-regime hybrid PHY (UW-SC-FDE + 100 Hz Narrowband Deep Floor)."""

from .classical_rx import cauchy_qrn_blanker
from .deep_floor import deep_fsk_demod_soft, deep_fsk_modulate
from .sc_fde_tx import (
    apsk_constellation,
    assemble_uw_scfde_blocks,
    chu_unique_word,
    measure_papr_db,
    rrc_taps,
)

__all__ = [
    "apsk_constellation",
    "assemble_uw_scfde_blocks",
    "cauchy_qrn_blanker",
    "chu_unique_word",
    "deep_fsk_demod_soft",
    "deep_fsk_modulate",
    "measure_papr_db",
    "rrc_taps",
]
