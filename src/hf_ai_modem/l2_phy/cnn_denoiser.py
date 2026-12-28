"""Stage 1 Neural RX: Lightweight INT8 depthwise-separable 1D-CNN QRN/QRM exciser (Phase 4).

X6100 compute budget: < 60k params, depthwise-separable INT8 (pure-C NEON port
reuses `siglab_cnn.c` kernel patterns, target < 8 ms per 50 ms block on Cortex-A7).
"""

from __future__ import annotations

import numpy as np


class QRNExciser1DCNN:
    """Phase 4 Stage-1 baseband I/Q impulse & adjacent-channel QRM exciser."""

    max_params: int = 60_000

    def __init__(self, weights_path: str | None = None) -> None:
        self.weights_path = weights_path

    def denoise(self, iq: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Stage 1 1D-CNN denoiser scheduled for Phase 4")
