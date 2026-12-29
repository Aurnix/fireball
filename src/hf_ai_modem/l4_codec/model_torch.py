"""PyTorch FP32/QAT training implementation of HF-RWKV with parallel prefix scan + INT8 exporter.

Matches `HFRWKVInt8Model` layer-for-layer so weights trained on a GTX 1080 Ti (FP32)
export directly to a bit-exact `.hfrwkv` INT8 binary for x86_64 and X6100 ARMv7 NEON.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hf_ai_modem.l4_codec.rwkv_int8 import (
    HFRWKVLayerInt8,
    HFRWKVWeightsInt8,
    Q12_ONE,
    Q15_MAX,
    QuantLinear,
)


def parallel_rglru_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Blelloch associative parallel scan for `h_t = a_t * h_{t-1} + b_t`.

    Args:
        a: (B, T, D) forget gates in (0, 1)
        b: (B, T, D) gated inputs `(1 - a_t) * i_t * v_t`
    Returns:
        h: (B, T, D) recurrent states for t = 0..T-1 (with h_{-1} = 0).

    Complexity: O(log2 T) parallel steps — runs at full CUDA speed on Pascal 1080 Ti
    with zero custom CUDA extensions.
    """
    _, T, _ = a.shape
    if T == 1:
        return b

    a_cur = a.clone()
    b_cur = b.clone()
    stride = 1
    while stride < T:
        a_prev = a_cur[:, :-stride, :]
        b_prev = b_cur[:, :-stride, :]
        a_next = a_cur[:, stride:, :]
        b_next = b_cur[:, stride:, :]
        new_b = a_next * b_prev + b_next
        new_a = a_next * a_prev
        a_cur = torch.cat([a_cur[:, :stride, :], new_a], dim=1)
        b_cur = torch.cat([b_cur[:, :stride, :], new_b], dim=1)
        stride <<= 1
    return b_cur


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _ste_quant_weight(w: torch.Tensor) -> torch.Tensor:
    """Straight-through symmetric per-row INT8 fake quantization for QAT."""
    with torch.no_grad():
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1.0 / 65536.0)
        q = (w / scale).round().clamp(-127.0, 127.0) * scale
    return w + (q - w).detach()


def _qlinear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, qat: bool) -> torch.Tensor:
    w = _ste_quant_weight(weight) if qat else weight
    return F.linear(x, w, bias)


class HFRWKVBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.mu_time_logit = nn.Parameter(torch.zeros(d_model))
        self.w_a = nn.Linear(d_model, d_model, bias=True)
        self.w_i = nn.Linear(d_model, d_model, bias=True)
        self.w_g = nn.Linear(d_model, d_model, bias=True)
        self.w_v = nn.Linear(d_model, d_model, bias=True)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        # Bias forget gate slightly positive at init so recurrence remembers long context
        nn.init.constant_(self.w_a.bias, 1.5)

        self.ln2 = RMSNorm(d_model)
        self.mu_chan_logit = nn.Parameter(torch.zeros(d_model))
        self.w_rc = nn.Linear(d_model, d_model, bias=False)
        self.w_kc = nn.Linear(d_model, d_ff, bias=False)
        self.w_vc = nn.Linear(d_ff, d_model, bias=False)

    @staticmethod
    def _shift(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        return mu * x + (1.0 - mu) * prev

    def forward(self, x: torch.Tensor, *, qat: bool = False) -> torch.Tensor:
        # Time-Mix (Token-Shifted RG-LRU) with fused 4-gate GEMM
        xn = self.ln1(x)
        mu_t = torch.sigmoid(self.mu_time_logit)
        xt = self._shift(xn, mu_t)

        w_fused = torch.cat([self.w_a.weight, self.w_i.weight, self.w_g.weight, self.w_v.weight], dim=0)
        b_fused = torch.cat([self.w_a.bias, self.w_i.bias, self.w_g.bias, self.w_v.bias], dim=0)
        gates = _qlinear(xt, w_fused, b_fused, qat)
        ga, gi, gg, gv = gates.chunk(4, dim=-1)

        a = torch.sigmoid(ga)
        i = torch.sigmoid(gi)
        g = torch.sigmoid(gg)
        v = torch.tanh(gv)

        b = (1.0 - a) * (i * v)
        h = parallel_rglru_scan(a, b)
        x = x + _qlinear(g * h, self.w_o.weight, None, qat)

        # Channel-Mix (RWKV Squared-ReLU FFN)
        xn2 = self.ln2(x)
        mu_c = torch.sigmoid(self.mu_chan_logit)
        xc = self._shift(xn2, mu_c)
        r = torch.sigmoid(_qlinear(xc, self.w_rc.weight, None, qat))
        k = torch.clamp(F.relu(_qlinear(xc, self.w_kc.weight, None, qat)), max=4.0).pow(2)
        x = x + r * _qlinear(k, self.w_vc.weight, None, qat)
        return x


class HFRWKVTorch(nn.Module):
    """FP32/QAT training counterpart of `HFRWKVInt8Model`."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 192,
        d_ff: int = 384,
        n_layers: int = 6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_layers = n_layers

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.04)
        self.head_bias = nn.Parameter(torch.zeros(vocab_size))
        self.layers = nn.ModuleList([HFRWKVBlock(d_model, d_ff) for _ in range(n_layers)])
        self.ln_out = RMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor, *, qat: bool = False) -> torch.Tensor:
        w_emb = _ste_quant_weight(self.embed.weight) if qat else self.embed.weight
        x = F.embedding(input_ids, w_emb)
        for ly in self.layers:
            x = ly(x, qat=qat)
        x = self.ln_out(x)
        return F.linear(x, w_emb, self.head_bias)


def _quantize_matrix_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization with Q16 integer scales."""
    max_abs = np.max(np.abs(w), axis=1)
    real_scale = np.maximum(max_abs / 127.0, 1.0 / 65536.0)
    scale_q16 = np.maximum(1, np.rint(real_scale * 65536.0).astype(np.int32))
    eff_scale = scale_q16.astype(np.float64) / 65536.0
    w_i8 = np.clip(np.rint(w / eff_scale[:, None]), -127, 127).astype(np.int8)
    return w_i8, scale_q16


def _quantize_linear(mod: nn.Linear) -> QuantLinear:
    w_np = mod.weight.detach().cpu().float().numpy()
    w_i8, s_q16 = _quantize_matrix_per_row(w_np)
    if mod.bias is not None:
        b_np = mod.bias.detach().cpu().float().numpy()
        b_q12 = np.rint(b_np * Q12_ONE).astype(np.int32)
    else:
        b_q12 = None
    return QuantLinear(weight_i8=w_i8, scale_q16=s_q16, bias_q12=b_q12)


def export_torch_to_int8(model: HFRWKVTorch) -> HFRWKVWeightsInt8:
    """Export trained FP32 `HFRWKVTorch` directly to pure-integer `HFRWKVWeightsInt8`."""
    emb_np = model.embed.weight.detach().cpu().float().numpy()
    emb_i8, emb_s = _quantize_matrix_per_row(emb_np)
    head_b = np.rint(model.head_bias.detach().cpu().float().numpy() * Q12_ONE).astype(np.int32)
    ln_out_g = np.clip(
        np.rint(model.ln_out.weight.detach().cpu().float().numpy() * Q12_ONE), -32768, 32767
    ).astype(np.int16)

    q_layers: list[HFRWKVLayerInt8] = []
    for blk in model.layers:
        assert isinstance(blk, HFRWKVBlock)
        ln1_g = np.clip(
            np.rint(blk.ln1.weight.detach().cpu().float().numpy() * Q12_ONE), -32768, 32767
        ).astype(np.int16)
        mu_t = np.clip(
            np.rint(torch.sigmoid(blk.mu_time_logit).detach().cpu().float().numpy() * Q15_MAX),
            0,
            Q15_MAX,
        ).astype(np.int16)
        ln2_g = np.clip(
            np.rint(blk.ln2.weight.detach().cpu().float().numpy() * Q12_ONE), -32768, 32767
        ).astype(np.int16)
        mu_c = np.clip(
            np.rint(torch.sigmoid(blk.mu_chan_logit).detach().cpu().float().numpy() * Q15_MAX),
            0,
            Q15_MAX,
        ).astype(np.int16)
        q_layers.append(
            HFRWKVLayerInt8(
                ln1_gamma_q12=ln1_g,
                mu_time_q15=mu_t,
                w_a=_quantize_linear(blk.w_a),
                w_i=_quantize_linear(blk.w_i),
                w_g=_quantize_linear(blk.w_g),
                w_v=_quantize_linear(blk.w_v),
                w_o=_quantize_linear(blk.w_o),
                ln2_gamma_q12=ln2_g,
                mu_chan_q15=mu_c,
                w_rc=_quantize_linear(blk.w_rc),
                w_kc=_quantize_linear(blk.w_kc),
                w_vc=_quantize_linear(blk.w_vc),
            )
        )

    return HFRWKVWeightsInt8(
        vocab_size=model.vocab_size,
        d_model=model.d_model,
        d_ff=model.d_ff,
        n_layers=model.n_layers,
        embed_i8=emb_i8,
        embed_scale_q16=emb_s,
        head_bias_q12=head_b,
        ln_out_gamma_q12=ln_out_g,
        layers=q_layers,
    )
