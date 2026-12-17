"""SunyaWM jointly predicts states and actions with masked rectified flow.

A shared vision encoder maps each frame to a state token. The transformer
processes T states followed by T standardized action blocks. Visible tokens
stay clean while masked tokens move from noise to data. Rotary phases combine
time, cumulative action increments, and a learned per-layer adjustment.

Einops axis names: b = batch, t = time slot (T), d = feature, h = attention head,
r = rotary frequency pair (head_dim / 2), l = sequence position (2T), p = SIGReg direction, n = CF knot.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import stable_pretraining as spt
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, pack, rearrange, repeat, unpack

from config import MODEL_NAME, ModelConfig


# SIGReg

def _trapezoid_weights(knots: int, step: float) -> torch.Tensor:
    """Trapezoid quadrature weights on a uniform grid: [step/2, step, ..., step, step/2]."""
    w = torch.full((knots,), step, dtype=torch.float32)
    w[[0, -1]] = 0.5 * step
    return w


def _random_unit_directions(dim: int, num: int, device) -> torch.Tensor:
    """P random directions on the unit sphere S^{dim-1}, as columns: (dim, P)."""
    a = torch.randn(dim, num, device=device, dtype=torch.float32)
    return a.div_(a.norm(p=2, dim=0).clamp_min(1e-8))


def _epps_pulley(y: torch.Tensor, freqs: torch.Tensor, target_cf: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Epps-Pulley statistic of 1D projections y against a Gaussian characteristic function.

        ECF(w) = E_b[exp(i w y)],  stat = N_b * sum_n weights_n * |ECF(w_n) - exp(-w_n^2 / 2)|^2

    y: (t, b, p) projections (batch axis b is the empirical expectation), freqs/target_cf/weights: (n,).
    Returns the statistic per (t, p) averaged to a scalar.
    """
    with torch.amp.autocast(device_type=y.device.type, enabled=False):
        y = y.float()
        wy = y.unsqueeze(-1) * freqs
        ecf_re = wy.cos().mean(dim=1)  # (t, p, n)
        ecf_im = wy.sin().mean(dim=1)
        err = (ecf_re - target_cf).square() + ecf_im.square()
        stat = (err @ weights) * y.size(1)
        return stat.mean()


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regularization.

    For random unit directions a_p, tests y_p = <a_p, z> ~ N(0, 1) with the Epps-Pulley CF distance
    integrated over w in [0, 3] with weight exp(-w^2/2) (doubled to cover w in [-3, 3]).
    """

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        window = torch.exp(-t.square() / 2.0)  # Gaussian CF exp(-w^2/2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", 2.0 * _trapezoid_weights(knots, 3.0 / (knots - 1)) * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """proj: (T, B, D) float32"""
        z = proj.float()
        a = _random_unit_directions(z.size(-1), self.num_proj, z.device)  # (d, p)
        y = einsum(z, a, "t b d, d p -> t b p")
        return _epps_pulley(y, self.t, self.phi, self.weights)



# DiT components


class SinusoidalTimestepEmbedder(nn.Module):
    """Embeds scalar flow timesteps t in [0, 1] -> vector in R^{d_model}.

        emb(t) = MLP([cos(1000 t w_j), sin(1000 t w_j)]_j),  w_j = 10000^{-j / half}
    """

    def __init__(self, d_model: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (*) in [0, 1] -> (*, d_model)"""
        t_flat, ps = pack([t.float() * 1000.0], "*")
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        # Compute phases in float32 to preserve precision under autocast.
        args = t_flat.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        (out,) = unpack(self.mlp(emb), ps, "* d")
        return out


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN: x * (1 + scale) + shift."""
    return x * (1.0 + scale) + shift


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each real pair z_r = x_{2r} + i x_{2r+1} by e^{i theta_r}:  z_r <- z_r * (cos + i sin).

    x: (B, H, L, D_h)
    cos, sin: broadcastable to (B, H, L, D_h // 2) in float32
    """
    re, im = rearrange(x.float(), "... (r c) -> c ... r", c=2)
    out_re = re * cos - im * sin
    out_im = re * sin + im * cos
    return rearrange([out_re, out_im], "c ... r -> ... (r c)").to(x.dtype)


def _rope_freqs(dim: int, base: float) -> torch.Tensor:
    """RoPE frequencies base^{-j / dim}, j = 0..dim-1."""
    return base ** (-torch.arange(dim, dtype=torch.float32) / float(max(1, dim)))


def build_temporal_rope_phase(T: int, rot_dim: int, base: float = 100.0) -> torch.Tensor:
    """Static temporal RoPE base phase (1, 1, 2T, rot_dim) for the sequence [W_t | A_t].

    World token W_t sits at time t; action block A_t (bridging W_t -> W_{t+1}) at midpoint t + 0.5.
    """
    steps = torch.arange(T, dtype=torch.float32)
    pos = torch.cat([steps, steps + 0.5])  # (L,)
    phase = einsum(pos, _rope_freqs(rot_dim, base), "l, r -> l r")
    return rearrange(phase, "l r -> 1 1 l r")


class DiTBlock(nn.Module):
    """Bidirectional Transformer block with per-token AdaLN-Zero and Mamba-3 complex RoPE.

        x <- x + g_msa * Attn_RoPE(modulate(LN(x), shift_msa, scale_msa); theta + dd_phase(h))
        x <- x + g_mlp * MLP     (modulate(LN(x), shift_mlp, scale_mlp))
    """

    def __init__(self, d_model: int, heads: int, mlp_dim: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % heads == 0
        self.heads = heads
        self.head_dim = d_model // heads
        assert self.head_dim % 2 == 0
        self.rot_dim = self.head_dim // 2
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)

        # Mamba-3-style data-dependent complex phase shift per token & head (zero-init around static RoPE)
        self.dd_phase = nn.Linear(d_model, heads * self.rot_dim, bias=True)
        nn.init.zeros_(self.dd_phase.weight)
        nn.init.zeros_(self.dd_phase.bias)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(dropout),
        )

        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, base_phase: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D), c: (B, L, D) per-token AdaLN condition, base_phase: (B|1, H|1, L, D_h/2)."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = rearrange(self.qkv(h), "b l (qkv h e) -> qkv b h l e", qkv=3, h=self.heads)

        theta = base_phase + rearrange(self.dd_phase(h).float(), "b l (h r) -> b h l r", h=self.heads)
        cos, sin = torch.cos(theta), torch.sin(theta)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=drop_p)
        attn = rearrange(attn, "b h l e -> b l (h e)")
        x = x + gate_msa * self.proj_drop(self.proj(attn))

        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


# SunyaWM


class SunyaWM(nn.Module):
    """Encode frames and predict state and action velocities on a shared temporal grid."""

    model_name = MODEL_NAME

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        T = cfg.num_steps

        # 1. Shared vision encoder and projector
        self.encoder = spt.backbone.utils.vit_hf(
            cfg.vit_size,
            patch_size=cfg.patch_size,
            image_size=cfg.img_size,
            pretrained=False,
            use_mask_token=False,
        )
        self.projector = nn.Sequential(
            nn.Linear(cfg.vit_embed_dim, cfg.proj_hidden_dim),
            nn.BatchNorm1d(cfg.proj_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.proj_hidden_dim, cfg.world_dim),
        )

        # 2. Modality input / output projections
        self.w_in = nn.Linear(cfg.world_dim, d)
        self.a_in = nn.Sequential(
            nn.Linear(cfg.action_block_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Modality and visibility embeddings (positions come from RoPE, not additive embeddings)
        self.mod_w_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mod_a_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.vis_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mask_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Flow timestep embedder (per-token AdaLN-Zero)
        self.t_embedder = SinusoidalTimestepEmbedder(d)

        # Mamba-3-style Temporal + Action-Driven Cumulative RoPE
        self.rot_dim = (d // cfg.heads) // 2
        self.register_buffer("rope_pos_phase", build_temporal_rope_phase(T, self.rot_dim, base=cfg.rope_base), persistent=False)
        # Incremental complex rotation per action block (zero-init around static RoPE)
        self.action_phase_norm = nn.LayerNorm(d, eps=1e-6)
        self.action_phase_proj = nn.Linear(d, cfg.heads * self.rot_dim, bias=True)
        nn.init.zeros_(self.action_phase_proj.weight)
        nn.init.zeros_(self.action_phase_proj.bias)

        # 3. Bidirectional Joint World-Action DiT
        self.blocks = nn.ModuleList([DiTBlock(d, cfg.heads, cfg.mlp_dim, dropout=cfg.dropout) for _ in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

        self.w_out = nn.Linear(d, cfg.world_dim)
        self.a_out = nn.Linear(d, cfg.action_block_dim)

        # ImageNet normalization buffers for uint8 GPU normalization
        self.register_buffer(
            "img_mean", rearrange(torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32), "c -> 1 c 1 1"), persistent=False
        )
        self.register_buffer(
            "img_std", rearrange(torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32), "c -> 1 c 1 1"), persistent=False
        )

    # encoder

    def normalize_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """(..., 3, H, W) uint8 or float -> ImageNet-standardized float."""
        x = pixels.float().div_(255.0) if pixels.dtype == torch.uint8 else pixels.float()
        x, ps = pack([x], "* c h w")
        x = (x - self.img_mean) / self.img_std
        (x,) = unpack(x, ps, "* c h w")
        return x

    def encode_frames(self, pixels: torch.Tensor, already_normalized: bool = False) -> torch.Tensor:
        """Encode images (..., 3, 224, 224) -> World latents (..., world_dim) from the ViT CLS token."""
        if not already_normalized:
            pixels = self.normalize_pixels(pixels)
        frames, ps = pack([pixels], "* c h w")
        S = self.cfg.img_size
        if frames.shape[-2:] != (S, S):
            # Match evaluation preprocessing by resizing after normalization.
            frames = F.interpolate(frames, size=(S, S), mode="bilinear", align_corners=False, antialias=True)
        cls_tok = self.encoder(frames, interpolate_pos_encoding=True).last_hidden_state[:, 0]  # (n, c)
        (emb,) = unpack(self.projector(cls_tok), ps, "* d")
        return emb

    # denoiser

    def _rope_phase(self, a_feat: torch.Tensor, t_a: torch.Tensor, T: int) -> torch.Tensor:
        """Static temporal RoPE + Mamba-3 cumulative action-driven phase, shape (B, H, 2T, r).

        Each action block contributes an increment  dtheta_t = t_a,t * Proj(LN(a_t)),  gated by its
        cleanliness t_a in [0, 1] (pure noise at t=0 -> zero leakage into visible anchors). Then
            Phi^W_t = sum_{s<t} dtheta_s            (world tokens: exclusive prefix sum)
            Phi^A_t = Phi^W_t + dtheta_t / 2        (action A_t sits at midpoint of W_t -> W_{t+1})
        """
        dtheta = self.action_phase_proj(self.action_phase_norm(a_feat)).float()
        dtheta = dtheta * rearrange(t_a.float(), "b t -> b t 1")
        dtheta = rearrange(dtheta, "b t (h r) -> b h t r", h=self.cfg.heads)

        phi_w = F.pad(torch.cumsum(dtheta, dim=2)[:, :, :-1], (0, 0, 1, 0))  # exclusive cumsum over t
        phi_a = phi_w + 0.5 * dtheta
        phi_cum = torch.cat([phi_w, phi_a], dim=2)

        if T == self.cfg.num_steps:
            pos_phase = self.rope_pos_phase
        else:
            pos_phase = build_temporal_rope_phase(T, self.rot_dim, base=self.cfg.rope_base).to(a_feat.device)
        return pos_phase + phi_cum

    def predict_velocity(
        self,
        w_in_val: torch.Tensor,    # (B, T, D_w) clean for visible, noisy x_t for masked
        a_in_val: torch.Tensor,    # (B, T, D_a) clean for visible, noisy x_t for masked
        w_mask: torch.Tensor,      # (B, T) bool: True = masked
        a_mask: torch.Tensor,      # (B, T) bool: True = masked
        t_flow: torch.Tensor,      # (B,), (B, 1), or (B, 2, T) per-token flow times in [0, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single parallel pass of the Joint Bidirectional DiT predicting (v_W, v_A).

        Accepts a shared scalar `t_flow` (B,) or per-token `t_flow` (B, 2, T) (used by `sample_ar_pyramid`).
        """
        B, T, _ = w_in_val.shape

        if t_flow.shape == (B, 2, T):
            t_w_raw, t_a_raw = t_flow.unbind(dim=1)
        else:
            t_w_raw = t_a_raw = repeat(t_flow.reshape(B), "b -> b t", t=T)

        # Per-token flow time: visible tokens always sit at t = 1.0 (clean), masked at their noise level
        t_w = torch.where(w_mask, t_w_raw, 1.0).to(t_flow.dtype)  # (B, T)
        t_a = torch.where(a_mask, t_a_raw, 1.0).to(t_flow.dtype)  # (B, T)

        # Per-token AdaLN condition c_l = emb(t_l) over the sequence [W_t | A_t]
        c = self.t_embedder(torch.cat([t_w, t_a], dim=1)).to(w_in_val.dtype)  # (B, L, D)

        # Tokens: e = In(x) + mod_emb + (mask ? mask_emb : vis_emb)
        w_tok = self.w_in(w_in_val) + self.mod_w_emb
        w_tok = w_tok + torch.where(rearrange(w_mask, "b t -> b t 1"), self.mask_emb, self.vis_emb)
        a_feat = self.a_in(a_in_val)
        a_tok = a_feat + self.mod_a_emb
        a_tok = a_tok + torch.where(rearrange(a_mask, "b t -> b t 1"), self.mask_emb, self.vis_emb)

        x = torch.cat([w_tok, a_tok], dim=1)  # (B, L, D)
        phase = self._rope_phase(a_feat, t_a, T)
        for blk in self.blocks:
            x = blk(x, c, base_phase=phase)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)

        x_w, x_a = x.split([T, T], dim=1)
        return self.w_out(x_w), self.a_out(x_a)

    # training

    def forward(
        self,
        pixels: torch.Tensor,         # (B, T, 3, 224, 224) uint8 or normalized float
        actions: torch.Tensor,        # (B, T, D_a) standardized action blocks
        w_mask: torch.Tensor,         # (B, T) bool
        a_mask: torch.Tensor,         # (B, T) bool
        prob_t_zero: float = 0.15,
        already_normalized: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Training forward pass: Siamese JEPA encoding + Joint Masked Rectified Flow."""
        B = actions.shape[0]
        device = actions.device

        # 1. Siamese Vision Encoding for all T frames
        w_clean = self.encode_frames(pixels, already_normalized=already_normalized)  # (B, T, D_w)
        a_clean = actions.to(w_clean.dtype)                                          # (B, T, D_a)

        # 2. Shared Rectified Flow timestep in [0, 1] (0=noise, 1=clean), extra mass at t=0
        t_flow = torch.rand((B,), device=device, dtype=torch.float32)
        if prob_t_zero > 0.0 and self.training:
            zero_mask = torch.rand((B,), device=device) < prob_t_zero
            t_flow = torch.where(zero_mask, torch.zeros_like(t_flow), t_flow)
        t_b = rearrange(t_flow.to(w_clean.dtype), "b -> b 1 1")

        # 3. Noisy interpolant x_t = t * x_1 + (1 - t) * eps on masked slots
        eps_w = torch.randn_like(w_clean)
        eps_a = torch.randn_like(a_clean)
        w_in = torch.where(rearrange(w_mask, "b t -> b t 1"), t_b * w_clean + (1.0 - t_b) * eps_w, w_clean)
        a_in = torch.where(rearrange(a_mask, "b t -> b t 1"), t_b * a_clean + (1.0 - t_b) * eps_a, a_clean)

        # 4. Joint parallel velocity prediction
        v_w_pred, v_a_pred = self.predict_velocity(w_in, a_in, w_mask, a_mask, t_flow)

        # Target velocities: v* = x_1 - eps;  one-step clean estimate x_1 ~ x_t + (1 - t) v
        return {
            "w_clean": w_clean,
            "a_clean": a_clean,
            "v_w_pred": v_w_pred,
            "v_a_pred": v_a_pred,
            "v_w_tgt": w_clean - eps_w,
            "v_a_tgt": a_clean - eps_a,
            "w_x1_est": w_in + (1.0 - t_b) * v_w_pred,
            "a_x1_est": a_in + (1.0 - t_b) * v_a_pred,
            "t_flow": t_flow,
        }

    # sampling

    def sample_inpaint(
        self,
        w_cond: torch.Tensor,          # (B, T, D_w) visible values (masked positions ignored)
        a_cond: torch.Tensor,          # (B, T, D_a) visible values (masked positions ignored)
        w_mask: torch.Tensor,          # (B, T) bool: True = generate via flow
        a_mask: torch.Tensor,          # (B, T) bool: True = generate via flow
        num_steps: int = 10,
        eps_w: Optional[torch.Tensor] = None,
        eps_a: Optional[torch.Tensor] = None,
        t_start: float = 0.0,          # Start above zero to refine an initial guess.
        w_init_guess: Optional[torch.Tensor] = None,
        a_init_guess: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parallel Rectified Flow ODE sampling (Euler) for arbitrary masked W & A holes.

        Supports both full generation (`t_start=0.0`) and warm-start / iterative correction
        (`t_start in (0, 1)`): initializes masked tokens at
            x(t_start) = t_start * x_guess + (1 - t_start) * eps
        and integrates dx/dt = v(x, t) from t_start -> 1.0 in `num_steps` Euler steps,
        clamping visible tokens to their conditioning values after every step.
        """
        B = w_cond.shape[0]
        device = w_cond.device
        dtype = w_cond.dtype
        m_w = rearrange(w_mask, "b t -> b t 1")
        m_a = rearrange(a_mask, "b t -> b t 1")

        ew = torch.randn_like(w_cond) if eps_w is None else eps_w.to(device=device, dtype=dtype)
        ea = torch.randn_like(a_cond) if eps_a is None else eps_a.to(device=device, dtype=dtype)

        if t_start > 0.0 and w_init_guess is not None and a_init_guess is not None:
            w_cur = t_start * w_init_guess.to(device=device, dtype=dtype) + (1.0 - t_start) * ew
            a_cur = t_start * a_init_guess.to(device=device, dtype=dtype) + (1.0 - t_start) * ea
        else:
            t_start = 0.0
            w_cur, a_cur = ew, ea

        w_cur = torch.where(m_w, w_cur, w_cond)
        a_cur = torch.where(m_a, a_cur, a_cond)

        dt = (1.0 - float(t_start)) / float(max(1, num_steps))
        for s in range(num_steps):
            t_val = torch.full((B,), float(t_start) + s * dt, device=device, dtype=torch.float32)
            v_w, v_a = self.predict_velocity(w_cur, a_cur, w_mask, a_mask, t_val)
            w_cur = torch.where(m_w, w_cur + dt * v_w, w_cond)
            a_cur = torch.where(m_a, a_cur + dt * v_a, a_cond)

        return w_cur, a_cur

    def sample_ar_pyramid(
        self,
        w_cond: torch.Tensor,          # (B, T, D_w)
        a_cond: torch.Tensor,          # (B, T, D_a)
        w_mask: torch.Tensor,          # (B, T) bool
        a_mask: torch.Tensor,          # (B, T) bool
        num_steps: int = 12,
        lag: float = 0.15,             # Delay between consecutive blocks
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Denoise earlier blocks first with a staggered flow schedule.
        At global progress u in [0, 1 + (T-1)*lag], block k has local time t_k = clip(u - k*lag, 0, 1).
        """
        B, T, _ = w_cond.shape
        device = w_cond.device
        dtype = w_cond.dtype
        m_w = rearrange(w_mask, "b t -> b t 1")
        m_a = rearrange(a_mask, "b t -> b t 1")

        w_cur = torch.where(m_w, torch.randn_like(w_cond), w_cond)
        a_cur = torch.where(m_a, torch.randn_like(a_cond), a_cond)

        k_idx = torch.arange(T, device=device, dtype=torch.float32)  # (T,)
        u_max = 1.0 + (T - 1) * lag
        du = u_max / float(max(1, num_steps))

        for s in range(num_steps):
            t0 = (s * du - k_idx * lag).clamp(0.0, 1.0)        # (T,)
            t1 = ((s + 1) * du - k_idx * lag).clamp(0.0, 1.0)  # (T,)
            dt_k = rearrange((t1 - t0).to(dtype), "t -> 1 t 1")

            t_flow = repeat(t0, "t -> b two t", b=B, two=2)
            v_w, v_a = self.predict_velocity(w_cur, a_cur, w_mask, a_mask, t_flow)
            w_cur = torch.where(m_w, w_cur + dt_k * v_w, w_cond)
            a_cur = torch.where(m_a, a_cur + dt_k * v_a, a_cond)

        return w_cur, a_cur

    def predict_forward_states(
        self,
        w_init: torch.Tensor,   # (B, C, D_w) C visible history frames (e.g. C=1)
        actions: torch.Tensor,  # (B, T, D_a) candidate action blocks
        num_steps: int = 4,
        eps_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Given initial visible latent(s) W_0..W_{C-1} and candidate actions A_0..A_{T-1},
        predict future states W_C..W_{T-1} in parallel.
        """
        B, C, D_w = w_init.shape
        T = self.cfg.num_steps
        device = w_init.device
        dtype = w_init.dtype

        w_cond = torch.zeros((B, T, D_w), device=device, dtype=dtype)
        w_cond[:, :C] = w_init
        w_mask = torch.ones((B, T), dtype=torch.bool, device=device)
        w_mask[:, :C] = False
        a_mask = torch.zeros((B, T), dtype=torch.bool, device=device)

        if eps_w is None:
            # Use the same initial noise for each candidate to make costs comparable.
            g = torch.Generator(device=device).manual_seed(0)
            eps_w = repeat(
                torch.randn((T, D_w), generator=g, device=device, dtype=dtype), "t d -> b t d", b=B
            )

        w_pred, _ = self.sample_inpaint(
            w_cond, actions.to(dtype), w_mask, a_mask, num_steps=num_steps, eps_w=eps_w
        )
        return w_pred


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters()) + sum(p.numel() for p in model.projector.parameters())
    return {"total": total, "encoder_and_proj": enc, "joint_dit": total - enc}


# checkpoint I/O

def is_sunyawm_config(model_cfg: dict, *, has_action_phase: bool = False) -> bool:
    """Infer missing RoPE metadata from weights while respecting explicit ablation flags."""
    default_mode = "mamba3_rope" if has_action_phase else "none"
    return (
        model_cfg.get("dit_rope_mode", default_mode) == "mamba3_rope"
        and model_cfg.get("action_phase_gate", True)
        and model_cfg.get("num_spatial_tokens", 1) == 1
        and not model_cfg.get("use_ema_teacher", False)
    )


def model_config_from_dict(model_cfg: dict) -> ModelConfig:
    known = set(ModelConfig.__dataclass_fields__)
    return ModelConfig(**{k: v for k, v in model_cfg.items() if k in known})


def load_sunyawm_checkpoint(ckpt_path: str, use_ema: bool = True, device: str = "cuda"):
    """Load a SunyaWM checkpoint -> (model, action_mean, action_std, raw_ckpt)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = ck["config"]["model"]
    sd = ck["ema_state_dict"] if (use_ema and "ema_state_dict" in ck) else ck["model_state_dict"]
    # Earlier releases saved the action phase weights without a RoPE mode flag.
    if ck.get("model_name") != MODEL_NAME and not is_sunyawm_config(
        saved, has_action_phase="action_phase_proj.weight" in sd
    ):
        raise ValueError(f"Unsupported checkpoint config for SunyaWM: {ckpt_path}")
    model = SunyaWM(model_config_from_dict(saved))
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    action_mean = np.asarray(ck["action_mean"], dtype=np.float32)
    action_std = np.asarray(ck["action_std"], dtype=np.float32)
    return model, action_mean, action_std, ck
