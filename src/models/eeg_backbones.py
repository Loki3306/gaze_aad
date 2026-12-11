"""Next-generation boundary-independent EEG backbones for MAESTRO Ref-C AAD.

Implements three distinct, strictly boundary-independent EEG encoders mapping
`(B, 640, C)` -> `(B, 578, D_eeg)` (after centre-cropping at `RF=63`):

1. `EEGNetTCNEncoder` (`--eeg-backbone eegnet_tcn`):
   Factorized per-electrode FIR temporal filtering + depthwise spatial projection
   (Lawhern et al., 2018) coupled with compact residual dilated TCN blocks
   (Ingolfsson et al., 2020) at full 64 Hz temporal resolution using per-time-step
   LayerNorm (`RF = 57 <= 63`).

2. `EEGConformerEncoder` (`--eeg-backbone eeg_conformer`):
   Local spatio-temporal conv stem (`RF_stem = 19 <= 63`), **pre-attention symmetric
   boundary crop** (`640 -> 578` before any self-attention mixing), and 2 compact
   Macaron Conformer blocks (Gulati et al., 2020; Song et al., 2022) with local
   relative-positional multi-head self-attention and replicate-padded depthwise
   convolutions (`outputs_cropped = True`).

3. `GraphTCNEncoder` (`--eeg-backbone graph_tcn`):
   Anatomical 6-electrode (`FC5, T7, CP5, FC6, T8, CP6`) spatial-temporal graph
   network combining per-electrode dilated temporal convolutions (`RF = 47 <= 63`)
   with topology-masked signed GCN + 2-head masked GAT at each time step.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.bilateral_graph_residual import EXPECTED_6CH_CHANNELS, build_6ch_ear_adjacency


def _compute_crop_width_local(n_t: int, receptive_field: int) -> int:
    if n_t <= 0 or int(receptive_field) <= 1:
        return 0
    bw = (int(receptive_field) - 1) // 2
    if 2 * bw >= n_t:
        bw = max(1, n_t // 4)
    if 2 * bw >= n_t:
        bw = 0
    return int(bw)


class StepLayerNorm1d(nn.Module):
    """Per-time-step LayerNorm over channels on `(B, C, T)` tensors (zero temporal mixing)."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(num_channels))

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        return self.norm(x_bct.transpose(1, 2)).transpose(1, 2)


# ---------------------------------------------------------------------------
# 1. EEGNet-TCNet Hybrid (`--eeg-backbone eegnet_tcn`)
# ---------------------------------------------------------------------------


class _FactorizedTCNResidualBlock(nn.Module):
    """Symmetric dilated residual TCN block with per-time-step LayerNorm."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"Expected odd kernel_size for centred alignment, got {kernel_size}")
        pad = (int(dilation) * (int(kernel_size) - 1)) // 2
        self.conv_temporal = nn.Conv1d(
            channels,
            channels,
            kernel_size=int(kernel_size),
            dilation=int(dilation),
            padding=pad,
        )
        self.norm1 = StepLayerNorm1d(channels)
        self.conv_pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm2 = StepLayerNorm1d(channels)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.receptive_field_delta = int(dilation) * (int(kernel_size) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.norm1(self.conv_temporal(x))))
        h = self.drop(self.norm2(self.conv_pointwise(h)))
        return x + h


class EEGNetTCNEncoder(nn.Module):
    """Full-resolution EEGNet spatial-temporal stem + residual TCN (`RF = 57 <= 63`)."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 16,
        f1_temporal: int = 8,
        depth_multiplier: int = 2,
        stem_kernel: int = 9,
        sep_kernel: int = 7,
        tcn_channels: int = 20,
        tcn_kernel: int = 7,
        tcn_dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if stem_kernel % 2 == 0 or sep_kernel % 2 == 0 or tcn_kernel % 2 == 0:
            raise ValueError("EEGNetTCNEncoder requires odd kernel sizes for zero-lag symmetric alignment.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.f1_temporal = int(f1_temporal)
        self.depth_multiplier = int(depth_multiplier)
        self.f2_spatial = self.f1_temporal * self.depth_multiplier
        self.stem_kernel = int(stem_kernel)
        self.sep_kernel = int(sep_kernel)
        self.tcn_channels = int(tcn_channels)
        self.tcn_kernel = int(tcn_kernel)
        self.tcn_dilations = tuple(int(d) for d in tcn_dilations)
        self.outputs_cropped = False

        # 1. Shared per-electrode temporal filter bank: (B, 1, C, T) -> (B, F1, C, T)
        self.temporal_conv = nn.Conv2d(
            1,
            self.f1_temporal,
            kernel_size=(1, self.stem_kernel),
            padding=(0, (self.stem_kernel - 1) // 2),
            bias=False,
        )
        # 2. Depthwise spatial filtering across all C electrodes per temporal band: -> (B, F2, 1, T)
        self.spatial_dw_conv = nn.Conv2d(
            self.f1_temporal,
            self.f2_spatial,
            kernel_size=(self.in_channels, 1),
            groups=self.f1_temporal,
            bias=False,
        )
        self.stem_norm = StepLayerNorm1d(self.f2_spatial)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)

        # 3. Separable temporal conv + pointwise projection to TCN width
        self.sep_dw_conv = nn.Conv1d(
            self.f2_spatial,
            self.f2_spatial,
            kernel_size=self.sep_kernel,
            padding=(self.sep_kernel - 1) // 2,
            groups=self.f2_spatial,
            bias=False,
        )
        self.sep_pw_conv = nn.Conv1d(self.f2_spatial, self.tcn_channels, kernel_size=1)
        self.sep_norm = StepLayerNorm1d(self.tcn_channels)

        # 4. Compact residual dilated TCN blocks
        self.tcn_blocks = nn.ModuleList(
            [
                _FactorizedTCNResidualBlock(
                    channels=self.tcn_channels,
                    kernel_size=self.tcn_kernel,
                    dilation=d,
                    dropout=dropout,
                )
                for d in self.tcn_dilations
            ]
        )

        # 5. Signed projection to 16-D (no final activation so positive/negative phase is preserved)
        self.out_proj = nn.Conv1d(self.tcn_channels, self.out_channels, kernel_size=1)
        self.out_norm = StepLayerNorm1d(self.out_channels)

        self.receptive_field = (
            1
            + (self.stem_kernel - 1)
            + (self.sep_kernel - 1)
            + sum(b.receptive_field_delta for b in self.tcn_blocks)
        )

    def architecture_metadata(self) -> dict[str, Any]:
        return {
            "eeg_norm_type": "step_layer",
            "eeg_norm_groups": None,
            "temporal_mixing_type": "depthwise_separable_eegnet_residual_tcn",
            "attention_config": None,
            "graph_adjacency": None,
            "kernel_sizes": [self.stem_kernel, self.sep_kernel, self.tcn_kernel],
            "dilations": list(self.tcn_dilations),
            "f1_temporal": self.f1_temporal,
            "depth_multiplier": self.depth_multiplier,
            "tcn_channels": self.tcn_channels,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `(B, T, C)` -> `(B, T, out_channels)`."""
        # (B, T, C) -> (B, 1, C, T)
        h2d = x.transpose(1, 2).unsqueeze(1)
        h2d = self.temporal_conv(h2d)
        h = self.spatial_dw_conv(h2d).squeeze(2)  # (B, F2, T)
        h = self.drop(self.act(self.stem_norm(h)))

        h = self.sep_pw_conv(self.sep_dw_conv(h))
        h = self.drop(self.act(self.sep_norm(h)))

        for blk in self.tcn_blocks:
            h = blk(h)

        out = self.out_norm(self.out_proj(h))
        return out.transpose(1, 2).contiguous()


# ---------------------------------------------------------------------------
# 2. Compact Boundary-Safe EEG Conformer (`--eeg-backbone eeg_conformer`)
# ---------------------------------------------------------------------------


class _LocalRelPosSelfAttention(nn.Module):
    """Windowed multi-head self-attention with learnable relative positional bias."""

    def __init__(
        self,
        d_model: int = 24,
        n_heads: int = 4,
        window_radius: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.window_radius = int(window_radius)

        self.norm = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # Learnable relative bias for offsets [-R, ..., +R]
        self.rel_bias = nn.Parameter(torch.zeros(self.n_heads, 2 * self.window_radius + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `(B, T_crop, D)` -> `(B, T_crop, D)`."""
        bsz, n_t, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(bsz, n_t, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)  # (B, H, T, T)

        pos = torch.arange(n_t, device=x.device)
        rel = pos.unsqueeze(1) - pos.unsqueeze(0)  # (T, T) in [-(T-1), +(T-1)]
        in_win = rel.abs() <= self.window_radius
        rel_clamped = rel.clamp(-self.window_radius, self.window_radius) + self.window_radius  # [0, 2R]
        bias = self.rel_bias[:, rel_clamped]  # (H, T, T)

        scores = scores + bias.unsqueeze(0)
        scores = scores.masked_fill(~in_win.unsqueeze(0).unsqueeze(0), torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_t, self.d_model)
        return self.resid_drop(self.out_proj(ctx))


class _ConformerConvModule(nn.Module):
    """Conformer convolution module using replicate padding so constant inputs remain constant."""

    def __init__(
        self,
        d_model: int = 24,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"Expected odd kernel_size, got {kernel_size}")
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=int(kernel_size),
            padding=(int(kernel_size) - 1) // 2,
            padding_mode="replicate",
            groups=d_model,
        )
        self.dw_norm = StepLayerNorm1d(d_model)
        self.act = nn.SiLU()
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `(B, T_crop, D)` -> `(B, T_crop, D)`."""
        h = self.norm(x).transpose(1, 2)  # (B, D, T)
        h = F.glu(self.pw_in(h), dim=1)
        h = self.act(self.dw_norm(self.dw(h)))
        h = self.drop(self.pw_out(h))
        return h.transpose(1, 2)


class _MacaronFFN(nn.Module):
    def __init__(self, d_model: int = 24, expansion: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        hid = int(d_model) * int(expansion)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _CompactConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 24,
        n_heads: int = 4,
        window_radius: int = 32,
        conv_kernel: int = 7,
        ffn_expansion: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = _MacaronFFN(d_model, expansion=ffn_expansion, dropout=dropout)
        self.attn = _LocalRelPosSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_radius=window_radius,
            dropout=dropout,
        )
        self.conv = _ConformerConvModule(d_model=d_model, kernel_size=conv_kernel, dropout=dropout)
        self.ffn2 = _MacaronFFN(d_model, expansion=ffn_expansion, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class EEGConformerEncoder(nn.Module):
    """Compact boundary-safe EEG Conformer (`RF_stem = 19 <= 63`, pre-attention crop)."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 16,
        d_model: int = 24,
        n_blocks: int = 2,
        n_heads: int = 4,
        window_radius: int = 32,
        conv_kernel: int = 7,
        crop_receptive_field: int = 63,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.d_model = int(d_model)
        self.n_blocks = int(n_blocks)
        self.n_heads = int(n_heads)
        self.window_radius = int(window_radius)
        self.conv_kernel = int(conv_kernel)
        self.crop_receptive_field = int(crop_receptive_field)
        # Signals RefCAADModel.encode() that symmetric centre-cropping is already applied pre-attention
        self.outputs_cropped = True

        # Local spatio-temporal stem (RF_stem = 1 + 6 + 12 = 19 <= 63)
        self.stem_conv1 = nn.Conv1d(self.in_channels, self.d_model, kernel_size=7, padding=3)
        self.stem_norm1 = StepLayerNorm1d(self.d_model)
        self.stem_dw2 = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=7,
            dilation=2,
            padding=6,
            groups=self.d_model,
        )
        self.stem_pw2 = nn.Conv1d(self.d_model, self.d_model, kernel_size=1)
        self.stem_norm2 = StepLayerNorm1d(self.d_model)
        self.stem_act = nn.GELU()
        self.stem_drop = nn.Dropout(dropout)
        self.stem_receptive_field = 19
        if self.stem_receptive_field > self.crop_receptive_field:
            raise ValueError("Stem RF must not exceed crop_receptive_field.")

        self.blocks = nn.ModuleList(
            [
                _CompactConformerBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    window_radius=self.window_radius,
                    conv_kernel=self.conv_kernel,
                    ffn_expansion=2,
                    dropout=dropout,
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.out_proj = nn.Linear(self.d_model, self.out_channels)
        # Pre-crop local stem receptive field (guaranteed <= 63)
        self.receptive_field = self.stem_receptive_field

    def architecture_metadata(self) -> dict[str, Any]:
        return {
            "eeg_norm_type": "step_layer",
            "eeg_norm_groups": None,
            "temporal_mixing_type": "pre_cropped_local_relpos_conformer",
            "attention_config": {
                "d_model": self.d_model,
                "n_blocks": self.n_blocks,
                "n_heads": self.n_heads,
                "window_radius": self.window_radius,
                "pos_encoding": "relative_bias",
                "pre_attention_crop_rf": self.crop_receptive_field,
            },
            "graph_adjacency": None,
            "kernel_sizes": [7, 7, self.conv_kernel],
            "dilations": [1, 2],
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `(B, T, C)` -> `(B, T_crop, out_channels)`."""
        h = x.transpose(1, 2)  # (B, C, T)
        h = self.stem_drop(self.stem_act(self.stem_norm1(self.stem_conv1(h))))
        h = self.stem_drop(self.stem_act(self.stem_norm2(self.stem_pw2(self.stem_dw2(h)))))
        h = h.transpose(1, 2).contiguous()  # (B, T, d_model)

        # Crop excluded outer boundary samples BEFORE any attention or global mixing
        bw = _compute_crop_width_local(int(h.shape[1]), self.crop_receptive_field)
        if bw > 0:
            h = h[:, bw:-bw, :].contiguous()

        for blk in self.blocks:
            h = blk(h)

        return self.out_proj(h)


# ---------------------------------------------------------------------------
# 3. Graph-Temporal EEG Network (`--eeg-backbone graph_tcn`)
# ---------------------------------------------------------------------------


def build_anatomical_electrode_adjacency(n_channels: int) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Return `(adj_mask, edge_list)` for 6ch (`FC5,T7,CP5,FC6,T8,CP6`) or bilateral chain fallback."""
    if int(n_channels) == 6:
        adj = build_6ch_ear_adjacency()
        edges = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
        return adj, edges

    n_c = int(n_channels)
    adj = torch.eye(n_c, dtype=torch.float32)
    edges = []
    if n_c % 2 == 0 and n_c >= 4:
        half = n_c // 2
        for i in range(half - 1):
            edges.append((i, i + 1))
            edges.append((half + i, half + i + 1))
        for i in range(half):
            edges.append((i, half + i))
    else:
        for i in range(n_c - 1):
            edges.append((i, i + 1))
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj, edges


class _GraphTemporalResidualBlock(nn.Module):
    """Per-electrode dilated temporal conv + topology-masked signed GCN & 2-head GAT per time step."""

    def __init__(
        self,
        n_nodes: int,
        node_dim: int = 12,
        n_heads: int = 2,
        kernel_size: int = 7,
        dilation: int = 1,
        adj_mask: torch.Tensor | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if node_dim % n_heads != 0:
            raise ValueError(f"node_dim={node_dim} must be divisible by n_heads={n_heads}")
        if kernel_size % 2 == 0:
            raise ValueError(f"Expected odd kernel_size, got {kernel_size}")

        self.n_nodes = int(n_nodes)
        self.node_dim = int(node_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.node_dim // self.n_heads

        if adj_mask is None:
            adj_mask, _ = build_anatomical_electrode_adjacency(self.n_nodes)
        deg = adj_mask.sum(dim=-1).clamp(min=1.0)
        deg_inv_sqrt = deg.pow(-0.5)
        adj_norm = deg_inv_sqrt.unsqueeze(1) * adj_mask * deg_inv_sqrt.unsqueeze(0)
        self.register_buffer("adj_mask", (adj_mask > 0).float(), persistent=True)
        self.register_buffer("adj_norm", adj_norm, persistent=True)
        # Bounded learnable signed edge modulation restricted strictly to anatomical edges
        self.edge_delta = nn.Parameter(torch.zeros(self.n_nodes, self.n_nodes))

        pad = (int(dilation) * (int(kernel_size) - 1)) // 2
        self.node_tconv = nn.Conv2d(
            self.node_dim,
            self.node_dim,
            kernel_size=(1, int(kernel_size)),
            dilation=(1, int(dilation)),
            padding=(0, pad),
        )
        self.tnorm = nn.LayerNorm(self.node_dim)
        self.tact = nn.GELU()
        self.drop = nn.Dropout(dropout)

        # Signed GCN + masked 2-head GAT at each time step
        self.gcn_lin = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.q_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.k_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.v_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.gat_out = nn.Linear(self.node_dim, self.node_dim)
        self.gnorm = nn.LayerNorm(self.node_dim)

        self.ffn = nn.Sequential(
            nn.Linear(self.node_dim, 2 * self.node_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.node_dim, self.node_dim),
            nn.Dropout(dropout),
        )
        self.fnorm = nn.LayerNorm(self.node_dim)
        self.receptive_field_delta = int(dilation) * (int(kernel_size) - 1)

    def effective_adjacency(self) -> torch.Tensor:
        return self.adj_norm + 0.5 * torch.tanh(self.edge_delta) * self.adj_mask

    def forward(self, h_btnd: torch.Tensor) -> torch.Tensor:
        """h_btnd: `(B, T, N, D)` -> `(B, T, N, D)`."""
        bsz, n_t, n_nodes, _ = h_btnd.shape

        # 1. Per-node dilated temporal conv: (B, D, N, T)
        ht = h_btnd.permute(0, 3, 2, 1).contiguous()
        ht = self.node_tconv(ht).permute(0, 3, 2, 1).contiguous()  # (B, T, N, D)
        h = h_btnd + self.drop(self.tact(self.tnorm(ht)))

        # 2. Spatial graph aggregation per time step (zero temporal mixing)
        a_eff = self.effective_adjacency()  # (N, N)
        gcn_feat = torch.einsum("ij,btjd->btid", a_eff, self.gcn_lin(h))

        q = self.q_proj(h).view(bsz, n_t, n_nodes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj(h).view(bsz, n_t, n_nodes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj(h).view(bsz, n_t, n_nodes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        mask = (self.adj_mask > 0).view(1, 1, 1, n_nodes, n_nodes)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = self.drop(F.softmax(scores, dim=-1))
        gat_feat = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).contiguous().view(bsz, n_t, n_nodes, self.node_dim)

        h = self.gnorm(h + self.drop(gcn_feat + self.gat_out(gat_feat)))
        h = self.fnorm(h + self.ffn(h))
        return h


class GraphTCNEncoder(nn.Module):
    """Anatomical 6-electrode Graph-Temporal EEG Network (`RF = 47 <= 63`)."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 16,
        node_dim: int = 12,
        n_heads: int = 2,
        stem_kernel: int = 5,
        tcn_kernel: int = 7,
        dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if stem_kernel % 2 == 0 or tcn_kernel % 2 == 0:
            raise ValueError("GraphTCNEncoder requires odd kernel sizes.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.node_dim = int(node_dim)
        self.n_heads = int(n_heads)
        self.stem_kernel = int(stem_kernel)
        self.tcn_kernel = int(tcn_kernel)
        self.dilations = tuple(int(d) for d in dilations)
        self.outputs_cropped = False

        adj_mask, edge_list = build_anatomical_electrode_adjacency(self.in_channels)
        self.edge_list = edge_list
        self.register_buffer("adj_mask", adj_mask, persistent=True)

        # Shared per-electrode local temporal stem: (B, 1, N, T) -> (B, node_dim, N, T)
        self.node_stem = nn.Conv2d(
            1,
            self.node_dim,
            kernel_size=(1, self.stem_kernel),
            padding=(0, (self.stem_kernel - 1) // 2),
        )
        self.stem_norm = nn.LayerNorm(self.node_dim)
        self.stem_act = nn.GELU()

        self.blocks = nn.ModuleList(
            [
                _GraphTemporalResidualBlock(
                    n_nodes=self.in_channels,
                    node_dim=self.node_dim,
                    n_heads=self.n_heads,
                    kernel_size=self.tcn_kernel,
                    dilation=d,
                    adj_mask=adj_mask,
                    dropout=dropout,
                )
                for d in self.dilations
            ]
        )

        flat_dim = self.in_channels * self.node_dim
        self.readout = nn.Sequential(
            nn.Linear(flat_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, self.out_channels),
            nn.LayerNorm(self.out_channels),
        )
        self.receptive_field = (
            1
            + (self.stem_kernel - 1)
            + sum(b.receptive_field_delta for b in self.blocks)
        )

    def architecture_metadata(self) -> dict[str, Any]:
        electrodes = list(EXPECTED_6CH_CHANNELS) if self.in_channels == 6 else [f"ch_{i}" for i in range(self.in_channels)]
        return {
            "eeg_norm_type": "step_layer",
            "eeg_norm_groups": None,
            "temporal_mixing_type": "per_node_dilated_tcn_with_masked_gcn_gat",
            "attention_config": {
                "type": "spatial_node_gat",
                "n_heads": self.n_heads,
                "node_dim": self.node_dim,
            },
            "graph_adjacency": {
                "n_nodes": self.in_channels,
                "electrodes": electrodes,
                "anatomical_edges": [list(e) for e in self.edge_list],
                "n_nonzero_mask_entries": int((self.adj_mask > 0).sum().item()),
                "learnable_masked_edge_delta": True,
            },
            "kernel_sizes": [self.stem_kernel, self.tcn_kernel],
            "dilations": list(self.dilations),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `(B, T, N)` -> `(B, T, out_channels)`."""
        bsz, n_t, n_c = x.shape
        if n_c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {n_c}")

        # (B, 1, N, T) -> (B, node_dim, N, T) -> (B, T, N, node_dim)
        h = self.node_stem(x.transpose(1, 2).unsqueeze(1))
        h = h.permute(0, 3, 2, 1).contiguous()
        h = self.stem_act(self.stem_norm(h))

        for blk in self.blocks:
            h = blk(h)

        flat = h.view(bsz, n_t, self.in_channels * self.node_dim)
        return self.readout(flat)
