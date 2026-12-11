"""Six-node left/right ear-EEG graph attention residual branch (E8)."""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_6CH_CHANNELS: Tuple[str, ...] = ("FC5", "T7", "CP5", "FC6", "T8", "CP6")


def build_6ch_ear_adjacency() -> torch.Tensor:
    """Return fixed 6x6 adjacency mask for (FC5, T7, CP5, FC6, T8, CP6).

    Edges:
      - Self-loops: (i, i)
      - Left temporal chain: FC5 <-> T7 <-> CP5
      - Right temporal chain: FC6 <-> T8 <-> CP6
      - Cross-hemisphere homologous pairs: FC5 <-> FC6, T7 <-> T8, CP5 <-> CP6
    """
    adj = torch.eye(6, dtype=torch.float32)
    edges = (
        (0, 1), (1, 2),  # L chain
        (3, 4), (4, 5),  # R chain
        (0, 3), (1, 4), (2, 5),  # cross-hemisphere homologous
    )
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


def validate_6ch_topology(ch_names: Sequence[str] | None) -> None:
    """Verify channel order matches the 6-node bilateral topology."""
    if ch_names is None:
        return
    if tuple(ch_names) != EXPECTED_6CH_CHANNELS:
        raise ValueError(
            f"E8 graph requires channel order {EXPECTED_6CH_CHANNELS}, got {tuple(ch_names)}"
        )


class SixNodeGraphAttentionLayer(nn.Module):
    """Multi-head masked graph attention across the 6 electrode nodes per time step."""

    def __init__(
        self,
        node_dim: int = 8,
        n_heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if node_dim % n_heads != 0:
            raise ValueError(f"node_dim={node_dim} must be divisible by n_heads={n_heads}")
        self.node_dim = int(node_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.node_dim // self.n_heads

        self.q_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.k_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.v_proj = nn.Linear(self.node_dim, self.node_dim, bias=False)
        self.out_proj = nn.Linear(self.node_dim, self.node_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(self.node_dim)
        self.register_buffer("adj_mask", build_6ch_ear_adjacency(), persistent=True)

    def forward(self, h_btnd: torch.Tensor) -> torch.Tensor:
        """Apply masked graph attention over N=6 nodes on (B, T, 6, node_dim)."""
        bsz, n_t, n_nodes, _ = h_btnd.shape
        if n_nodes != 6:
            raise ValueError(f"Expected 6 nodes, got {n_nodes}")

        q = self.q_proj(h_btnd).view(bsz, n_t, n_nodes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj(h_btnd).view(bsz, n_t, n_nodes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj(h_btnd).view(bsz, n_t, n_nodes, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = (self.adj_mask > 0).view(1, 1, 1, n_nodes, n_nodes)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        agg = torch.matmul(attn, v)  # (B, T, H, N, head_dim)
        agg = agg.permute(0, 1, 3, 2, 4).contiguous().view(bsz, n_t, n_nodes, self.node_dim)
        return self.norm(h_btnd + self.out_proj(agg))


class SixNodeGraphAttentionResidualBranch(nn.Module):
    """Per-electrode temporal encoder + 6-node GAT + linear readout (E8)."""

    def __init__(
        self,
        in_channels: int = 6,
        d_common: int = 16,
        node_dim: int = 8,
        n_heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if in_channels != 6:
            raise ValueError(f"SixNodeGraphAttentionResidualBranch expects 6 channels, got {in_channels}")
        self.in_channels = int(in_channels)
        self.d_common = int(d_common)
        self.node_dim = int(node_dim)

        hidden = self.in_channels * self.node_dim
        self.node_temporal = nn.Sequential(
            nn.Conv1d(
                self.in_channels,
                hidden,
                kernel_size=5,
                padding=2,
                groups=self.in_channels,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                hidden,
                hidden,
                kernel_size=5,
                padding=4,
                dilation=2,
                groups=self.in_channels,
            ),
            nn.GELU(),
        )
        self.gat = SixNodeGraphAttentionLayer(
            node_dim=self.node_dim,
            n_heads=int(n_heads),
            dropout=float(dropout),
        )
        # No final output dropout on residual representation.
        self.readout = nn.Conv1d(hidden, self.d_common, kernel_size=1)

    def forward(self, eeg_btc: torch.Tensor) -> torch.Tensor:
        """Encode (B, T, 6) EEG into (B, T, d_common) via 6-node graph attention."""
        if eeg_btc.ndim != 3 or eeg_btc.shape[-1] != self.in_channels:
            raise ValueError(f"Expected (B, T, 6), got {tuple(eeg_btc.shape)}")
        bsz, n_t, _ = eeg_btc.shape
        x_bct = eeg_btc.transpose(1, 2).contiguous()
        node_feat = self.node_temporal(x_bct)  # (B, 6*node_dim, T)
        node_btnd = (
            node_feat.view(bsz, self.in_channels, self.node_dim, n_t)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        graph_btnd = self.gat(node_btnd)
        flat_bdt = (
            graph_btnd.permute(0, 2, 3, 1)
            .contiguous()
            .view(bsz, self.in_channels * self.node_dim, n_t)
        )
        out = self.readout(flat_bdt)
        return out.transpose(1, 2).contiguous()
