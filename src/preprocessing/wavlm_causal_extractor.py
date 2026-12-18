"""Strictly causal chunked WavLM speech-foundation feature extractor for AAD.

Processes 16 kHz speech waveforms in causal sliding chunks (`chunk_sec=2.0`, `hop_sec=0.5`),
retaining only the rightmost causal `hop_sec` frames at each step so future audio `> t`
never enters any CNN or Transformer self-attention receptive field.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

WAVLM_FRAME_HZ = 50.0
WAVLM_STRIDE_SAMPLES = 320  # 16000 / 50 = 320 samples (20 ms)
TARGET_AAD_HZ = 64.0


def make_orthogonal_projection(in_dim: int = 768, out_dim: int = 64, seed: int = 2026) -> np.ndarray:
    """Deterministic Johnson-Lindenstrauss orthogonal projection `(in_dim, out_dim)`."""
    rng = np.random.default_rng(int(seed))
    mat = rng.standard_normal((int(in_dim), int(out_dim))).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    scale = math.sqrt(float(in_dim) / float(out_dim))
    return (q[:, :out_dim] * scale).astype(np.float32)


def causal_linear_resample_50_to_64(feat_tf: np.ndarray, n_out_64: int) -> np.ndarray:
    """Strictly causal linear interpolation from 50 Hz `(T_50, D)` to `n_out_64` @ 64 Hz.

    Sample `k` at `t_k = k / 64.0` uses only `50 Hz` frames at or before `t_k`
    (zero-order/causal linear lag bounded by `<= 20 ms`, zero future-frame lookahead).
    """
    n_in, d = feat_tf.shape
    if n_in == 0 or n_out_64 <= 0:
        return np.zeros((max(0, n_out_64), d), dtype=np.float32)
    t_out = np.arange(n_out_64, dtype=np.float64) / TARGET_AAD_HZ
    pos_50 = t_out * WAVLM_FRAME_HZ
    # Strictly causal: clamp upper index to floor(pos_50) (no frame > t_k is ever read)
    i1 = np.clip(np.floor(pos_50).astype(np.int64), 0, n_in - 1)
    i0 = np.clip(i1 - 1, 0, n_in - 1)
    frac = np.clip(pos_50 - i1, 0.0, 1.0).astype(np.float32)[:, None]
    # Causal backward-difference linear interp: f[i1] + frac * (f[i1] - f[i0])? No, stay convex: f[i1]
    # Better: use previous frame i0 and current causal frame i1 with weight 1 - 0.5*frac (bounded in [f[i0], f[i1]])
    return ((1.0 - 0.5 * frac) * feat_tf[i1] + (0.5 * frac) * feat_tf[i0]).astype(np.float32)


def extract_causal_chunked_features(
    wav_16k: np.ndarray,
    chunk_encoder_fn: Callable[[np.ndarray], np.ndarray],
    *,
    sr: int = 16000,
    chunk_sec: float = 2.0,
    hop_sec: float = 0.5,
    batch_chunks: int = 32,
) -> np.ndarray:
    """Run `chunk_encoder_fn` in strictly causal `hop_sec` steps over `wav_16k (N_samp,)`.

    `chunk_encoder_fn` takes `(B, L_chunk)` float32 audio and returns `(B, T_frames, D)`
    at `50 Hz` (`L_chunk // 320` or `L_chunk // 320 - 1` frames). Only the rightmost
    `hop_frames = round(hop_sec * 50)` causal frames are kept per hop.
    """
    wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    chunk_samp = int(round(chunk_sec * sr))
    hop_samp = int(round(hop_sec * sr))
    hop_frames = int(round(hop_sec * WAVLM_FRAME_HZ))
    n_samp = len(wav)
    if n_samp == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Pad left by (chunk_samp - hop_samp) zeros so the first hop [0, hop_samp) has full history
    left_pad = max(0, chunk_samp - hop_samp)
    n_hops = int(math.ceil(n_samp / float(hop_samp)))
    total_len = left_pad + n_hops * hop_samp
    padded = np.zeros(total_len, dtype=np.float32)
    padded[left_pad : left_pad + n_samp] = wav

    chunks = np.stack(
        [padded[h * hop_samp : h * hop_samp + chunk_samp] for h in range(n_hops)],
        axis=0,
    )  # (n_hops, chunk_samp)

    out_parts: list[np.ndarray] = []
    for s0 in range(0, n_hops, batch_chunks):
        batch = chunks[s0 : s0 + batch_chunks]
        feats = np.asarray(chunk_encoder_fn(batch), dtype=np.float32)  # (B, T_f, D)
        if feats.shape[1] < hop_frames:
            raise ValueError(f"Chunk encoder returned {feats.shape[1]} frames < hop_frames={hop_frames}")
        out_parts.append(feats[:, -hop_frames:, :])

    seq_50hz = np.concatenate(out_parts, axis=0).reshape(n_hops * hop_frames, -1)
    max_frames = int(math.ceil(n_samp / float(WAVLM_STRIDE_SAMPLES)))
    return seq_50hz[:max_frames]


class CausalWavLMChunkEncoder:
    """HF `WavLM` mid-layer causal chunk encoder with deterministic 768->64 projection."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        *,
        layers: Sequence[int] = (5, 6, 7, 8, 9),
        out_dim: int = 64,
        device: str = "cuda:0",
        proj_seed: int = 2026,
    ) -> None:
        from transformers import AutoModel

        self.device = torch.device(device)
        self.layers = tuple(int(l) for l in layers)
        self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        h_dim = int(self.model.config.hidden_size)
        self.proj = torch.from_numpy(make_orthogonal_projection(h_dim, out_dim, seed=proj_seed)).to(self.device)

    @torch.no_grad()
    def __call__(self, chunks_bt: np.ndarray) -> np.ndarray:
        ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else torch.no_grad()
        with ctx:
            x = torch.from_numpy(np.ascontiguousarray(chunks_bt)).to(device=self.device, dtype=torch.float32)
            # Per-chunk causal RMS normalization (matches WavLM feature extractor expectation)
            x = x / (x.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
            out = self.model(x, output_hidden_states=True)
            hs = torch.stack([out.hidden_states[i] for i in self.layers], dim=0).mean(dim=0)  # (B, T_f, 768)
            z = torch.matmul(hs.float(), self.proj)  # (B, T_f, out_dim)
            return z.detach().cpu().numpy().astype(np.float32)
