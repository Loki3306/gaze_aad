"""Causal chunked neural speech separator with overlap permutation tracking.

Wraps any `(1, T) -> (K, T)` neural separator (e.g., SpeechBrain SepFormer)
into a strictly causal streaming front-end implementing `CausalSourceSeparatorProtocol`:
  - Maintains a trailing `context_sec` causal ring buffer (zero future lookahead).
  - Runs the separator on `(context_sec)` whenever `step_sec` new samples arrive.
  - Solves frame-to-frame permutation ambiguity via Hungarian matching
    (`scipy.optimize.linear_sum_assignment`) on the overlap region's cosine similarity,
    with Hann crossfade over the overlap for click-free streaming output.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class CausalNeuralSeparatorConfig:
    n_sources: int = 2
    input_sr_hz: int = 16000
    model_sr_hz: int = 8000
    context_sec: float = 1.6
    step_sec: float = 0.25


class CausalOverlapNeuralSeparator:
    """Real-time causal chunked separator with overlap permutation alignment."""

    def __init__(
        self,
        separate_fn: Callable[[np.ndarray], np.ndarray],
        cfg: CausalNeuralSeparatorConfig | None = None,
    ) -> None:
        """`separate_fn`: takes 1D `(T_model,)` float32 mono at `model_sr_hz` -> `(K, T_model)`."""
        self.separate_fn = separate_fn
        self.cfg = cfg or CausalNeuralSeparatorConfig()
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self._ctx_in = int(round(c.context_sec * c.input_sr_hz))
        self._step_in = int(round(c.step_sec * c.input_sr_hz))
        self._in_ring = np.zeros(self._ctx_in, dtype=np.float64)
        self._new_since_sep = 0
        self._prev_tail_k: np.ndarray | None = None  # (K, overlap_in)
        self._out_buf = np.zeros((c.n_sources, 0), dtype=np.float64)
        self._pending_in = np.zeros(0, dtype=np.float64)
        self.step_ms_log: list[float] = []

    @property
    def algorithmic_latency_ms(self) -> float:
        """Minimum input->output delay: a step's samples are only emitted once the whole step has arrived."""
        return 1000.0 * float(self._step_in) / float(self.cfg.input_sr_hz)

    @staticmethod
    def _resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
        if orig_sr == new_sr or x.shape[-1] == 0:
            return x
        import torch
        import torchaudio.functional as TAF

        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        if t.ndim == 1:
            t = t.unsqueeze(0)
            y = TAF.resample(t, orig_sr, new_sr).squeeze(0).numpy()
        else:
            y = TAF.resample(t, orig_sr, new_sr).numpy()
        return y.astype(np.float64)

    def _run_step(self, chunk_in: np.ndarray) -> np.ndarray:
        """Advance by `len(chunk_in) == _step_in` causal samples -> `(K, _step_in)`."""
        c = self.cfg
        n_new = len(chunk_in)
        self._in_ring = np.concatenate([self._in_ring[n_new:], chunk_in])

        x_mod = self._resample(self._in_ring, c.input_sr_hz, c.model_sr_hz).astype(np.float32)
        est_mod = np.asarray(self.separate_fn(x_mod), dtype=np.float64)  # (K, T_mod)
        if est_mod.shape[0] != c.n_sources:
            raise ValueError(f"Expected {c.n_sources} separated streams, got {est_mod.shape}")
        est_in = self._resample(est_mod, c.model_sr_hz, c.input_sr_hz)
        if est_in.shape[1] < self._ctx_in:
            est_in = np.pad(est_in, ((0, 0), (0, self._ctx_in - est_in.shape[1])))
        est_in = est_in[:, -self._ctx_in :]

        # Mixture-consistent ridge projection onto causal _in_ring: locks +/- polarity & physical RMS scale
        in_energy = float(np.dot(self._in_ring, self._in_ring))
        norms = np.linalg.norm(est_in, axis=1)
        active = norms > 1e-8
        if in_energy > 1e-12 and np.any(active):
            u_act = est_in[active] / norms[active, None]
            k_act = int(u_act.shape[0])
            gram = u_act @ u_act.T + 1e-5 * np.eye(k_act, dtype=np.float64)
            alpha = np.linalg.solve(gram, u_act @ self._in_ring)
            proj = np.zeros_like(est_in)
            proj[active] = alpha[:, None] * u_act
            est_in = proj
        elif in_energy <= 1e-12:
            est_in = np.zeros_like(est_in)

        # Align stream permutation against previous step's overlap tail
        ov_len = self._ctx_in - n_new
        prev_last_sample: np.ndarray | None = None
        if self._prev_tail_k is not None and ov_len > 64:
            cur_ov = est_in[:, :ov_len]
            prev = self._prev_tail_k
            prev_last_sample = prev[:, -1].copy()
            # Signed cosine similarity (polarity is already locked to _in_ring)
            p_n = prev / (np.linalg.norm(prev, axis=1, keepdims=True) + 1e-12)
            c_n = cur_ov / (np.linalg.norm(cur_ov, axis=1, keepdims=True) + 1e-12)
            sim = p_n @ c_n.T
            _, col_ind = linear_sum_assignment(-sim)
            est_in = est_in[col_ind]

        out_step = est_in[:, -n_new:].copy()
        # Causal C0 boundary crossfade (10 ms) to remove 250 ms chunk-edge clicks
        if prev_last_sample is not None and ov_len >= 1 and n_new >= 16:
            n_xf = min(160, n_new // 4)
            delta_edge = prev_last_sample - est_in[:, ov_len - 1]
            ramp = np.linspace(1.0, 0.0, n_xf, endpoint=False, dtype=np.float64)[None, :]
            out_step[:, :n_xf] = out_step[:, :n_xf] + delta_edge[:, None] * ramp

        self._prev_tail_k = est_in[:, n_new:].copy()
        return out_step

    def process_frame(self, x_mono: np.ndarray) -> dict[Any, np.ndarray]:
        """Causal frame-synchronous contract: `(N,)` -> `{ 'sep_0': (N,), ... }`."""
        x = np.asarray(x_mono, dtype=np.float64).reshape(-1)
        n = len(x)
        if n == 0:
            return {f"sep_{k}": np.zeros(0, dtype=np.float64) for k in range(self.cfg.n_sources)}

        self._pending_in = np.concatenate([self._pending_in, x])
        while len(self._pending_in) >= self._step_in:
            step_chunk = self._pending_in[: self._step_in]
            self._pending_in = self._pending_in[self._step_in :]
            t_step0 = time.perf_counter()
            sep_step = self._run_step(step_chunk)
            self.step_ms_log.append((time.perf_counter() - t_step0) * 1000.0)
            self._out_buf = np.concatenate([self._out_buf, sep_step], axis=1)

        if self._out_buf.shape[1] >= n:
            out = self._out_buf[:, :n]
            self._out_buf = self._out_buf[:, n:]
        else:
            # Initial <= step_sec fill: emit equal-split passthrough until first neural step completes
            pad_n = n - self._out_buf.shape[1]
            eq = np.tile(x[-pad_n:] / float(self.cfg.n_sources), (self.cfg.n_sources, 1))
            out = np.concatenate([self._out_buf, eq], axis=1)
            self._out_buf = np.zeros((self.cfg.n_sources, 0), dtype=np.float64)

        return {f"sep_{k}": out[k] for k in range(self.cfg.n_sources)}


def make_speechbrain_sepformer_fn(
    model_id: str = "speechbrain/sepformer-libri2mix",
    *,
    savedir: str = "/kaggle/working/sb_sepformer",
    device: str = "cuda:0",
    use_fp16: bool = True,
) -> Callable[[np.ndarray], np.ndarray]:
    """Load SpeechBrain SepFormer once and return an in-memory `(T,) -> (K, T)` callable."""
    import torch
    from speechbrain.inference.separation import SepformerSeparation

    model = SepformerSeparation.from_hparams(
        source=model_id,
        savedir=savedir,
        run_opts={"device": device},
    )
    amp_ok = bool(use_fp16 and str(device).startswith("cuda") and torch.cuda.is_available())

    def _sep(x_1d: np.ndarray) -> np.ndarray:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_ok):
            wav_t = torch.from_numpy(np.asarray(x_1d, dtype=np.float32)).unsqueeze(0).to(device)
            est = model.separate_batch(wav_t)  # (1, T, K)
            return est[0].float().detach().cpu().numpy().T.astype(np.float64)

    return _sep
