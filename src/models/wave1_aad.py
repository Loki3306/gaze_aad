"""Wave 1 models: A3b MultiLagCouplingHead & A1a MultiViewEnvelopeAudioEncoder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.maestro_classification import AADModel, CouplingHead, DilatedEncoder
from src.preprocessing.audio_preprocessing import (
    N_SPEAKERS,
    quantile_match_candidates,
    shape_features,
)


def compute_onset_envelope(A_env_nkt: np.ndarray) -> np.ndarray:
    """Compute half-wave rectified acoustic onset edge from `(N, K, T)` envelopes and qmatch per window."""
    N, K, T = A_env_nkt.shape
    diff = np.zeros_like(A_env_nkt, dtype=np.float32)
    diff[:, :, 1:] = np.maximum(0.0, A_env_nkt[:, :, 1:] - A_env_nkt[:, :, :-1])
    # Short 3-tap smoothing (~47 ms at 64 Hz) before per-window across-candidate quantile matching
    smoothed = diff.copy()
    if T >= 3:
        smoothed[:, :, 1:-1] = (diff[:, :, :-2] + diff[:, :, 1:-1] + diff[:, :, 2:]) / 3.0
    return quantile_match_candidates(smoothed)


def make_multiview_candidate_bank(
    data: dict[str, Any],
    base_bank: dict[str, Any],
    use_onset: bool = True,
) -> dict[str, Any]:
    """Build `(N, K, T, F)` multi-view candidate bank with independent per-feature `qmatch`."""
    A_env = base_bank["A"]  # (N, K, T) already qmatched
    if not use_onset:
        A_mv = A_env[..., np.newaxis]
        views = ("env",)
    else:
        A_onset = compute_onset_envelope(A_env)
        A_mv = np.stack([A_env, A_onset], axis=-1)
        views = ("env", "onset")
    return {
        "construction": f"{base_bank['construction']}+{'+'.join(views)}",
        "A": np.ascontiguousarray(A_mv, dtype=np.float32),
        "pos": base_bank["pos"],
        "views": views,
    }


def audio_only_probe_multiview(
    mv_bank: dict[str, Any],
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Shortcut probe on concatenated `shape_features` across all audio views."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    A_mv, labels = mv_bank["A"], mv_bank["pos"]
    N, K, T, F_views = A_mv.shape
    feats = [shape_features(A_mv[:, :, :, f].reshape(N * K, T)) for f in range(F_views)]
    X = np.concatenate(feats, axis=1)
    y = np.zeros(N * K, dtype=np.int64)
    y[np.arange(N) * K + labels] = 1
    g = np.repeat(groups, K)

    oof = np.zeros(N * K, dtype=np.float64)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=g):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]

    preds = oof.reshape(N, K).argmax(1)
    acc = float((preds == labels).mean())
    return {
        "construction": mv_bank["construction"],
        "accuracy": acc,
        "chance_level": 1.0 / K,
        "passed_shortcut_gate": acc <= 0.28,
        "n_windows": int(N),
        "n_views": int(F_views),
    }


class MultiLagCouplingHead(nn.Module):
    """Causal multi-lag Pearson correlation head preserving `CouplingHead` loss API."""

    def __init__(
        self,
        d_common: int = 16,
        lags: Sequence[int] = (0, 4, 8, 12, 16),
        init_tau: float = 0.07,
    ):
        super().__init__()
        self.d_common = d_common
        self.lags = tuple(int(l) for l in lags)
        if 0 not in self.lags:
            raise ValueError("MultiLagCouplingHead requires lag=0 to be included.")
        self.w = nn.Linear(d_common, 1, bias=False)
        self.lag_w = nn.Linear(d_common * len(self.lags), 1, bias=False)
        nn.init.zeros_(self.lag_w.weight)
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / init_tau)))

    def init_from_coupling_head(self, base_head: CouplingHead) -> None:
        with torch.no_grad():
            self.w.weight.copy_(base_head.w.weight)
            self.log_tau.copy_(base_head.log_tau)
            nn.init.zeros_(self.lag_w.weight)
            idx0 = self.lags.index(0)
            self.lag_w.weight[:, idx0 * self.d_common : (idx0 + 1) * self.d_common].copy_(base_head.w.weight)

    @staticmethod
    def corr(b: torch.Tensor, a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return CouplingHead.corr(b, a, eps=eps)

    def score_from_corr(self, c: torch.Tensor) -> torch.Tensor:
        return self.w(c).squeeze(-1) * self.log_tau.exp()

    def _multilag_corr(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        T = b.shape[1]
        corrs = []
        for lag in self.lags:
            if lag == 0:
                corrs.append(self.corr(b, a))
            elif lag > 0 and lag < T:
                corrs.append(self.corr(b[:, lag:, :], a[:, : T - lag, :]))
            else:
                corrs.append(torch.zeros(b.shape[0], self.d_common, device=b.device, dtype=b.dtype))
        return torch.cat(corrs, dim=-1)

    def forward(self, brain_enc: torch.Tensor, audio_encs: list[torch.Tensor]) -> torch.Tensor:
        tau = self.log_tau.exp()
        s = torch.stack([self.lag_w(self._multilag_corr(brain_enc, a)).squeeze(-1) * tau for a in audio_encs], dim=1)
        return s - s.mean(1, keepdim=True)


class MultiViewEnvelopeAudioEncoder(nn.Module):
    """Envelope + zero-initialized residual acoustic onset encoder."""

    def __init__(
        self,
        D_common: int = 16,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.enc_env = DilatedEncoder(
            in_channels=1,
            dilation_filters=D_common,
            layers=layers,
            spatial=False,
            direction=direction,
            dropout=dropout,
        )
        self.enc_onset = DilatedEncoder(
            in_channels=1,
            dilation_filters=D_common,
            layers=layers,
            spatial=False,
            direction=direction,
            dropout=dropout,
        )
        self.beta_onset = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 1 or 2) -> (B, T, D_common)."""
        out = self.enc_env(x[:, :, :1])
        if x.shape[-1] > 1:
            out = out + self.beta_onset * self.enc_onset(x[:, :, 1:2])
        return out


class Wave1AADModel(nn.Module):
    """Configurable Wave 1 wrapper preserving E0 `AADModel` parity & `Evaluator` compatibility."""

    def __init__(
        self,
        n_eeg_ch: int = 6,
        use_multilag: bool = False,
        lags: Sequence[int] = (0, 4, 8, 12, 16),
        use_onset_audio: bool = False,
        D_eeg: int = 16,
        D_common: int = 16,
        spatial_filters: int = 8,
        layers: int = 5,
        direction: str = "centred",
        dropout: float = 0.1,
        adversary: bool = True,
        n_classes: int = N_SPEAKERS,
    ):
        super().__init__()
        self.mode = "eeg"
        self.n_eeg_ch = n_eeg_ch
        self.D_common = D_common
        self.n_classes = n_classes
        self.modalities = ("eeg",)
        self.couple_mod = "eeg"
        self.use_multilag = use_multilag
        self.use_onset_audio = use_onset_audio

        self.e0_base = AADModel(
            mode="eeg",
            D_eeg=D_eeg,
            D_common=D_common,
            spatial_filters=spatial_filters,
            layers=layers,
            direction=direction,
            dropout=dropout,
            adversary=adversary,
            n_classes=n_classes,
            n_eeg_ch=n_eeg_ch,
        )
        self.spatial_heads = self.e0_base.spatial_heads
        self.adversary = self.e0_base.adversary

        if use_multilag:
            self.head = MultiLagCouplingHead(d_common=D_common, lags=lags)
        else:
            self.head = self.e0_base.head

        if use_onset_audio:
            self.audio_encoder = MultiViewEnvelopeAudioEncoder(
                D_common=D_common, layers=layers, direction=direction, dropout=dropout
            )
        else:
            self.audio_encoder = self.e0_base.audio_encoder

    def load_e0_checkpoint(self, ckpt_path: str | Path, map_location: Any = None) -> None:
        from src.models.e7_e8_residual_model import extract_e0_state_dict

        state = extract_e0_state_dict(torch.load(ckpt_path, map_location=map_location))
        self.e0_base.load_state_dict(state, strict=True)
        if self.use_multilag:
            self.head.init_from_coupling_head(self.e0_base.head)
        if self.use_onset_audio:
            self.audio_encoder.enc_env.load_state_dict(self.e0_base.audio_encoder.state_dict(), strict=True)

    def encode(self, inputs: dict) -> dict[str, torch.Tensor]:
        return self.e0_base.encode(inputs)

    def encode_audio(self, audio_list: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self.audio_encoder(a) for a in audio_list]

    def forward(
        self,
        eeg=None,
        video=None,
        gaze=None,
        imu=None,
        audio=None,
        spk_of_slot=None,
        brain_override=None,
        adv_lam: float = 1.0,
    ) -> dict[str, Any]:
        embs = self.encode({"eeg": eeg})
        out: dict[str, Any] = {
            "embs": embs,
            "logits": None,
            "couple_logits": None,
            "spk_logits": {},
            "audio_encs": None,
            "brain_enc": None,
        }
        brain_enc = embs.get("eeg") if brain_override is None else brain_override
        if brain_enc is not None and audio is not None:
            audio_encs = self.encode_audio(audio)
            out["brain_enc"] = brain_enc
            out["audio_encs"] = audio_encs
            out["couple_logits"] = self.head(brain_enc, audio_encs)
            if self.adversary is not None:
                out["adv_logits"] = self.adversary(audio_encs, adv_lam)

        if "eeg" in embs:
            out["spk_logits"]["eeg"] = self.spatial_heads["eeg"](embs["eeg"])

        logits = out["couple_logits"]
        if out["spk_logits"] and spk_of_slot is not None:
            sp = next(iter(out["spk_logits"].values()))
            slot = torch.gather(sp, 1, spk_of_slot)
            logits = slot if logits is None else logits + slot
        out["logits"] = logits
        return out
