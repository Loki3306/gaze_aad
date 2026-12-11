"""Official MAESTRO windowing, split indexing, and AADDataset parity module.

Reference source of truth:
    ASPIRE-OSU/MAESTRO `scripts/dataloader.py`:
    - `load_trial()` clipping, nominal padding & windowing (lines 780-842)
    - `subject_per_window()`, `content_per_window()` (lines 992-1001)
    - `get_official_split_windows()`, `carve_inner_val()`, `carve_inner_val_content()` (lines 1057-1155)
    - `AADDataset`, `SubjectBatchSampler`, `collate_fn` (lines 1160-1267)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.preprocessing.eeg_preprocessing import N_EEG_CH, TARGET_FS
from src.preprocessing.audio_preprocessing import N_SPEAKERS

TRIAL_SEC = 30.0
WINDOW_SEC = 30.0


def window_trial_arrays(
    eeg_proc: np.ndarray | None,
    envs: list[np.ndarray],
    attended_speaker: int,
    window_sec: float = WINDOW_SEC,
    hop_sec: float | None = None,
    target_fs: int = TARGET_FS,
    trial_sec: float = TRIAL_SEC,
) -> dict[str, Any] | None:
    """Clip EEG and audio envelopes to shortest span, pad to nominal 30s if within 1s, and window."""
    lengths = [len(e) for e in envs]
    if eeg_proc is not None:
        lengths.append(len(eeg_proc))
    min_len = min(lengths)

    envs_c = [e[:min_len] for e in envs]
    eeg_c = eeg_proc[:min_len] if eeg_proc is not None else None

    hop_eff = hop_sec if hop_sec is not None else window_sec
    window_samp = int(round(window_sec * target_fs))
    hop_samp = int(round(hop_eff * target_fs))
    if window_samp <= 0 or hop_samp <= 0:
        return None

    # Official nominal 30s padding rule (dataloader.py lines 813-817)
    nominal = int(round(trial_sec * target_fs))
    if 0 < nominal - min_len <= target_fs:
        min_len = nominal
    if min_len < window_samp:
        return None

    starts = list(range(0, min_len - window_samp + 1, hop_samp))
    n_win = len(starts)
    if n_win == 0:
        return None

    def _win(x: np.ndarray | None, C: int) -> np.ndarray | None:
        if x is None:
            return None
        if len(x) < min_len:
            pad = np.zeros((min_len - len(x), C), dtype=np.float32)
            x = np.concatenate([x, pad], axis=0)
        out = np.zeros((n_win, window_samp, C), dtype=np.float32)
        for i, s in enumerate(starts):
            out[i] = x[s:s + window_samp]
        return out

    eeg_ch = eeg_c.shape[1] if eeg_c is not None else N_EEG_CH
    return {
        "eeg": _win(eeg_c, eeg_ch),
        "audio": [_win(e, int(e.shape[1]) if e.ndim == 2 else 1) for e in envs_c],
        "att_idxs": np.full(n_win, attended_speaker - 1, dtype=np.int64),
        "n_windows": n_win,
        "min_len_before_pad": int(min(lengths)),
        "effective_len": int(min_len),
    }


def subject_per_window(data: dict[str, Any]) -> np.ndarray:
    """Listener ID for every window."""
    return data["trial_meta_subject"][np.searchsorted(data["trial_meta_ids"], data["trial_ids"])]


def content_per_window(data: dict[str, Any]) -> np.ndarray:
    """Stimulus-content ID for every window."""
    return data["trial_meta_tid"][np.searchsorted(data["trial_meta_ids"], data["trial_ids"])]


def get_official_split_windows(data: dict[str, Any], fold: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return `(train_idx, test_idx)` window indices for an official LOSO or intra/within fold."""
    setting = fold["setting"]
    win_trial_lookup = np.searchsorted(data["trial_meta_ids"], data["trial_ids"])

    if setting == "loso":
        test_subj_ints = {int(s.lstrip("S")) for s in fold["test_subjects"]}
        train_subj_ints = {int(s.lstrip("S")) for s in fold["train_subjects"]}
        subj_per_win = data["trial_meta_subject"][win_trial_lookup]
        train_idx = np.where(np.isin(subj_per_win, list(train_subj_ints)))[0]
        test_idx = np.where(np.isin(subj_per_win, list(test_subj_ints)))[0]
    elif setting in ("intra", "within"):
        test_content_set = set(fold["test_trials"])
        train_content_set = set(fold["train_trials"])
        content_per_win = data["trial_meta_tid"][win_trial_lookup]
        train_idx = np.where(np.isin(content_per_win, list(train_content_set)))[0]
        test_idx = np.where(np.isin(content_per_win, list(test_content_set)))[0]
    else:
        raise ValueError(f"Unknown official split setting: {setting}")

    return train_idx, test_idx


def carve_inner_val(
    data: dict[str, Any],
    window_idx: np.ndarray,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Subject-disjoint inner validation split (`dataloader.carve_inner_val`)."""
    subj_lookup = data["trial_meta_subject"][
        np.searchsorted(data["trial_meta_ids"], data["trial_ids"][window_idx])
    ]
    unique_subjects = np.unique(subj_lookup)
    rng = np.random.default_rng(seed)
    n_val_subj = max(1, int(round(val_frac * len(unique_subjects))))
    val_subjects = set(rng.choice(unique_subjects, size=n_val_subj, replace=False).tolist())
    is_val = np.isin(subj_lookup, list(val_subjects))
    return window_idx[~is_val], window_idx[is_val]


def carve_inner_val_content(
    data: dict[str, Any],
    window_idx: np.ndarray,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Content-disjoint inner validation split (`dataloader.carve_inner_val_content`)."""
    content_lookup = data["trial_meta_tid"][
        np.searchsorted(data["trial_meta_ids"], data["trial_ids"][window_idx])
    ]
    unique_content = np.unique(content_lookup)
    rng = np.random.default_rng(seed)
    n_val_content = max(1, int(round(val_frac * len(unique_content))))
    val_content = set(rng.choice(unique_content, size=n_val_content, replace=False).tolist())
    is_val = np.isin(content_lookup, list(val_content))
    return window_idx[~is_val], window_idx[is_val]


def compute_global_content_holdout(
    data: dict[str, Any],
    held_out_content_frac: float = 0.2,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Global stimulus-content holdout for LOSO (`dataloader.compute_global_content_holdout`)."""
    from sklearn.model_selection import train_test_split

    unique_content = np.unique(data["trial_meta_tid"])
    content_att = np.array([
        data["trial_meta_att_idx"][data["trial_meta_tid"] == c][0]
        for c in unique_content
    ])
    train_content, heldout_content = train_test_split(
        unique_content, test_size=held_out_content_frac, stratify=content_att, random_state=seed
    )
    return set(train_content.tolist()), set(heldout_content.tolist())


class AADDataset(Dataset):
    """EEG-only parity implementation of official `dataloader.AADDataset`."""

    def __init__(
        self,
        data: dict[str, Any],
        window_idx: np.ndarray,
        bank: dict[str, Any],
        train: bool = True,
        n_cand: int = N_SPEAKERS,
        seed: int = 0,
    ):
        self.gidx = np.asarray(window_idx)
        self.train = train
        self.K = n_cand
        self.seed = seed
        self.eeg = torch.from_numpy(data["eeg"][self.gidx]) if data.get("eeg") is not None else None
        self.A = torch.from_numpy(bank["A"][self.gidx])  # (n, K, T)
        self.pos = bank["pos"][self.gidx]
        self.spk_meaningful = bank["spk_meaningful"]
        self.att_idxs = data["att_idxs"][self.gidx].astype(np.int64)
        self.subject = subject_per_window(data)[self.gidx].astype(np.int64)

    def __len__(self) -> int:
        return len(self.gidx)

    def _perm(self, i: int) -> torch.Tensor:
        if self.train:
            return torch.randperm(self.K)
        return torch.from_numpy(np.random.default_rng(int(self.gidx[i])).permutation(self.K))

    def __getitem__(self, i: int):
        perm = self._perm(i)
        cands = self.A[i][perm]  # (K, T)
        label = int((perm == int(self.pos[i])).nonzero()[0].item())
        spk_of_slot = (
            perm.clone()
            if self.spk_meaningful
            else torch.full((self.K,), int(self.att_idxs[i]), dtype=torch.long)
        )
        return (
            self.eeg[i] if self.eeg is not None else None,
            None,  # video excluded
            None,  # gaze excluded
            None,  # imu excluded
            cands.unsqueeze(-1).contiguous(),  # (K, T, 1)
            label,
            spk_of_slot,
            int(self.att_idxs[i]),
            int(self.subject[i]),
        )


class SubjectBatchSampler(Sampler):
    """Single-listener batch sampler (`dataloader.SubjectBatchSampler`)."""

    def __init__(self, subjects: np.ndarray, batch_size: int, shuffle: bool = True, seed: int = 0, min_batch: int = 4):
        self.groups = [np.where(subjects == s)[0] for s in np.unique(subjects)]
        self.bs = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.min_batch = min_batch
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        for g in self.groups:
            g_copy = g.copy()
            if self.shuffle:
                rng.shuffle(g_copy)
            for s0 in range(0, len(g_copy), self.bs):
                b = g_copy[s0:s0 + self.bs]
                if len(b) >= self.min_batch:
                    batches.append(b.tolist())
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return sum(max(0, len(g) // self.bs) for g in self.groups)


def collate_fn(batch):
    """Collate function matching `dataloader.collate_fn`."""
    def _stack(i: int):
        return torch.stack([b[i] for b in batch]) if batch[0][i] is not None else None

    cands = torch.stack([b[4] for b in batch])  # (B, K, T, 1)
    return (
        _stack(0),
        _stack(1),
        _stack(2),
        _stack(3),
        [cands[:, k] for k in range(cands.shape[1])],
        torch.tensor([b[5] for b in batch], dtype=torch.long),
        torch.stack([b[6] for b in batch]),
        torch.tensor([b[7] for b in batch], dtype=torch.long),
        torch.tensor([b[8] for b in batch], dtype=torch.long),
    )
