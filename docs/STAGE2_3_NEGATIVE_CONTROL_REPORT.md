# Stage 2.3: Negative Control & Invariance Protocol

> **Status:** Implementation ready; awaiting Kaggle execution on the frozen Fold 0 checkpoint (`smoke_within_f0_w30_h15_s42_20261207T084544Z.pt`).

## 1. Clarification of Stage 2.2 `val_null` and `test_null`

In `src/evaluation/maestro_evaluator.py::Evaluator.battery()` (ported from `MAESTRO_ref/scripts/evaluation.py`):
- `val_null` and `test_null` (`null_mean`) are computed by **permuting the encoded EEG embeddings across test/validation windows** while each window retains its own `qmatch` audio candidates, `spk_of_slot`, and `label`.
- It is **not** zero EEG (`zeros_accuracy` is reported separately) and **not** label permutation.

## 2. Seven-Control Definitions (Identical Held-Out Test Windows)

1. **`real_eeg`**: Original `(EEG, qmatch audio, label)` pairing; must match saved Fold 0 `test_results.accuracy` (`0.6125`) within `1e-5`.
2. **`zero_eeg`**: Replaces EEG tensor with zeros through the exact same inference pipeline.
3. **`shuffled_eeg_time`**: Independently permutes temporal samples per window (`seed = 42 + 101`), preserving each channel's exact marginal value distribution.
4. **`eeg_audio_mismatch`**: Pairs each window's EEG with audio candidates and label from a window with a **different `trial_id`, different `content_tid`, and different `subject`** (`seed = 42 + 202`).
5. **`wrong_labels`**: Independent balanced permutation of the test label vector (`seed = 42 + 303`), preserving exact class counts.
6. **`candidate_audio_permutation`** *(invariance test)*: Randomly permutes the 4 candidate slots per window and updates `spk_of_slot` and `label` consistently (`seed = 42 + 404`); inverse-mapped predictions must match `real_eeg` 100%.
7. **`eeg_time_shift`**: Deterministic temporal shifts (`-32, -16, -8, +8, +16, +32` samples at 64 Hz = `±500, ±250, ±125 ms`) with zero-padded boundaries.

## 3. Executed Results (To Be Populated From Kaggle Output)

Run `scripts/11_run_negative_controls.py` on Kaggle to generate `/kaggle/working/gaze_aad_outputs/stage2_3_negative_controls.md` and `stage2_3_negative_controls.json`.
