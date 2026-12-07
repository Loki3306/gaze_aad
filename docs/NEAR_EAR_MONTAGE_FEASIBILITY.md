# Near-Ear Montage Feasibility on MAESTRO

## 1. Executive Summary

- **Target 6-channel C-shaped peri-auricular montage (`FT7, T7, TP7, FT8, T8, TP8`)**: **Not directly available** in MAESTRO. `FT7`, `TP7`, `FT8`, and `TP8` are absent from MAESTRO's 32-channel ANT Neuro eego montage; only `T7` and `T8` exist.
- **Strictly peri-auricular electrodes in MAESTRO**: Only **4 channels** (`T7, M1` on the left; `T8, M2` on the right) are physically peri-auricular/mastoid. Moreover, `M1` and/or `M2` are flagged bad in **8 of 16 subjects** in `metadata/bad_channels.csv` (`S01: M1;M2`, `S02: M2`, `S03: M1;M2`, `S04: M2`, `S11: M1;M2`, `S13: M1;M2`, `S14: M1;M2`, `S16: M1`), and MAESTRO's official preprocessing (`filter_reference_eeg`) uses `(M1, M2)` as the primary reference when available.
- **8-channel near-ear verdict**: MAESTRO **cannot** support a physically pure 8-channel C-shaped peri-auricular montage. Reaching 8 channels in MAESTRO requires either using `M1/M2` alongside superior-lateral temporal/central-parietal channels (`FC5, FC6, CP5, CP6`) or encroaching onto frontal/temple (`F7, F8`) and lateral parietal (`P7, P8`) sites.
- **Retrospective proxy montages**: While true cEEGrid / on-ear C-shaped geometry cannot be reproduced verbatim from MAESTRO, MAESTRO supports **retrospective lateral-temporal channel-subset experiments** (`temporal_6ch_fc_cp`, `temporal_6ch_1020`, `peri_auricular_4ch`, and an explicitly labeled `temporal_8ch_ring_proxy`) provided raw channels are subsetted **before** filtering, bad-channel interpolation, and referencing.

---

## 2. Full 32-Channel MAESTRO Feasibility Table

Source of channel list: `configs/dataset.yaml` (verified against MAESTRO 32-channel layout).

| Channel | Left/Right | Anatomical location | Near-ear eligibility | Available in MAESTRO |
| :--- | :--- | :--- | :--- | :--- |
| `Fp1` | Left | Prefrontal / forehead | No (forehead) | Yes |
| `Fpz` | Midline | Prefrontal / forehead midline | No (forehead) | Yes |
| `Fp2` | Right | Prefrontal / forehead | No (forehead) | Yes |
| `F7` | Left | Anterior-inferior frontal / lateral temple | Borderline / No (frontal/temple, EOG-prone) | Yes |
| `F3` | Left | Frontal dorsolateral | No (frontal scalp) | Yes |
| `Fz` | Midline | Frontal midline | No (frontal scalp) | Yes |
| `F4` | Right | Frontal dorsolateral | No (frontal scalp) | Yes |
| `F8` | Right | Anterior-inferior frontal / lateral temple | Borderline / No (frontal/temple, EOG-prone) | Yes |
| `FC5` | Left | Inferior fronto-central (~3–4 cm supero-anterior to ear) | Borderline proxy (lateral-temporal/fronto-central) | Yes |
| `FC1` | Left | Superior fronto-central | No (central scalp) | Yes |
| `FC2` | Right | Superior fronto-central | No (central scalp) | Yes |
| `FC6` | Right | Inferior fronto-central (~3–4 cm supero-anterior to ear) | Borderline proxy (lateral-temporal/fronto-central) | Yes |
| `M1` | Left | Left mastoid (posterior-inferior peri-auricular) | Yes (peri-auricular; often bad/ref in MAESTRO) | Yes |
| `T7` | Left | Left mid-temporal (directly superior to ear) | Yes (strictly near-ear) | Yes |
| `C3` | Left | Central scalp | No (central scalp) | Yes |
| `Cz` | Midline | Vertex / central midline | No (central scalp) | Yes |
| `C4` | Right | Central scalp | No (central scalp) | Yes |
| `T8` | Right | Right mid-temporal (directly superior to ear) | Yes (strictly near-ear) | Yes |
| `M2` | Right | Right mastoid (posterior-inferior peri-auricular) | Yes (peri-auricular; often bad/ref in MAESTRO) | Yes |
| `CP5` | Left | Inferior centro-parietal (~3–4 cm supero-posterior to ear) | Borderline proxy (lateral-temporal/centro-parietal) | Yes |
| `CP1` | Left | Superior centro-parietal | No (parietal scalp) | Yes |
| `CP2` | Right | Superior centro-parietal | No (parietal scalp) | Yes |
| `CP6` | Right | Inferior centro-parietal (~3–4 cm supero-posterior to ear) | Borderline proxy (lateral-temporal/centro-parietal) | Yes |
| `P7` | Left | Posterior-inferior lateral temporal/parietal | Borderline / No (lateral posterior scalp) | Yes |
| `P3` | Left | Parietal scalp | No (parietal scalp) | Yes |
| `Pz` | Midline | Parietal midline | No (parietal scalp) | Yes |
| `P4` | Right | Parietal scalp | No (parietal scalp) | Yes |
| `P8` | Right | Posterior-inferior lateral temporal/parietal | Borderline / No (lateral posterior scalp) | Yes |
| `POz` | Midline | Parieto-occipital midline | No (parietal/occipital) | Yes |
| `O1` | Left | Occipital scalp | No (occipital scalp) | Yes |
| `Oz` | Midline | Occipital midline | No (occipital scalp) | Yes |
| `O2` | Right | Occipital scalp | No (occipital scalp) | Yes |

### Target 6-Channel Peri-Auricular Positions (Absent in MAESTRO)

| Channel | Left/Right | Anatomical location | Near-ear eligibility | Available in MAESTRO |
| :--- | :--- | :--- | :--- | :--- |
| `FT7` | Left | Anterior-inferior fronto-temporal (anterior ear arc) | Yes (target C-shape) | **No** |
| `TP7` | Left | Posterior-inferior temporo-parietal (posterior ear arc) | Yes (target C-shape) | **No** |
| `FT8` | Right | Anterior-inferior fronto-temporal (anterior ear arc) | Yes (target C-shape) | **No** |
| `TP8` | Right | Posterior-inferior temporo-parietal (posterior ear arc) | Yes (target C-shape) | **No** |

---

## 3. Evaluation of 6-Channel and 8-Channel Configurations

### 3.1 Target 6-Channel Configuration (`FT7, T7, TP7, FT8, T8, TP8`)
Cannot be formed verbatim on MAESTRO because `FT7, TP7, FT8, TP8` are not recorded. Two closest retrospective 6-channel lateral-temporal proxies exist in MAESTRO:
1. **`temporal_6ch_fc_cp`**: `['FC5', 'T7', 'CP5', 'FC6', 'T8', 'CP6']`
   - Uses `T7/T8` plus the nearest 10-10 inferior fronto-central (`FC5/FC6`) and centro-parietal (`CP5/CP6`) neighbors.
   - Avoids `F7/F8` (lateral brow / EOG contamination) and `P7/P8` (posterior parietal), though `FC5/FC6` and `CP5/CP6` sit higher on the lateral scalp (~3–4 cm superior to the ear) than true `FT7/TP7/FT8/TP8`.
2. **`temporal_6ch_1020`**: `['F7', 'T7', 'P7', 'F8', 'T8', 'P8']`
   - Classic 10-20 lateral temporal-chain proxy.
   - Violates strict around-ear hardware constraints because `F7/F8` sit near the lateral temple/frontal region and `P7/P8` sit on posterior lateral parietal-temporal scalp. Useful only as a secondary literature comparison.

### 3.2 Core Strictly Peri-Auricular 4-Channel Subset
- **`peri_auricular_4ch`**: `['T7', 'M1', 'T8', 'M2']`
  - The only 4 channels in MAESTRO physically located directly around the ear/mastoid.
  - **Limitation**: In half the cohort (8/16 subjects), `M1` and/or `M2` are marked bad in `metadata/bad_channels.csv`. Using subset-only average referencing across 4 channels leaves only 3 effective degrees of freedom, and bad mastoid contact degrades signal quality further.

### 3.3 8-Channel Configuration Feasibility
- **Verdict**: **Not physically feasible** as a pure C-shaped peri-auricular montage in MAESTRO.
- There are only 4 strictly peri-auricular channels (`T7, M1, T8, M2`). Adding 4 more channels requires selecting from `FC5, FC6, CP5, CP6` (superior-lateral scalp) or `F7, F8, P7, P8` (frontal/parietal scalp).
- If an 8-channel upper-bound proxy is included for scaling comparison, **`temporal_8ch_ring_proxy`** = `['FC5', 'T7', 'CP5', 'M1', 'FC6', 'T8', 'CP6', 'M2']` must be explicitly reported as a **lateral-temporal + mastoid proxy**, not a physically realizable 8-channel on-ear C-shaped montage.

---

## 4. Retrospective MAESTRO Ablation vs. Physical Near-Ear Hardware

A retrospective channel-subset experiment on MAESTRO is **not equivalent** to a physical C-shaped near-ear EEG recording:

1. **Spatial geometry & inter-electrode distance**: Cap electrodes (`FC5/CP5`, `F7/P7`) have ~4–7 cm scalp spacing and sit higher over auditory cortex than behind-the-ear / cEEGrid / C-shaped electrodes (~1.5–3 cm inter-electrode spacing on hairless peri-auricular skin).
2. **Reference & noise coupling**: Cap EEG uses a scalp/mastoid reference with wet-gel low impedance across 32 sites. Physical near-ear hardware uses local ear-to-ear or ipsilateral mastoid referencing with different skin-electrode impedance, motion artifacts, and jaw/muscle EMG.
3. **Leakage risk in naive subsetting**: If channels are dropped *after* `filter_reference_eeg()`, MNE spherical-spline bad-channel interpolation and 32-channel mastoid/average referencing leak information from excluded central, frontal, and parietal electrodes into the remaining channels. **All subset experiments must slice raw `(T, 32)` EEG before filtering and referencing.**
