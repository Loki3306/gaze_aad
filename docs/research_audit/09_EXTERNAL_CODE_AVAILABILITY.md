# 09. External Code Availability

Verification performed on 2026-12-09 via `git ls-remote`, `git clone --depth 1`, and web/author-profile search.

| Architecture / Repo | Availability Classification | Local Path | Verified Commit SHA | License | Notes |
|---|---|---|---|---|---|
| **Official MAESTRO** (`ASPIRE-OSU/MAESTRO`) | **Successfully cloned and pinned** | `references/aad_research/official_maestro/repo/` | `9a3245c96c7cb95de08560f84b4769d199ad4f4d` | `CC-BY-NC-SA-4.0` | Complete Python training/eval codebase (`RESULTS.md` verified). |
| **GCANet** (`Mistborn666666/GCANet`) | **Notebook-only / Partially available** | `references/aad_research/gcanet/repo/` | `ebe8350b6c508a4f4a72ce154683019ae9e6643d` | None specified | `GCANet.ipynb` only; missing `EEGDataset` and DE/PSD preprocessing code. |
| **DBPNet** (`fchest/DBPNet`) | **Successfully cloned and pinned** | `references/aad_research/dbpnet/repo/` | `99a153fdbb8276f227ac6393529a24af9afc5dbc` | None specified | Complete code, but has full-dataset CSP leakage (`model.py:L295-296`). |
| **MEC-MSL** (`dddyuu/MEC-MSL`) | **Unavailable (`NO_VERIFIED_PUBLIC_CODE`)** | `references/aad_research/mecmsl/` | N/A | Unknown | `git ls-remote` returned `Repository not found`. |
| **GSANet** (`dalin6666/GSANet`) | **Unavailable (`NO_VERIFIED_PUBLIC_CODE`)** | `references/aad_research/gsanet/` | N/A | Unknown | `git ls-remote` returned `Repository not found`. |
| **XAGnet** (Pahuja et al., EMBC 2025) | **Paper-only (`NO_VERIFIED_PUBLIC_CODE`)** | `references/aad_research/xagnet/` | N/A | Unknown | No official public repo found (`DOI:10.1109/EMBC58623.2025.11252872`). |
| **TFDISNet** (He & Wang, BPEX 2025) | **Paper-only (`NO_VERIFIED_PUBLIC_CODE`)** | `references/aad_research/tfdisnet/` | N/A | Unknown | No official public repo found (`DOI:10.1088/2057-1976/ae09b2`). |
| **M-DBPNet** (Fan et al., Inf. Fusion 2025) | **Paper-only (`NO_VERIFIED_PUBLIC_CODE`)** | `references/aad_research/m_dbpnet/` | N/A | Unknown | No standalone repo under `github.com/fchest`. |
| **ICASSP 2026 Official** (`fchest/EEG-AAD`) | **Successfully cloned and pinned** | `references/aad_research/icassp_2026/fchest_EEG-AAD/` | `7df731503c381f98f1536ab2d1a93603a57d61ba` | None specified | Complete Task 1 & Task 2 `DARNet` baselines. |
| **ICASSP 2026 PeRCeiVe Lab** | **Successfully cloned and pinned** | `references/aad_research/icassp_2026/team_perceivelab/` | `aef7281b3f6982af0c8a453a405dcace622ac0c5` | `MIT` | Complete Gamma-band Riemannian + SGA code. |
| **ICASSP 2026 Team Euler** | **Successfully cloned and pinned** | `references/aad_research/icassp_2026/team_euler/` | `015303b364ad51a88eece70b5c8a3a621d5339fe` | None specified | Complete code, but has target-label CSP leakage. |
| **ICASSP 2026 Keyan786** | **Partially available (Inference-only)** | `references/aad_research/icassp_2026/team_keyan786/` | `65137d38a0eb6c84c834cb6d3dbd0571bc734d84` | None specified | Inference scripts + checkpoints only. |
| **ICASSP 2023/2024 (`exporl`)** | **Successfully cloned and pinned** | `references/aad_research/icassp_2023/exporl_2023/`, `exporl_2024/` | `8de4eb84`, `bd6b018f` | `GPL-3.0` | Complete challenge pipelines (copyleft license). |
