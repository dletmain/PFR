<div align="center">

# Pool-Level Feature Rectification for Transductive One-Shot Skeleton-Based Action Recognition

[![Release](https://img.shields.io/badge/Release-v0.1-2ea44f?style=flat-square&logo=github)](#release-plan)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](requirements-features.txt)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-6e7781?style=flat-square&logo=creativecommons&logoColor=white)](LICENSE)

[**Overview**](#overview) · [**Release Plan**](#release-plan) · [**Structure**](#structure) · [**Quick Start**](#quick-start) · [**Feature Extraction**](#feature-extraction) · [**Datasets**](#datasets) · [**License**](#license)

</div>

---

<a id="overview"></a>

## 📖 Overview

Official repository for **"Pool-Level Feature Rectification for Transductive One-Shot Skeleton-Based Action Recognition"**.

**Release v0.1** provides the evaluation protocol, encoder feature extraction, per-draw results, and statistical reproduction scripts. The remaining code will be released in **Release v1.0**.

<a id="release-plan"></a>

## 🚀 Release Plan

- [x] Evaluation protocol, class splits, and SHA-256 pool manifests ([`protocol/`](protocol/README.md))
- [x] Per-draw results and statistical reproduction suite ([`results/`](results/README.md), [`stats/`](stats/stats.py), [`expected/`](expected/), [`reproduce.py`](reproduce.py))
- [x] Feature extraction pipeline for the encoders ([`encoders/`](encoders/__init__.py), [`upstream/`](upstream/fetch.py))
- [ ] Remaining code (to be released in future updates)

<a id="structure"></a>

## 🗂️ Structure

```text
.
├── protocol/                  # Class splits, draw indices & SHA-256 pool manifests
├── encoders/                  # 256-D skeleton feature extraction
├── upstream/                  # Pinned third-party checkout utility (SkeletonX)
├── results/                   # Per-draw accuracies (CSV) & aggregate diagnostics (JSON)
├── stats/                     # Paired t-test, 95% t-interval & Holm correction
├── expected/                  # Reference values for automatic verification
├── reproduce.py               # One-command statistical reproduction script
├── requirements.txt           # CPU dependencies for statistical reproduction
├── requirements-features.txt  # GPU dependencies for feature extraction
├── THIRD_PARTY_NOTICES.md     # Third-party commits and license notices
└── LICENSE                    # CC BY-NC 4.0 license
```

Detailed file descriptions and schemas are provided in [`protocol/README.md`](protocol/README.md) and [`results/README.md`](results/README.md).

<a id="quick-start"></a>

## ⚡ Quick Start (Reproducing the Statistics)

Recomputing the manuscript statistics requires only `numpy>=1.24` and `scipy>=1.13` (CPU-only, no dataset download needed):

```bash
pip install -r requirements.txt
python stats/test_stats.py
python reproduce.py
```

[`reproduce.py`](reproduce.py) verifies all blocks against [`expected/`](expected/) and exits with status `0` when every number matches.

<a id="feature-extraction"></a>

## 🔬 Feature Extraction

Download the official one-shot CTR-GCN checkpoints from [SkeletonX](https://github.com/zzysteve/SkeletonX):

| Setting | Encoder | Checkpoint | SHA-256 |
| :--- | :--- | :--- | :--- |
| `ntu120`, `ntu60` | `ctrgcn_official_ntu120` | `ctrgcn_w-ours_ntu120.pt` | `02fb31521e3555367cf38734c9a34f3f5bdd55ea7d66e75d250c6d78e9c79dec` |
| `ntu60` | `ctrgcn_official_ntu60` | `ctrgcn_w-ours_ntu.pt` | `31eaa3b96b9438f540d63da91c945a514a02518fa484d5c6e05cd0fe8c38290e` |
| `pkummd2` | `ctrgcn_official_pkummd2` | `ctrgcn_w-ours_pkummdv2.pt` | `528387049e34aa930ca148efb2b7b092d8bf8543b95c1d52aadc0a5eb0390717` |

```bash
pip install -r requirements.txt -r requirements-features.txt
python upstream/fetch.py --only SkeletonX

F=<feature dir>   # outside this repository; <pool lists> is from protocol/build_index.py
python -m encoders.extract --encoder ctrgcn_official_ntu120  --weights ctrgcn_w-ours_ntu120.pt  --skeletonx-data NTU120_1Shot.npz  --pool-lists <pool lists> --out $F
python -m encoders.extract --encoder ctrgcn_official_ntu60   --weights ctrgcn_w-ours_ntu.pt     --skeletonx-data NTU120_1Shot.npz  --pool-lists <pool lists> --out $F
python -m encoders.extract --encoder ctrgcn_official_pkummd2 --weights ctrgcn_w-ours_pkummdv2.pt --skeletonx-data PKUMMDv2_1Shot.npz --out $F
```

See [`protocol/README.md`](protocol/README.md) and [`encoders/extract.py`](encoders/extract.py) for dataset preparation and command options.

<a id="datasets"></a>

## 📚 Datasets

No skeleton data or per-sample features are distributed with this repository. Obtain the datasets from their providers and use [`protocol/`](protocol/README.md) to rebuild the evaluation pools.

- **NTU RGB+D 60 and NTU RGB+D 120:** (Portions of) the research in this paper used the NTU RGB+D and NTU RGB+D 120 Action Recognition Datasets made available by the ROSE Lab at the Nanyang Technological University, Singapore. Please cite Shahroudy *et al.*, CVPR 2016, and Liu *et al.*, IEEE TPAMI 2020.
- **PKU-MMD:** Please cite Liu *et al.*, arXiv:1703.07475, and Liu *et al.*, ACM TOMM 2020.

<a id="license"></a>

## ⚖️ License

Copyright (c) 2026 the authors. Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License ([`LICENSE`](LICENSE)). Third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
