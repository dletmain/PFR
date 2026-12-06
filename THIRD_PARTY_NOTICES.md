# Third-party code

The feature extraction of this release (`encoders/`) builds on the repositories below. The repository called at run time is pinned to the commit used for the manuscript in `upstream/LOCK.json`; `python upstream/fetch.py` clones it into a directory outside this repository (default `~/.cache/pfr/upstream`, or `$PFR_UPSTREAM`). Its files are never modified and none of its code is copied into this repository.

| Repository | URL | Commit | Licence (file in the repository) | How it is used here |
|---|---|---|---|---|
| SkeletonX | https://github.com/zzysteve/SkeletonX | 958e3741ee6788775cc72df2a93d592b16755c8f | CC BY-NC 4.0 (`LICENSE`) | Run at run time from the pinned checkout, never copied: the TCA-GCN and ST-GCN backbones and the CTR-GCN backbone of SkeletonX (`model/`), the ST-Decouple wrapper (`model/stdecouple.py`), the evaluation feeders (`feeders/feeder_ntu.py`, `feeders/feeder_pkummd.py`), `utils/data_utils.py` and the one-shot configuration files (`config/*/one_shot/st_decouple.yaml`) (feature extraction, `encoders/skeletonx.py`). The data preparation scripts (`data/ntu120/`, `data/PKUMMDv2/`) are run by the user. The official one-shot CTR-GCN checkpoints are downloaded from the links in the SkeletonX README and are not redistributed. |

## Ported code

| Repository | URL | Licence (file in the repository) | How it is used here |
|---|---|---|---|
| CTR-GCN | https://github.com/Uason-Chen/CTR-GCN | CC BY-NC 4.0 (`LICENSE`) | Ported into `encoders/ctrgcn.py` (the CTR-GCN network and the NTU RGB+D joint graph); the file header names the original work, its authors and licence and lists the changes. Not called at run time. |
