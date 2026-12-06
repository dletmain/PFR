# Evaluation protocol

This folder defines the evaluation pools, the class splits and the draws used in the manuscript. It contains no skeleton data, no features and no sample names: you rebuild the pools from your own copy of the datasets, and `build_index.py` checks the result against `sha256_manifest.json`. Every per-draw result under `results/` refers to pool rows by their 0-based row number in the order defined here.

| Path | Content |
|---|---|
| `splits/*.json` | Class splits with official class ids and names: `ntu120` (100 base and 20 novel classes), `ntu60` (10 evaluation classes), `pkummd2` (31 base and 10 novel classes), `ntu120_split1` to `ntu120_split3` (training and evaluation classes of Splits 1-3 of NTU RGB+D 120, Table II(a) of the manuscript) |
| `sha256_manifest.json` | For every pool: number of rows, rows per class, and the SHA-256 of the sample names in row order (one name per line, each followed by a newline, UTF-8) |
| `build_index.py` | Rebuilds every pool from the original data, writes the sample lists to a directory outside this repository and checks them against the manifest (Python standard library and numpy only) |
| `episodes/*.json` | The draws: support rows of every draw, and query rows where the query set is not the whole pool |

## Pools

Within a pool, class label k is the k-th evaluation class in increasing official id (see `splits/`).

| Pool | Dataset | Classes | Rows | Row order | Encoders evaluated on it |
|---|---|---|---|---|---|
| `ntu120` | NTU RGB+D 120 | 20 novel | 18,924 | sorted by sample name | `ctrgcn_official_ntu120`, `tcagcn_ntu120_base100`, `stgcn_ntu120_base100` |
| `ntu60` | NTU RGB+D 60 (setups S001-S017) | 10 | 9,388 | order of the files in the official archive | `ctrgcn_official_ntu120`, `ctrgcn_official_ntu60`, `tcagcn_ntu120_base100`, `stgcn_ntu120_base100` |
| `pkummd2` | PKU-MMD Part II | 10 novel | 1,698 | order of the evaluation split in the SkeletonX one-shot file | `ctrgcn_official_pkummd2`, `ctrgcn_pkummd2_base31`, `tcagcn_pkummd2_base31`, `stgcn_pkummd2_base31` |
| `ntu120_split1` | NTU RGB+D 120 | 20 | 18,986 | order of the files in the official archives | `ctrgcn_ntu120_split1` |
| `ntu120_split2` | NTU RGB+D 120 | 19 | 18,109 | as above | `ctrgcn_ntu120_split2` |
| `ntu120_split3` | NTU RGB+D 120 | 19 | 18,053 | as above | `ctrgcn_ntu120_split3` |

Membership:

- `ntu120` and `ntu60`: all samples of the evaluation classes, without the one-shot exemplars of those classes and without the samples on the official list of samples with missing skeletons.
- `pkummd2`: the evaluation split of the SkeletonX PKU-MMD Part II one-shot benchmark (the 10 novel classes without their one-shot exemplars).
- `ntu120_split1` to `ntu120_split3`: all samples of the evaluation classes whose skeleton file holds at least one usable body (at least one non-zero joint coordinate among the first two bodies in order of appearance). Samples on the missing-skeleton list are kept when their file passes this test; `build_index.py` parses those files (pass `--parse-all` to parse every candidate file).

The one-shot exemplars of the official protocol are not in the pools.

## Data you need

1. NTU RGB+D 120 skeletons: the two official archives `nturgbd_skeletons_s001_to_s017.zip` and `nturgbd_skeletons_s018_to_s032.zip`, available on request from the ROSE Lab at the Nanyang Technological University, Singapore. Keep them as archives: the row order of `ntu60` and of the class splits is the order in which the archives store the files.
2. The official list of samples with missing skeletons, `NTU_RGBD120_samples_with_missing_skeletons.txt` (NTU RGB+D repository, https://github.com/shahroudy/NTURGB-D).
3. The 20 one-shot exemplars of NTU RGB+D 120: the exemplar table `one-shot_anchor_info.csv` that `data/ntu120/seq_transformation_1Shot.py` of the SkeletonX repository (https://github.com/zzysteve/SkeletonX) writes when it is run (the exemplars are fixed in that script), or a text file with one exemplar sample name per line. The `ntu60` pool uses the exemplars of its 10 classes.
4. PKU-MMD Part II skeletons and labels from the PKU-MMD authors, converted with the data preparation scripts of the SkeletonX repository (in `data/PKUMMDv2`: `raw_data_output.py`, `transform_to_current_format.py`, `seq_transformation.py`, `seq_transformation_1Shot.py`) into `PKUMMDv2_1Shot.npz`. `build_index.py` reads only its stored evaluation names and labels. We ran these scripts with three changes for recent NumPy: the removed aliases replaced (`np.int`, `np.string_`), and in `transform_to_current_format.py` the `np.delete` call on the ragged list of skeletons, which recent NumPy rejects, replaced by `list(...)` with a check that the list of samples to delete is empty (it was empty in our run).

## Rebuilding the pools

```bash
python protocol/build_index.py \
    --ntu-archives nturgbd_skeletons_s001_to_s017.zip nturgbd_skeletons_s018_to_s032.zip \
    --ntu-missing NTU_RGBD120_samples_with_missing_skeletons.txt \
    --ntu-exemplars one-shot_anchor_info.csv \
    --pkummd2-npz PKUMMDv2_1Shot.npz \
    --out <a directory outside this repository>
```

The script writes one file per pool (`<pool>.txt`, one sample name per line in row order), prints PASS or FAIL for each pool and exits with status 0 only if every pool matches the manifest. Use `--pools` to rebuild only some pools (for example `--pools pkummd2`). It never writes inside this repository.

## Draws

All draws refer to pool rows by their 0-based row number in the order defined above.

| File | Draws | Used by |
|---|---|---|
| `episodes/ntu120.json`, `episodes/ntu60.json`, `episodes/pkummd2.json` | draw sets `A` and `B`: one support row per class, listed in class order; the queries are all other rows of the pool. 60 draws per set on `ntu120` and `ntu60`, 120 on `pkummd2`; the same draws serve every encoder evaluated on the pool | most tables and figures |
| `episodes/ntu120_split1.json` to `episodes/ntu120_split3.json` | draw set `class_split`: 120 draws of the same kind on each of Splits 1-3 | Table XVI(a) |
| `episodes/imbalance_pkummd2.json`, `episodes/imbalance_ntu60.json`, `episodes/imbalance_ntu120.json` | six class-imbalance levels: the rows of the nested sub-pool, its rows per class and realised coefficient of variation, and the draws of the level (support rows as pool rows in class order; the queries are the other rows of the sub-pool). The `pkummd2` levels serve both of its encoders | Fig. 3 and Table XV(c) (draw sets `imbalance_level0` to `imbalance_level5`) |
| `episodes/episodes_<setting>_<encoder>.json` | 600 five-way one-shot episodes with 15 queries per class (classes, support rows and query rows of each episode); the two `pkummd2` encoders have different episode lists | Table XV(a) (draw set `episodes`) |
| `episodes/heldout_rows_<setting>_<encoder>.json` | the held-out rows (one fifth of each class, at least one row) of the held-out-query experiment, which uses draw sets `A` and `B`; each encoder of a setting has its own held-out rows | Table XVI(b) |

Each file also states the random generator (NumPy `default_rng` and its seeds) that produced the lists; the lists themselves are the definition used in the experiments.

The official fixed-exemplar protocol (Tables IV(b) and XV(b), draw set `official`, one draw) uses the official one-shot exemplars as the support set, one per class in class order (the 20 NTU RGB+D 120 exemplars, the 10 of them for NTU RGB+D 60, and the 10 exemplars stored in the SkeletonX PKU-MMD Part II one-shot file); these samples are not in the pools, so no row numbers are given, and every pool row is a query.

The class-stratified sub-pools of Table XII(b) (draw sets `subpool_n1024`, `subpool_n2048` and `subpool_n4096`, 40 draws each) are not listed in this release; their per-draw accuracies are in `results/per_draw/pool_size.csv`.
