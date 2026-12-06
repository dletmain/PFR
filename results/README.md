# Per-draw results

`per_draw/` holds the per-draw accuracies behind the accuracy-based numbers of the manuscript (except those listed under "Not recomputed" below), `per_draw/by_class/` the per-draw per-class counts needed by the class-level statistics, and `aggregate/` two non-accuracy quantities. `../expected/` lists, for each table or figure, these numbers at full precision, with the p-values, the win and loss counts and the Holm decisions of the comparisons, and how each one is computed from these files; `../reproduce.py` recomputes them.

## Columns

Every file in `per_draw/` has the columns

`table,block,setting,encoder,method,variant,readout,seed,draw_set,draw,acc,bacc`

| Column | Meaning |
|---|---|
| `table` | file name without `.csv` |
| `block` | part of the file (see below) |
| `setting` | evaluation pool (see `../protocol/`) |
| `encoder` | frozen encoder that produced the features |
| `method` | what is applied to the features before the classifier (`none`, `PFR`, a variant of PFR, a competitor), or a method that includes its own classifier |
| `variant` | parameters that distinguish rows of the same method, as `key=value` pairs separated by `;` (empty for the default configuration) |
| `readout` | the classifier applied to the features (empty for methods that include their own classifier) |
| `seed` | seed (0, 1, 2) of PFR and of the variants that have one; empty otherwise |
| `draw_set`, `draw` | identify the draw within the pool; see `../protocol/episodes/` |
| `acc` | accuracy on the queries of the draw, a fraction in [0, 1] written with full precision |
| `bacc` | mean per-class accuracy (mean recall over the classes present among the queries); given only in `imbalance.csv` (Fig. 3, Table XV(c)), empty elsewhere |

`per_draw/by_class/main.csv` repeats the first ten columns and adds `class` (class label k = the k-th evaluation class of the pool in increasing official id, see `../protocol/splits/`), `n_query` and `n_correct`. For every row, the sum of `n_correct` over classes divided by the sum of `n_query` equals the `acc` of the matching row of `per_draw/main.csv`.

## Files

| File | Blocks | Rows | Content |
|---|---|---|---|
| `per_draw/main.csv` | `main` | 22,560 | `none` and `PFR` with the seven classifiers on `ntu120`, `ntu60` and `pkummd2` (both encoders), and with the five transductive classifiers for the official NTU RGB+D 60 checkpoint; draw sets `A` and `B`. Most blocks of `../expected/` read these rows |
| `per_draw/by_class/main.csv` | `main` | 67,200 | per-class counts of the PT-MAP and MAP rows of `main.csv` on `ntu120`, `ntu60` (NTU RGB+D 120 encoder) and `pkummd2` (Table XI(a), Fig. 4) |
| `per_draw/encoders.csv` | `main`, `part_c` | 28,800 | the retrained TCA-GCN and ST-GCN encoders: `none` and `PFR` with the seven classifiers (`main`); `PFR_v5` with PT-MAP and MAP (`part_c`) (Tables III(b), X) |
| `per_draw/official_protocol.csv` | `main` | 63 | official fixed-exemplar protocol, one draw per row (Tables IV(b), XV(b)) |
| `per_draw/transforms.csv` | `same_slot`, `best_input` | 23,040 | the label-free feature transforms under their published configuration (`same_slot`; Tables V, XIII(a)) and on the other inputs of Table XIII(b) (`best_input`) |
| `per_draw/classifier_side.csv` | `readout_side_baselines` | 4,080 | DSBR, PGFA and alpha-AM (two configurations) on `pkummd2`, and alpha-TIM (three configurations) in the four settings (Tables VII, XIV) |
| `per_draw/ablation.csv` | `part_a` to `part_e` | 41,040 | variants of PFR (Tables VIII, IX): `PFR_v7` (`part_a`), `PFR_v1` to `PFR_v4` (`part_b`), `PFR_v5` and `PFR_v6` (`part_c`), `PFR_v8` (`part_d`), `PFR_v9` (`part_e`) |
| `per_draw/imbalance.csv` | `ladder` | 6,000 | PT-MAP without and with PFR, and NN without PFR, at the six imbalance levels (columns `acc` and `bacc`; Fig. 3, Table XV(c)) |
| `per_draw/sensitivity.csv` | `grid` | 38,880 | PFR with PT-MAP at the other values of its hyperparameters (Table XVII(b)-(f)) |
| `per_draw/episodes.csv` | `main` | 67,200 | `none` and `PFR` with the seven classifiers on 600 episodes per setting and encoder (Table XV(a)) |
| `per_draw/splits_heldout.csv` | `class_splits`, `heldout_queries` | 20,160 | the three further class splits (Table XVI(a)); accuracy on the held-out rows of the held-out-query experiment (Table XVI(b)) |
| `per_draw/pool_size.csv` | `subpool` | 1,280 | PT-MAP without and with PFR on class-stratified sub-pools (Table XII(b)) |
| `aggregate/fig1a_base_spectrum.json` | | | covariance spectrum and effective rank of the base-class features of the three CTR-GCN encoders of Fig. 1(a) |
| `aggregate/pool_geometry.json` | | | the pool diagnostics of Table I at its three stages (`raw`, `intermediate`: the middle rows of Table I, `PFR`) |

## Names

Settings (pools) and encoders:

| `setting` | `encoder` | Encoder |
|---|---|---|
| `ntu120` | `ctrgcn_official_ntu120` | CTR-GCN checkpoint released by SkeletonX for NTU RGB+D 120 (NTU-120 in the manuscript) |
| `ntu60` | `ctrgcn_official_ntu120` | the same NTU RGB+D 120 checkpoint, evaluated on NTU RGB+D 60 (NTU-60) |
| `ntu60` | `ctrgcn_official_ntu60` | CTR-GCN checkpoint released by SkeletonX for NTU RGB+D 60 (NTU-60 with a double dagger) |
| `pkummd2` | `ctrgcn_official_pkummd2` | CTR-GCN checkpoint released by SkeletonX for PKU-MMD Part II (official, PKU off.) |
| `pkummd2` | `ctrgcn_pkummd2_base31` | CTR-GCN trained by us on the 31 base classes of PKU-MMD Part II (self-trained, PKU s.-t.) |
| `ntu120`, `ntu60` | `tcagcn_ntu120_base100`, `stgcn_ntu120_base100` | TCA-GCN and ST-GCN trained by us on the 100 base classes of NTU RGB+D 120 |
| `pkummd2` | `tcagcn_pkummd2_base31`, `stgcn_pkummd2_base31` | TCA-GCN and ST-GCN trained by us on the 31 base classes of PKU-MMD Part II |
| `ntu120_split1` to `ntu120_split3` | `ctrgcn_ntu120_split1` to `ctrgcn_ntu120_split3` | CTR-GCN trained by us on the training classes of Splits 1-3 |

The official checkpoints are those of the SkeletonX repository; the weights of the encoders we trained are released with v1.0.

Methods:

| `method` | Meaning |
|---|---|
| `none` | the encoder features without PFR (w/o in the manuscript) |
| `PFR` | PFR in its default configuration |
| `PFR_v1` to `PFR_v4` | the variants of the four rows of Table IX(a), in order (Table VIII(b) shows the first three) |
| `PFR_v5`, `PFR_v6` | the counterparts of the first and second rows of Tables VIII(c) and IX(b); `PFR_v5` is also the counterpart of Table X(b) |
| `PFR_v7` | the variant of the third row of Table VIII(a) and of Table IX(c), (d) |
| `PFR_v8` | the variant of Table IX(e), (f) |
| `PFR_v9` | the variant of Table IX(g) |
| `PFR_v10` | Frozen PFR of Table XVI(b): fitted on the pool without its held-out rows and applied to them |
| `EPNet`, `EASE`, `ReRep`, `noHub`, `BPA` | the label-free feature transforms of Tables V and XIII |
| `DSBR`, `PGFA`, `alpha-TIM`, `alpha-AM` | the methods of Table VII that modify the classifier (they include their own classifier, so `readout` is empty) |

Classifiers (`readout`): `PT-MAP`, `MAP`, `protoLP`, `TIM`, `LaplacianShot` (transductive), `NN`, `SimpleShot` (inductive).

Variants:

- `h1` to `h7`: the hyperparameters of PFR varied in Table XVII: `h1` and `h2` in panel (b) (the first and the second symbol of its row labels), `h5` in (c), `h6` in (d), `h7` in (e), `h3` and `h4` in (f) (the first and the second symbol of its panel heading). Each row of `sensitivity.csv` changes the values named in its `variant`; all other values are the default ones.
- `input=w`, `input=rw`: the inputs w and rw of Table XIII(b) (rows without `input=` have the raw input r); `output=relu`: a ReLU applied to the output of the competitor before the classifier. On the inputs w and rw, PT-MAP always receives the ReLU of the output of the competitor (its power transform needs non-negative values); for MAP with EPNet and ReRep on the input w, both versions were run, and the better one enters the comparison of Table XIII(b).
- `tau` (ReRep), `T` (noHub), `ot_reg` and `iters` (BPA): parameters of the competitors; ReRep uses the temperature selected on base-class episodes, as listed in the note of Table XIII.
- `alpha` and `loss_weights` (alpha-TIM): `alpha=a/b/c` gives the alpha values of the cross-entropy, marginal-entropy and conditional-entropy terms in the configuration format of the PADDLE code, of which the manuscript lists the last two; `loss_weights` are the three loss weights in the order of the manuscript.
- `preprocessing=l2`, `preprocessing=plc` (alpha-AM): the first and the second configuration of Section S5.

Draw sets:

| `draw_set` | Meaning |
|---|---|
| `A`, `B` | two independent sets of exemplar draws (one exemplar per class; all other pool rows are queries); 60 draws each on `ntu120` and `ntu60`, 120 on `pkummd2`; the same draws for every encoder of a pool |
| `class_split` | 120 exemplar draws on each further class split |
| `episodes` | 600 five-way one-shot episodes with 15 queries per class |
| `official` | the official one-shot exemplars, all pool rows as queries (one draw) |
| `imbalance_level0` to `imbalance_level5` | the imbalance levels of Fig. 3 (each level has its own sub-pool and draws) |
| `subpool_n1024`, `subpool_n2048`, `subpool_n4096` | 40 exemplar draws on class-stratified sub-pools of 1,024, 2,048 and 4,096 rows (Table XII(b)) |

## Blocks of `expected/` and the manuscript

| `expected/` file | Manuscript |
|---|---|
| `fig1.json` | Fig. 1(c) (Fig. 1(a): `aggregate/fig1a_base_spectrum.json`) |
| `table03.json` | Table III |
| `table04.json` | Table IV(b), and the numbers of Section IV-B on the official protocol |
| `table05.json` | Table V, and the numbers of Section IV-C on Table V |
| `table06.json` | Table VI |
| `table07.json` | Table VII |
| `fig3.json` | Fig. 3, and the gains of Section IV-D |
| `fig4.json` | Fig. 4, and the per-class gains of Section IV-D |
| `table08.json` | Table VIII |
| `table09.json` | Table IX, and the numbers of Section IV-E |
| `table10.json` | Table X |
| `table11.json` | Table XI(a)-(c) |
| `table12.json` | Table XII(b), and the pool-size sentence of Section IV-F |
| `table13.json` | Table XIII (with every candidate input of (b)), and the best-input sentence of Section IV-C |
| `table14.json` | Table XIV, and alpha-AM in Section S5 |
| `table15.json` | Table XV, and the ranges of Section IV-B and Section S6 |
| `table16.json` | Table XVI, and the splits and held-out sentences of Section IV-F |
| `table17.json` | Table XVII, and the numbers of Section IV-F on the hyperparameters |

Each block has a `description` and a `manuscript` entry; the `id` of a quantity names the panel, the column and the row of the table it belongs to (for example `(a) NTU-120 | PT-MAP | PFR - w/o`).

## How the statistics are computed

- A comparison pairs two methods on the same draws. Rows with a seed (PFR and the variants that have one) are first averaged over seeds 0-2, draw by draw (in increasing seed order); then the per-draw difference is taken in percentage points.
- Draw sets `A` and `B` are pooled into one sample (K = 120 on `ntu120` and `ntu60`, K = 240 for each `pkummd2` encoder).
- PKU-MMD II average (PKU avg.): the two `pkummd2` encoders share their draws, so their per-draw values are averaged draw by draw (K = 240): the per-draw differences (`average_differences_over`) or the per-draw accuracies of each side (`average_over` in a selection), as stated in each quantity.
- Mean difference with the two-sided 95% Student-t interval (K - 1 degrees of freedom; the printed `h` is half its width) and the two-sided paired t-test; mean accuracies are given with the 95% t-interval of the per-draw values.
- Holm's step-down correction is applied within each family listed in the block (`families`; the families are those of Section S3 of the manuscript, and a comparison tested singly is a family of one). A comparison is significant when its adjusted p-value is below 0.05, and its direction is the sign of the mean; in the tables, a bold entry is significant, positive or negative. No adjusted p-value in this kit equals 0.05.
- Wins and losses count the draws with a difference above and below zero.
- Ranges quoted in the text (for example "by 1.1% to 7.7%") are the minimum and maximum of the listed per-cell means.
- Bootstrap intervals over classes (Table XI(a)) resample the classes with replacement, using the per-class counts of `per_draw/by_class/main.csv`.

## Not recomputed

- Accuracies quoted from other papers: Table IV(a).
- Not part of this release: the third rows of Tables VIII(c) and IX(b) (and the sentence of Section IV-E on them), the variant of Section S7 that fits PFR without the exemplars, and the run times and memory of Table XII(a) and Section IV-F.
- Not accuracies: Table I (values in `aggregate/pool_geometry.json`), Fig. 1(a) (`aggregate/fig1a_base_spectrum.json`), Fig. 1(b), Table XI(d), the counts in the text of Section S3, and the coefficients of variation of Fig. 3 and Table XV(c) (the realised value of each level is in `../protocol/episodes/imbalance_<setting>.json`).
