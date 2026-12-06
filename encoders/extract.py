"""Write the feature files of one encoder (names and format: see encoders/__init__.py).

Usage (from the repository root)::

    # our CTR-GCN encoders
    python -m encoders.extract --encoder ctrgcn_pkummd2_base31 --weights <weights dir>/ctrgcn_pkummd2_base31.pt \\
        --pkummd2 <PKUMMDv2_1Shot.npz> --out <feature dir>
    python -m encoders.extract --encoder ctrgcn_ntu120_split1 --weights <weights dir>/ctrgcn_ntu120_split1.pt \\
        --ntu <NTU cache .npz, or the two archives> --out <feature dir>
    # TCA-GCN, ST-GCN and the official CTR-GCN checkpoints, through SkeletonX
    python -m encoders.extract --encoder tcagcn_ntu120_base100 --weights <weights dir>/tcagcn_ntu120_base100.pt \\
        --skeletonx-data <NTU120_1Shot.npz> --pool-lists <output dir of protocol/build_index.py> --out <feature dir>
    python -m encoders.extract --encoder ctrgcn_official_pkummd2 --weights <ctrgcn_w-ours_pkummdv2.pt> \\
        --skeletonx-data <PKUMMDv2_1Shot.npz> --out <feature dir>

Data:

* ``--pkummd2``/``--skeletonx-data``: the one-shot files written by the SkeletonX data preparation scripts
  (``NTU120_1Shot.npz``, ``PKUMMDv2_1Shot.npz``). The NTU RGB+D 60 checkpoint (``ctrgcn_official_ntu60``) is run on
  the NTU RGB+D 60 part of ``NTU120_1Shot.npz`` (actions A1-A60).
* ``--ntu``: a cache written by ``python -m encoders.data ntu-cache``, or the two official archives.
* ``--pool-lists``: the sample lists written by ``protocol/build_index.py``; needed for the ``ntu60`` setting,
  whose row order is the order of the files in the official archive. The other pools are ordered without it
  (``ntu120``: by sample name; ``pkummd2``: as stored; class splits: as stored in the archives).

Every pool is checked against ``protocol/sha256_manifest.json`` (rows, rows per class and the SHA-256 of the
sample names in row order) before its feature file is written; ``--protocol`` gives the ``protocol/`` directory of
release v0.1 if it is not next to ``encoders/``.
"""
import argparse
import hashlib
import json
import multiprocessing
import os

import numpy as np

from . import ENCODERS, OFFICIAL_SETTINGS, PROTOCOL, evaluation_classes, protocol_path, training_classes, use_protocol
from .data import NTUSkeletons, OneShotFile, SkeletonDataset, loader_context, resampled_rows
from . import skeletonx

BATCH_OURS = 128                 # batch size of the CTR-GCN feature passes
WORKERS = 8 if "fork" in multiprocessing.get_all_start_methods() else 0   # data loader workers are forked


# ---------------------------------------------------------------- pools and checks
def manifest():
    with open(protocol_path("sha256_manifest.json"), encoding="utf-8") as f:
        return json.load(f)["pools"]


def check_pool(setting, names, labels, n_classes):
    """Compare a pool with protocol/sha256_manifest.json; raise if it differs."""
    want = manifest()[setting]
    text = "".join(n + "\n" for n in names)
    got = {"rows": len(names), "classes": int(n_classes),
           "class_counts": np.bincount(np.asarray(labels), minlength=n_classes).tolist(),
           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    diff = [k for k in got if got[k] != want[k]]
    if diff:
        raise SystemExit(f"pool {setting} differs from protocol/sha256_manifest.json in: {', '.join(diff)}")


def read_pool_list(pool_lists, setting):
    if not pool_lists:
        raise SystemExit(f"the {setting} pool needs --pool-lists (the output directory of protocol/build_index.py)")
    with open(os.path.join(pool_lists, setting + ".txt"), encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def save(out_dir, name, **arrays):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    np.savez(path, **arrays)
    return path


# ---------------------------------------------------------------- our CTR-GCN encoders
def ctrgcn_features(model, dataset, device, workers=WORKERS, batch_size=BATCH_OURS):
    """(N, 256) float32 output of CTRGCN.features() in dataset order."""
    import torch
    dl = torch.utils.data.DataLoader(dataset, batch_size, num_workers=workers,
                                     **loader_context(workers))
    zs = []
    with torch.no_grad():
        for x, _y in dl:
            zs.append(model.features(x.to(device)).cpu())
    return torch.cat(zs).numpy()


def load_ctrgcn(spec, weights, device):
    import torch
    from .ctrgcn import build_ctrgcn
    model = build_ctrgcn(spec["num_class"]).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location=device))
    return model


def extract_ours(name, spec, args, log):
    model = load_ctrgcn(spec, args.weights, args.device)
    out = []
    if spec["data"] == "pkummd2":
        if not args.pkummd2:
            raise SystemExit(f"{name} needs --pkummd2")
        f = OneShotFile(args.pkummd2)
        labels = {s: f.labels(s) for s in f.SPLITS}
        classes = sorted(set(labels["eval"].tolist()))
        if len(set(labels["aux"].tolist())) != spec["num_class"] or set(classes) & set(labels["aux"].tolist()):
            raise SystemExit("the aux split must hold the 31 base classes and no evaluation class")
        names = f.names("eval")
        y = np.searchsorted(np.array(classes), labels["eval"])
        check_pool("pkummd2", names, y, len(classes))
        z = {}
        for split in ("eval", "anchor", "aux"):
            x = resampled_rows(f.x(split))
            ds = SkeletonDataset(x, np.arange(len(x)), np.zeros(len(x), np.int64))
            z[split] = ctrgcn_features(model, ds, args.device, args.workers)
            log(f"{name}: {split} {z[split].shape}")
        ex = np.array([int(np.flatnonzero(labels["anchor"] == c)[0]) for c in classes])
        if len(set(labels["anchor"].tolist())) != len(labels["anchor"]) or len(ex) != len(classes):
            raise SystemExit("the anchor split must hold one exemplar per evaluation class")
        out.append(save(args.out, f"pool_pkummd2_{name}.npz", z=z["eval"], y=y.astype(np.int64)))
        out.append(save(args.out, f"exemplars_pkummd2_{name}.npz", z=z["anchor"][ex]))
        out.append(save(args.out, f"base_{name}.npz", z=z["aux"], y=labels["aux"].astype(np.int64)))
        return out
    if not args.ntu:
        raise SystemExit(f"{name} needs --ntu")
    setting = spec["settings"][0]
    train_ids, eval_ids = training_classes(spec["training_split"]), evaluation_classes(setting)
    if len(train_ids) != spec["num_class"] or set(train_ids) & set(eval_ids):
        raise SystemExit(f"class lists of {setting} do not fit {name}")
    ntu = NTUSkeletons.load(args.ntu, actions=train_ids + eval_ids, workers=args.workers)
    rows, y = ntu.rows_of(eval_ids)
    check_pool(setting, [ntu.names[r] for r in rows], y, len(eval_ids))
    z_pool = ctrgcn_features(model, SkeletonDataset(ntu, rows, y), args.device, args.workers)
    log(f"{name}: pool {z_pool.shape}")
    out.append(save(args.out, f"pool_{setting}_{name}.npz", z=z_pool, y=y.astype(np.int64)))
    rows_b, y_b = ntu.rows_of(train_ids)
    z_base = ctrgcn_features(model, SkeletonDataset(ntu, rows_b, y_b), args.device, args.workers)
    log(f"{name}: base {z_base.shape}")
    out.append(save(args.out, f"base_{name}.npz", z=z_base, y=(ntu.actions[rows_b] - 1).astype(np.int64)))
    return out


# ---------------------------------------------------------------- SkeletonX-family encoders
def extract_skeletonx(name, spec, args, log):
    if not args.skeletonx_data:
        raise SystemExit(f"{name} needs --skeletonx-data")
    cfg, model = skeletonx.load_encoder(spec, args.weights, args.device)
    f = OneShotFile(args.skeletonx_data)
    labels = {s: f.labels(s) for s in f.SPLITS}
    names_eval = f.names("eval")
    nturgbd = spec["data"] in ("ntu120", "ntu60")
    if spec["data"] == "ntu60":
        # NTU RGB+D 60 part of the NTU RGB+D 120 one-shot file: evaluation rows in the order of the ntu60 pool,
        # its 10 exemplars, and the base-class rows of actions A1-A60
        pos = {n: i for i, n in enumerate(names_eval)}
        order = {"eval": np.array([pos[n] for n in read_pool_list(args.pool_lists, "ntu60")]),
                 "anchor": np.flatnonzero(np.isin(labels["anchor"] + 1, evaluation_classes("ntu60"))),
                 "aux": np.flatnonzero(labels["aux"] + 1 <= 60)}
    else:
        order = {s: np.arange(len(labels[s])) for s in f.SPLITS}
    z = {}
    for split in ("eval", "anchor", "aux"):
        rows, batch = order[split], skeletonx.BATCH
        if split == "anchor" and spec.get("exemplar_batch"):
            batch = spec["exemplar_batch"]          # see encoders/__init__.py; the filler rows are discarded
            rows = np.concatenate([rows, np.repeat(rows[:1], batch - len(rows))])
        feeder = skeletonx.eval_feeder(cfg, f.x(split), labels[split], rows, split)
        z[split] = skeletonx.features(model, feeder, args.device, batch_size=batch, workers=args.workers)[:len(order[split])]
        log(f"{name}: {split} {z[split].shape}")
    row_of = {n: i for i, n in enumerate(names_eval[r] for r in order["eval"])}
    out = []
    for setting in spec["settings"]:
        if nturgbd:
            ids = evaluation_classes(setting)
            if setting == "ntu120":
                names = sorted(names_eval)
            else:
                names = read_pool_list(args.pool_lists, setting)
            missing = [n for n in names if n not in row_of]
            if missing:
                raise SystemExit(f"{setting}: {len(missing)} pool samples are not in the evaluation split of the data file")
            sel = np.array([row_of[n] for n in names])
            act = labels["eval"][order["eval"][sel]] + 1
            if not set(act.tolist()) <= set(ids):
                raise SystemExit(f"{setting}: pool rows outside the evaluation classes")
            y = np.searchsorted(np.array(ids), act)
            anchor_act = labels["anchor"][order["anchor"]] + 1
        else:
            ids = sorted(set(labels["eval"].tolist()))
            names = [names_eval[r] for r in order["eval"]]
            sel = np.arange(len(names))
            y = np.searchsorted(np.array(ids), labels["eval"][order["eval"]])
            anchor_act = labels["anchor"][order["anchor"]]
        check_pool(setting, names, y, len(ids))
        out.append(save(args.out, f"pool_{setting}_{name}.npz", z=z["eval"][sel], y=y.astype(np.int64)))
        if setting in OFFICIAL_SETTINGS:
            ex = [np.flatnonzero(anchor_act == c) for c in ids]
            if any(len(e) != 1 for e in ex):
                raise SystemExit(f"{setting}: the anchor split must hold one exemplar per evaluation class")
            out.append(save(args.out, f"exemplars_{setting}_{name}.npz", z=z["anchor"][np.array([e[0] for e in ex])]))
    out.append(save(args.out, f"base_{name}.npz", z=z["aux"], y=labels["aux"][order["aux"]].astype(np.int64)))
    return out


def main():
    ap = argparse.ArgumentParser(description="Write the feature files of one encoder.")
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--weights", required=True, help="weights of the encoder (state_dict)")
    ap.add_argument("--out", required=True, help="directory for the feature files")
    ap.add_argument("--pkummd2", help="PKUMMDv2_1Shot.npz (SkeletonX data preparation)")
    ap.add_argument("--ntu", nargs="+", help="NTU RGB+D cache (.npz) or the two official archives")
    ap.add_argument("--skeletonx-data", help="SkeletonX one-shot file (NTU120_1Shot.npz or PKUMMDv2_1Shot.npz)")
    ap.add_argument("--pool-lists", help="output directory of protocol/build_index.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=WORKERS, help=f"data loader workers (default: {WORKERS})")
    ap.add_argument("--protocol", default=PROTOCOL, help="protocol directory of release v0.1 (default: protocol/)")
    args = ap.parse_args()
    use_protocol(args.protocol)
    spec = ENCODERS[args.encoder]
    run = extract_ours if spec["family"] == "ours" else extract_skeletonx
    for path in run(args.encoder, spec, args, print):
        print("wrote", path)


if __name__ == "__main__":
    main()
