#!/usr/bin/env python3
"""List the samples of every evaluation pool from your own copy of the datasets and check them against sha256_manifest.json.

Every per-draw result in results/ refers to pool rows by their 0-based row number.  This script rebuilds the row order of
each pool from the original data, writes one text file per pool (one sample name per line, in row order) to a directory
that you choose outside this repository, and compares the number of rows, the number of rows per class and the SHA-256
of the list with sha256_manifest.json.

Inputs (none of them is distributed with this repository; see protocol/README.md for where to obtain them):

* ``--ntu-archives``: the two official NTU RGB+D 120 skeleton archives, in this order: setups S001-S017, then
  S018-S032.  They are read directly; do not extract them (the pools of ntu60 and ntu120_split1-3 follow the order in
  which the files are stored in the archives).
* ``--ntu-missing``: the official list of NTU RGB+D 120 samples with missing skeletons (one sample name per line;
  lines that are not sample names are ignored).
* ``--ntu-exemplars``: the 20 one-shot exemplars of the NTU RGB+D 120 one-shot protocol, either as the exemplar table
  ``one-shot_anchor_info.csv`` written by ``data/ntu120/seq_transformation_1Shot.py`` of the SkeletonX repository (CSV
  with columns camera, performer, setup, replication and a 0-based label) or as a text file with one sample name per line.
* ``--pkummd2-npz``: the PKU-MMD Part II one-shot file produced by the SkeletonX data preparation scripts; only its
  stored evaluation names and labels are read.

Usage::

    python protocol/build_index.py --ntu-archives <s001-s017 archive> <s018-s032 archive> \\
        --ntu-missing <missing-skeleton list> --ntu-exemplars <exemplar table> \\
        --pkummd2-npz <PKU-MMD one-shot file> --out <directory outside this repository>
    python protocol/build_index.py --pkummd2-npz <file> --out <dir> --pools pkummd2

The script uses only the Python standard library and numpy, never writes inside this repository, and exits with
status 0 only if every requested pool matches the manifest.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
NTU_NAME = re.compile(r"^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})$")
NTU_POOLS = ("ntu120", "ntu60", "ntu120_split1", "ntu120_split2", "ntu120_split3")
ALL_POOLS = NTU_POOLS + ("pkummd2",)


def load_json(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


def action(name):
    return int(NTU_NAME.match(name).group(5))


def archive_names(path):
    """Sample names of the .skeleton files in the order in which the archive stores them."""
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if m.endswith(".skeleton")]
    names = [m.rsplit("/", 1)[-1][:-len(".skeleton")] for m in members]
    bad = [n for n in names if not NTU_NAME.match(n)]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} file names do not look like NTU RGB+D sample names")
    return names, members


def read_skeleton(text, max_bodies=2, num_joints=25):
    """Parse one .skeleton file; return None if it holds no usable body (the rule used to build the pools)."""
    lines = text.split("\n")
    p = 0

    def nxt():
        nonlocal p
        while p < len(lines) and not lines[p].strip():
            p += 1
        p += 1
        return lines[p - 1].strip()

    try:
        n_frames = int(nxt())
    except (ValueError, IndexError):
        return None
    bodies = {}
    for t in range(n_frames):
        try:
            nb = int(nxt())
        except (ValueError, IndexError):
            break
        for _ in range(nb):
            body_id = nxt().split()[0]
            v = int(nxt())
            joints = np.zeros((num_joints, 3), dtype=np.float32)
            for j in range(v):
                vals = nxt().split()
                if j < num_joints:
                    joints[j] = [float(vals[0]), float(vals[1]), float(vals[2])]
            bodies.setdefault(body_id, {})[t] = joints
    if not bodies:
        return None
    order = sorted(bodies, key=lambda b: min(bodies[b]))[:max_bodies]
    kp = np.zeros((len(order), n_frames, num_joints, 3), dtype=np.float32)
    for m, bid in enumerate(order):
        for t, joints in bodies[bid].items():
            kp[m, t] = joints
    if not np.abs(kp).sum() > 0:
        return None
    return kp


def usable(members, name):
    path, member = members[name]
    with zipfile.ZipFile(path) as zf, zf.open(member) as f:
        text = io.TextIOWrapper(f, encoding="utf-8", errors="ignore").read()
    return read_skeleton(text) is not None


def read_exemplars(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    first = text.lstrip().split("\n", 1)[0]
    if "," in first and "camera" in first:
        rows = csv.DictReader(io.StringIO(text))
        names = ["S%03dC%03dP%03dR%03dA%03d" % (int(r["setup"]), int(r["camera"]), int(r["performer"]),
                                               int(r["replication"]), int(r["label"]) + 1) for r in rows]
    else:
        names = [line.strip() for line in text.split("\n") if NTU_NAME.match(line.strip())]
    if len(names) != 20 or len(set(names)) != 20:
        raise SystemExit(f"{path}: expected the 20 one-shot exemplars, found {len(names)}")
    return names


def read_missing(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return {line.strip() for line in f if NTU_NAME.match(line.strip())}


def ntu_pools(args, wanted):
    names, members = [], {}
    for path in args.ntu_archives:
        n, m = archive_names(path)
        names += n
        members.update({a: (path, b) for a, b in zip(n, m)})
    if len(set(names)) != len(names):
        raise SystemExit("the two archives contain duplicate sample names")
    missing = read_missing(args.ntu_missing)
    exemplars = set(read_exemplars(args.ntu_exemplars))
    pools = {}
    if "ntu120" in wanted:
        cls = [c["id"] for c in load_json("splits/ntu120.json")["novel_classes"]]
        pools["ntu120"] = (sorted(n for n in names if action(n) in cls and n not in exemplars and n not in missing), cls)
    if "ntu60" in wanted:
        cls = [c["id"] for c in load_json("splits/ntu60.json")["evaluation_classes"]]
        pools["ntu60"] = ([n for n in names if action(n) in cls and n not in exemplars and n not in missing], cls)
    for k in (1, 2, 3):
        pool = f"ntu120_split{k}"
        if pool not in wanted:
            continue
        cls = [c["id"] for c in load_json(f"splits/{pool}.json")["evaluation_classes"]]
        cand = [n for n in names if action(n) in cls]
        check = cand if args.parse_all else [n for n in cand if n in missing]
        drop = {n for n in check if not usable(members, n)}
        pools[pool] = ([n for n in cand if n not in drop], cls)
    return {p: (rows, [sorted(cls).index(action(n)) for n in rows], len(cls)) for p, (rows, cls) in pools.items()}


def pku_pool(path):
    with np.load(path, allow_pickle=False) as z:
        raw = z["name_eval"]
        y = np.asarray(z["y_eval"])
    names = [x.decode("ascii") if isinstance(x, bytes) else str(x) for x in raw.tolist()]
    if y.ndim == 2:
        y = y.argmax(1)
    values = sorted(set(int(v) for v in y))
    return names, [values.index(int(v)) for v in y], len(values)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ntu-archives", nargs=2, metavar=("S001_S017", "S018_S032"))
    ap.add_argument("--ntu-missing")
    ap.add_argument("--ntu-exemplars")
    ap.add_argument("--pkummd2-npz")
    ap.add_argument("--out", required=True, help="directory for the sample lists; must be outside this repository")
    ap.add_argument("--pools", nargs="+", choices=ALL_POOLS, default=list(ALL_POOLS))
    ap.add_argument("--parse-all", action="store_true",
                    help="for ntu120_split1-3, parse every candidate file instead of only the files on the missing-skeleton list")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if os.path.commonpath([out, REPO]) == REPO:
        raise SystemExit("--out must be a directory outside this repository")
    wanted = set(args.pools)
    if wanted & set(NTU_POOLS) and not (args.ntu_archives and args.ntu_missing and args.ntu_exemplars):
        raise SystemExit("the NTU RGB+D pools need --ntu-archives, --ntu-missing and --ntu-exemplars")
    if "pkummd2" in wanted and not args.pkummd2_npz:
        raise SystemExit("the pkummd2 pool needs --pkummd2-npz")
    manifest = load_json("sha256_manifest.json")["pools"]
    built = {}
    if wanted & set(NTU_POOLS):
        built.update(ntu_pools(args, wanted))
    if "pkummd2" in wanted:
        built["pkummd2"] = pku_pool(args.pkummd2_npz)
    os.makedirs(out, exist_ok=True)
    n_ok = 0
    for pool in [p for p in ALL_POOLS if p in wanted]:
        rows, labels, n_cls = built[pool]
        text = "".join(n + "\n" for n in rows)
        with open(os.path.join(out, pool + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        got = {"rows": len(rows), "classes": n_cls, "class_counts": np.bincount(labels, minlength=n_cls).tolist(),
               "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        want = manifest[pool]
        diff = [k for k in got if got[k] != want[k]]
        n_ok += not diff
        print(f"{'PASS' if not diff else 'FAIL'}  {pool}  rows {got['rows']}  sha256 {got['sha256'][:16]}..."
              + ("" if not diff else f"  (differs in: {', '.join(diff)})"))
    print(f"{n_ok} of {len(wanted)} pools match sha256_manifest.json; lists written to {out}")
    sys.exit(0 if n_ok == len(wanted) else 1)


if __name__ == "__main__":
    main()
