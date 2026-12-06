"""Skeleton data read from your own copy of the datasets.

* NTU RGB+D 120: the two official archives ``nturgbd_skeletons_s001_to_s017.zip`` and
  ``nturgbd_skeletons_s018_to_s032.zip``, read directly (no extraction). Every ``.skeleton`` file is parsed into
  an array (persons, frames, 25, 3) holding up to two bodies in order of first appearance; files without a usable
  body (no body, or only zero coordinates) are skipped. Samples keep the order in which the archives store the
  files (setups S001-S017 first). Parsing all files takes a while, so ``python -m encoders.data ntu-cache``
  writes them once to a cache file outside this repository.
* PKU-MMD Part II and the SkeletonX one-shot files: the ``.npz`` files written by the data preparation scripts
  of the SkeletonX repository (``PKUMMDv2_1Shot.npz``, ``NTU120_1Shot.npz``) with the splits ``aux`` (base
  classes), ``anchor`` (the one-shot exemplars) and ``eval``. Large members are memory-mapped.

Usage::

    python -m encoders.data ntu-cache --archives <s001-s017 archive> <s018-s032 archive> --out <file.npz> [--workers 8]
"""
import argparse
import io
import multiprocessing
import os
import re
import struct
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from torch.utils.data import Dataset

from .preprocess import preprocess_skeleton, resample_index

NTU_NAME = re.compile(r"^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})$")
NUM_JOINTS = 25


def ntu_action(name):
    """Official action id (1..120) of an NTU RGB+D sample name."""
    return int(NTU_NAME.match(name).group(5))


# ---------------------------------------------------------------- NTU RGB+D archives
def read_skeleton(text, max_bodies=2, num_joints=NUM_JOINTS):
    """Parse the text of one .skeleton file -> float32 (persons, frames, 25, 3), or None without a usable body.

    Bodies are ordered by the first frame in which they appear and only the first ``max_bodies`` are kept; a
    body that is absent in a frame has zeros there. Parsing stops at the first frame that cannot be read."""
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


def archive_members(path):
    """(member paths, sample names) of the .skeleton files, in the order in which the archive stores them."""
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if m.endswith(".skeleton")]
    names = [m.rsplit("/", 1)[-1][:-len(".skeleton")] for m in members]
    bad = [n for n in names if not NTU_NAME.match(n)]
    if bad:
        raise ValueError(f"{path}: {len(bad)} file names are not NTU RGB+D sample names")
    return members, names


def _parse_members(task):
    path, members = task
    out = []
    with zipfile.ZipFile(path) as zf:
        for m in members:
            with zf.open(m) as f:
                text = io.TextIOWrapper(f, encoding="utf-8", errors="ignore").read()
            out.append(read_skeleton(text))
    return out


def read_ntu_archives(paths, actions=None, workers=1, chunk=400):
    """Parse the archives -> (names, arrays) of the usable samples in archive order, optionally only some actions."""
    actions = None if actions is None else set(int(a) for a in actions)
    tasks, task_names = [], []
    seen = set()
    for path in paths:
        members, names = archive_members(path)
        if seen & set(names):
            raise ValueError("the archives contain duplicate sample names")
        seen |= set(names)
        keep = [i for i, n in enumerate(names) if actions is None or ntu_action(n) in actions]
        for s in range(0, len(keep), chunk):
            idx = keep[s:s + chunk]
            tasks.append((path, [members[i] for i in idx]))
            task_names.append([names[i] for i in idx])
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parsed = list(ex.map(_parse_members, tasks))
    else:
        parsed = [_parse_members(t) for t in tasks]
    names_out, kps_out = [], []
    for names, kps in zip(task_names, parsed):
        for n, kp in zip(names, kps):
            if kp is not None:
                names_out.append(n)
                kps_out.append(kp)
    return names_out, kps_out


def write_ntu_cache(path, names, kps):
    """Write parsed samples to an uncompressed .npz file (names, shapes, offsets, flat float32 coordinates)."""
    if not path.endswith(".npz"):
        raise ValueError("the cache file name must end with .npz")
    shapes = np.array([kp.shape[:2] for kp in kps], dtype=np.int64).reshape(-1, 2)
    sizes = shapes[:, 0] * shapes[:, 1] * NUM_JOINTS * 3
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    flat = np.empty(int(offsets[-1]), dtype=np.float32)
    for kp, a, b in zip(kps, offsets[:-1], offsets[1:]):
        flat[a:b] = kp.reshape(-1)
    np.savez(path, names=np.array(names), shapes=shapes, offsets=offsets, keypoints=flat)


class NTUSkeletons:
    """Parsed NTU RGB+D samples in archive order, from a cache file or parsed from the archives in memory."""

    def __init__(self, names, shapes, offsets, keypoints):
        self.names = [str(n) for n in names]
        self.shapes = np.asarray(shapes)
        self.offsets = np.asarray(offsets)
        self.keypoints = keypoints
        self.actions = np.array([ntu_action(n) for n in self.names])

    @classmethod
    def from_cache(cls, path):
        with np.load(path) as f:
            names, shapes, offsets = f["names"], f["shapes"], f["offsets"]
        return cls(names, shapes, offsets, npz_member(path, "keypoints"))

    @classmethod
    def from_archives(cls, paths, actions=None, workers=1):
        names, kps = read_ntu_archives(paths, actions, workers)
        shapes = np.array([kp.shape[:2] for kp in kps], dtype=np.int64).reshape(-1, 2)
        offsets = np.concatenate([[0], np.cumsum(shapes[:, 0] * shapes[:, 1] * NUM_JOINTS * 3)]).astype(np.int64)
        flat = np.concatenate([kp.reshape(-1) for kp in kps]) if kps else np.zeros(0, np.float32)
        return cls(names, shapes, offsets, flat)

    @classmethod
    def load(cls, sources, actions=None, workers=1):
        """``sources``: one cache file (.npz) or the two archives (.zip)."""
        if len(sources) == 1 and sources[0].endswith(".npz"):
            return cls.from_cache(sources[0])
        return cls.from_archives(sources, actions, workers)

    def __len__(self):
        return len(self.names)

    def get(self, i):
        m, t = self.shapes[i]
        return np.asarray(self.keypoints[self.offsets[i]:self.offsets[i + 1]]).reshape(m, t, NUM_JOINTS, 3)

    def rows_of(self, class_ids):
        """Rows of the samples of the given actions (archive order) and their labels (rank of the action id)."""
        ids = sorted(int(c) for c in class_ids)
        rows = np.where(np.isin(self.actions, ids))[0]
        labels = np.searchsorted(np.array(ids), self.actions[rows])
        return rows, labels


# ---------------------------------------------------------------- SkeletonX one-shot files
def npz_member(path, key, mmap=True):
    """Array ``key`` of an .npz file; memory-mapped when the member is stored uncompressed."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        if not mmap or info.compress_type != zipfile.ZIP_STORED:
            with zf.open(info) as f:
                return np.lib.format.read_array(f, allow_pickle=False)
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        local = fh.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}: bad local header for {key}")
        name_len, extra_len = struct.unpack("<HH", local[26:30])
        fh.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
        offset = fh.tell()
    if dtype.hasobject:
        raise ValueError(f"{path}: {key} holds Python objects")
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


class OneShotFile:
    """A SkeletonX one-shot file: splits ``aux``, ``anchor`` and ``eval`` with x (N, T, 150), y (one-hot), names."""

    SPLITS = ("aux", "anchor", "eval")

    def __init__(self, path):
        self.path = path

    def x(self, split):
        return npz_member(self.path, f"x_{split}")

    def labels(self, split):
        """0-based class index of every sample (the position of the one in the one-hot row)."""
        y = np.asarray(npz_member(self.path, f"y_{split}", mmap=False))
        if y.ndim == 1:
            return y.astype(np.int64)
        if not np.array_equal((y > 0).sum(1), np.ones(len(y))):
            raise ValueError(f"{self.path}: y_{split} is not one-hot")
        return y.argmax(1).astype(np.int64)

    def names(self, split):
        raw = npz_member(self.path, f"name_{split}", mmap=False)
        return [n.decode("ascii") if isinstance(n, bytes) else str(n) for n in raw.tolist()]


def valid_length(row):
    """Number of frames up to the last frame that is not all zeros (at least 1); row: (T, 150)."""
    nz = np.where(np.abs(row).sum(axis=1) > 0)[0]
    return int(nz[-1]) + 1 if len(nz) else 1


def resampled_rows(x, max_frames=64, chunk=256):
    """(N, T, 150) zero-padded sequences -> (N, max_frames, 150): trailing zero frames cut, then uniform resampling."""
    out = np.empty((len(x), max_frames, x.shape[2]), dtype=np.float32)
    for s in range(0, len(x), chunk):
        block = np.asarray(x[s:s + chunk])
        for i, row in enumerate(block):
            out[s + i] = row[resample_index(valid_length(row), max_frames)]
    return out


# ---------------------------------------------------------------- torch dataset
def loader_context(workers):
    """Data loader workers are forked, so that memory-mapped arrays are shared instead of copied."""
    if workers > 0 and "fork" in multiprocessing.get_all_start_methods():
        return {"multiprocessing_context": "fork"}
    return {}


class SkeletonDataset(Dataset):
    """Samples -> (preprocessed tensor (3, 64, 25, 2), label) for the CTR-GCN encoders of this repository.

    ``source`` is either an ``NTUSkeletons`` object (``rows`` index it) or an array (N, 64, 150) of resampled
    sequences of a SkeletonX one-shot file, whose second person is a copy of the first for single-person samples
    (the SkeletonX convention, kept as it is)."""

    def __init__(self, source, rows, labels, max_frames=64, augment=False):
        self.source = source
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.max_frames = max_frames
        self.augment = augment
        if len(self.rows) != len(self.labels):
            raise ValueError("rows and labels differ in length")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if isinstance(self.source, NTUSkeletons):
            kp = self.source.get(r)
        else:
            kp = self.source[r].reshape(self.max_frames, 2, NUM_JOINTS, 3).transpose(1, 0, 2, 3)
        return preprocess_skeleton(kp, self.max_frames, augment=self.augment), int(self.labels[i])


def main():
    ap = argparse.ArgumentParser(description="Parse the NTU RGB+D 120 skeleton archives once into a cache file.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ntu-cache")
    p.add_argument("--archives", nargs=2, required=True, metavar=("S001_S017", "S018_S032"))
    p.add_argument("--out", required=True, help="cache file (.npz), outside this repository")
    p.add_argument("--actions", type=int, nargs="+", default=None, help="parse only these action ids (default: all)")
    p.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    args = ap.parse_args()
    names, kps = read_ntu_archives(args.archives, args.actions, args.workers)
    write_ntu_cache(args.out, names, kps)
    print(f"{len(names)} samples written to {args.out}")


if __name__ == "__main__":
    main()
