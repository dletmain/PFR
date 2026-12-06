"""Locate the third-party repositories that are called at run time (in this release: SkeletonX).

None of these repositories is part of this one. ``python upstream/fetch.py`` clones each of them, at the
commit pinned in ``upstream/LOCK.json``, into a directory outside this repository: ``~/.cache/pfr/upstream``
by default, or the directory named by the environment variable ``PFR_UPSTREAM``. ``locate(name)`` returns
the path of a checkout after checking its commit, and puts the listed source folders on ``sys.path``.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "pfr", "upstream")


def lock():
    """The pinned repositories: {name: {url, commit, license_file, python_path, used_for}}."""
    with open(os.path.join(HERE, "LOCK.json"), encoding="utf-8") as f:
        return json.load(f)["repositories"]


def root():
    """Directory that holds the checkouts."""
    return os.path.abspath(os.environ.get("PFR_UPSTREAM", DEFAULT_ROOT))


def head(path):
    """Commit of a git checkout, or None."""
    r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def locate(name, on_path=True):
    """Path of the checkout of ``name``; raises if it is missing or not at the pinned commit."""
    entry = lock()[name]
    path = os.path.join(root(), name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{name} is not at {path}; run: python upstream/fetch.py --only {name}")
    got = head(path)
    if got != entry["commit"]:
        raise RuntimeError(f"{name} at {path} is at commit {got}, expected {entry['commit']}")
    if on_path:
        for sub in entry.get("python_path", [""]):
            p = os.path.join(path, sub) if sub else path
            if p not in sys.path:
                sys.path.insert(0, p)
    return path
