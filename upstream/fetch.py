#!/usr/bin/env python3
"""Clone the third-party repository at the commit pinned in upstream/LOCK.json.

Usage::

    python upstream/fetch.py                       # into ~/.cache/pfr/upstream
    python upstream/fetch.py --dest <dir>          # another directory (outside this repository)
    python upstream/fetch.py --only SkeletonX      # one repository (repeatable)
    python upstream/fetch.py --source SkeletonX=<local clone>   # offline: clone from a local copy instead of the URL

Each repository is cloned into ``<dest>/<name>`` and checked out at the pinned commit (detached HEAD); an
existing checkout is only verified. Set the environment variable ``PFR_UPSTREAM`` to ``<dest>`` when it is
not the default, so that the code finds the checkouts. The script never writes inside this repository and
never modifies the cloned files.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from upstream import head, lock, root  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {r.stderr.strip()}")
    return r.stdout


def fetch(name, entry, dest, source=None):
    path = os.path.join(dest, name)
    if os.path.isdir(path):
        got = head(path)
        return got == entry["commit"], f"exists at {got}"
    run(["git", "clone", "--quiet", "--no-checkout", source or entry["url"], path])
    run(["git", "-C", path, "checkout", "--quiet", "--detach", entry["commit"]])
    got = head(path)
    return got == entry["commit"], f"cloned from {'local copy' if source else entry['url']} at {got}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", default=root(), help="directory for the checkouts (default: $PFR_UPSTREAM or ~/.cache/pfr/upstream)")
    ap.add_argument("--only", action="append", default=[], help="fetch only this repository (repeatable)")
    ap.add_argument("--source", action="append", default=[], metavar="NAME=PATH", help="clone NAME from a local copy at PATH")
    ap.add_argument("--list", action="store_true", help="list the pinned repositories and exit")
    args = ap.parse_args()
    repos = lock()
    if args.list:
        for name, e in repos.items():
            print(f"{name:24s} {e['commit']}  {e['url']}")
        return
    dest = os.path.abspath(args.dest)
    if os.path.commonpath([dest, REPO]) == REPO:
        sys.exit("--dest must be outside this repository")
    sources = dict(s.split("=", 1) for s in args.source)
    unknown = [n for n in list(args.only) + list(sources) if n not in repos]
    if unknown:
        sys.exit(f"unknown repositories: {unknown}")
    os.makedirs(dest, exist_ok=True)
    n_ok = 0
    names = args.only or list(repos)
    for name in names:
        try:
            ok, msg = fetch(name, repos[name], dest, sources.get(name))
        except RuntimeError as e:
            ok, msg = False, str(e)
        n_ok += ok
        print(f"{'OK  ' if ok else 'FAIL'}  {name}: {msg}")
    print(f"{n_ok} of {len(names)} repositories at the pinned commit in {dest}")
    sys.exit(0 if n_ok == len(names) else 1)


if __name__ == "__main__":
    main()
