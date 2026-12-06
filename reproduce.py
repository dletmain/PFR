#!/usr/bin/env python3
"""Recompute the accuracy-based statistics of the manuscript and compare them with expected/.

Every file in ``expected/`` describes one block of results (one table, figure
or supplementary section).  Each quantity in a block names the rows of a
per-draw CSV under ``results/`` that it is computed from, how those rows are
combined, and its expected value at full precision (for a comparison, also
its p-value and its win and loss counts).  This
script rebuilds every quantity from the CSV files with the functions in
``stats/`` and checks it against the stored value.

Conventions (see results/README.md for the full description):

* A selection of rows is reduced to one value per draw.  Draws are identified
  by ``(draw_set, draw)``.  Rows of the same draw that differ only in ``seed``
  are averaged first, in increasing seed order (methods with several seeds are
  averaged over seeds before pairing).  If a selection lists
  ``average_over``, the per-draw values of the listed settings or encoders are
  averaged draw by draw.  A selection may name its own ``csv``; otherwise the
  quantity's ``csv`` is used.
* ``paired`` quantities are the per-draw difference ``a - b`` in percentage
  points; with ``average_differences_over`` the per-draw differences of the
  listed encoders (or settings) are averaged draw by draw before the test (the
  PKU-MMD II average).  ``mean`` quantities are the per-draw values of ``a`` in
  percent.  Both report the mean, the two-sided 95% Student-t interval with
  K - 1 degrees of freedom, the two-sided p-value, and the numbers of draws
  above and below zero.
* ``value`` and ``difference`` quantities use a single draw (``a`` in percent,
  or ``a - b`` in percentage points) and carry no interval.
* ``derived`` quantities combine other quantities of the same block:
  ``count_positive`` (how many of them are above zero), ``range`` (largest
  minus smallest mean), ``max_abs`` (largest absolute mean) and
  ``error_reduction`` (relative reduction of the error rate,
  1 - (100 - m1) / (100 - m0), from the means m0 and m1).
* ``class_bootstrap`` quantities resample classes with replacement (weights
  from ``numpy.random.default_rng(seed)``) using per-class counts from a
  ``by_class`` CSV; they report the point estimate, the 2.5% and 97.5%
  percentiles and the fraction of resamples at or below zero.
* Within a family, Holm's step-down procedure is applied to the p-values of the
  member quantities; decisions are compared one by one, and the numbers of
  positive, non-significant and negative decisions are compared.
* Tolerances: absolute difference <= 1e-9 for every value in percentage points
  and for p-values; exact equality for counts and decisions.  Items listed
  under ``reported_only`` in a block are printed and not recomputed (there are
  none in this release).

Usage::

    python reproduce.py                    # all blocks
    python reproduce.py --only table05     # one block (Table V)
    python reproduce.py --results <dir>    # read per_draw/*.csv from another directory laid out like results/

The script exits with status 0 only if every block passes.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stats import paired_summary, family_counts  # noqa: E402

TOL = 1e-9
KEY_COLUMNS = ("table", "block", "setting", "encoder", "method", "variant", "readout", "seed", "draw_set", "draw")


def load_csv(path, cache):
    if path not in cache:
        with open(path, newline="", encoding="utf-8") as f:
            cache[path] = list(csv.DictReader(f))
    return cache[path]


def seed_key(s):
    return (0, int(s), "") if s.lstrip("-").isdigit() else (1, 0, s)


def row_value(r, column):
    if column == "recall":
        if r["n_query"] == "" or r["n_correct"] == "":
            raise ValueError(f"empty class counts in a selected row: {dict((k, r[k]) for k in KEY_COLUMNS)}")
        return int(r["n_correct"]) / int(r["n_query"])
    if r[column] == "":
        raise ValueError(f"empty {column} in a selected row: {dict((k, r[k]) for k in KEY_COLUMNS)}")
    return float(r[column])


def per_draw(rows, where, draw_sets, column):
    """Reduce the rows matching ``where`` to one value per draw (seeds averaged in increasing seed order)."""
    groups = {}
    for r in rows:
        if r["draw_set"] not in draw_sets:
            continue
        if any(r.get(k) != v for k, v in where.items()):
            continue
        groups.setdefault((r["draw_set"], int(r["draw"])), []).append((seed_key(r["seed"]), row_value(r, column)))
    keys = sorted(groups, key=lambda k: (draw_sets.index(k[0]), k[1]))
    if not keys:
        raise ValueError(f"no rows match {where} in draw sets {draw_sets}")
    sizes = {len(groups[k]) for k in keys}
    if len(sizes) != 1:
        raise ValueError(f"unequal numbers of seeds across draws for {where}: {sorted(sizes)}")
    values = []
    for k in keys:
        vals = [v for _, v in sorted(groups[k], key=lambda t: t[0])]
        if len({s for s, _ in groups[k]}) != len(vals):
            raise ValueError(f"duplicate rows for one draw and seed: {where} {k}")
        values.append(np.mean(np.asarray(vals, dtype=float)))
    return keys, np.asarray(values, dtype=float)


def selection(sel, q, ctx, extra=None):
    rows = load_csv(os.path.join(ctx["results"], sel.get("csv", q["csv"])), ctx["cache"])
    where = dict(sel["where"])
    if extra:
        where.update(extra)
    draw_sets = q["draw_sets"]
    column = q.get("column", "acc")
    avg = sel.get("average_over")
    if not avg:
        return per_draw(rows, where, draw_sets, column)
    (field, values), = avg.items()
    keys = None
    parts = []
    for v in values:
        k, x = per_draw(rows, {**where, field: v}, draw_sets, column)
        if keys is not None and k != keys:
            raise ValueError(f"draws differ between the averaged selections {values}")
        keys = k
        parts.append(x)
    return keys, np.mean(np.vstack(parts), axis=0)


def single(sel, q, ctx):
    keys, x = selection(sel, q, ctx)
    if len(keys) != 1:
        raise ValueError(f"{q['id']}: expected a single draw, found {len(keys)}")
    return float(x[0])


def class_tables(sel, q, ctx, extra):
    """(seeds, draws, classes) correct counts and (draws, classes) query counts from a by_class CSV."""
    rows = load_csv(os.path.join(ctx["results"], sel.get("csv", q["csv"])), ctx["cache"])
    where = {**sel["where"], **extra}
    draw_sets = q["draw_sets"]
    cells = {}
    for r in rows:
        if r["draw_set"] not in draw_sets or any(r.get(k) != v for k, v in where.items()):
            continue
        cells[(r["seed"], r["draw_set"], int(r["draw"]), int(r["class"]))] = (int(r["n_correct"]), int(r["n_query"]))
    if not cells:
        raise ValueError(f"no rows match {where}")
    seeds = sorted({c[0] for c in cells}, key=seed_key)
    draws = sorted({(c[1], c[2]) for c in cells}, key=lambda k: (draw_sets.index(k[0]), k[1]))
    classes = sorted({c[3] for c in cells})
    if classes != list(range(len(classes))):
        raise ValueError(f"classes are not 0..C-1 for {where}")
    A = np.zeros((len(seeds), len(draws), len(classes)))
    n = np.zeros((len(draws), len(classes)))
    for si, s in enumerate(seeds):
        for di, (ds, d) in enumerate(draws):
            for c in classes:
                if (s, ds, d, c) not in cells:
                    raise ValueError(f"missing class counts for {where} seed {s} draw {ds}/{d} class {c}")
                nc, nq = cells[(s, ds, d, c)]
                A[si, di, c] = nc
                if si == 0:
                    n[di, c] = nq
                elif n[di, c] != nq:
                    raise ValueError(f"query counts differ between seeds for {where}")
    return draws, A, n


def class_bootstrap(q, ctx):
    """Resample classes with replacement; the same weights are shared by every averaged encoder or setting."""
    groups = [{}]
    if q.get("average_over"):
        (field, values), = q["average_over"].items()
        groups = [{field: v} for v in values]
    sides = []
    for g in groups:
        da, A, na = class_tables(q["a"], q, ctx, g)
        db, Bm, nb = class_tables(q["b"], q, ctx, g)
        if da != db or not np.array_equal(na, nb):
            raise ValueError(f"{q['id']}: the two sides are not on the same draws and query counts")
        if Bm.shape[0] != 1:
            raise ValueError(f"{q['id']}: side b must have a single seed")
        sides.append((A, Bm, na))
    C = sides[0][2].shape[1]

    def delta(m):
        ds = []
        for A, Bm, na in sides:
            den = na @ m
            if not (den > 0).all():
                raise ValueError(f"{q['id']}: a resample leaves a draw without queries")
            ds.append(100.0 * (float((A @ m / den).mean()) - float((Bm @ m / den).mean())))
        return float(np.mean(ds))

    rng = np.random.default_rng(q["seed"])
    point = delta(np.ones(C))
    bs = np.array([delta(np.bincount(rng.integers(0, C, C), minlength=C).astype(np.float64)) for _ in range(q["resamples"])])
    return {"mean": point, "ci95": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), "p_nonpositive": float((bs <= 0).mean())}


def compute(q, ctx):
    kind = q["kind"]
    if kind == "paired":
        avg = q.get("average_differences_over")
        if not avg:
            ka, a = selection(q["a"], q, ctx)
            kb, b = selection(q["b"], q, ctx)
            if ka != kb:
                raise ValueError(f"{q['id']}: the two sides are not on the same draws")
            return paired_summary(a, b)
        (field, values), = avg.items()
        keys = None
        diffs = []
        for v in values:
            ka, a = selection(q["a"], q, ctx, {field: v})
            kb, b = selection(q["b"], q, ctx, {field: v})
            if ka != kb or (keys is not None and ka != keys):
                raise ValueError(f"{q['id']}: the averaged comparisons are not on the same draws")
            keys = ka
            diffs.append(a - b)
        return paired_summary(np.mean(np.vstack(diffs), axis=0))
    if kind == "mean":
        return paired_summary(selection(q["a"], q, ctx)[1])
    if kind == "value":
        return {"value": 100.0 * single(q["a"], q, ctx)}
    if kind == "difference":
        return {"value": 100.0 * (single(q["a"], q, ctx) - single(q["b"], q, ctx))}
    if kind == "class_bootstrap":
        return class_bootstrap(q, ctx)
    raise ValueError(f"{q['id']}: unknown kind {kind}")


def derive(q, got):
    missing = [m for m in q["of"] if m not in got]
    if missing:
        raise ValueError(f"{q['id']}: members without a computed value: {missing[:3]}")
    vals = [got[m]["value"] if "value" in got[m] else got[m]["mean"] for m in q["of"]]
    op = q["op"]
    if op == "count_positive":
        return {"value": sum(1 for v in vals if v > 0)}
    if op == "range":
        return {"value": max(vals) - min(vals)}
    if op == "max_abs":
        return {"value": max(abs(v) for v in vals)}
    if op == "error_reduction":
        m0, m1 = vals
        return {"value": 1.0 - (100.0 - m1) / (100.0 - m0)}
    raise ValueError(f"{q['id']}: unknown derived operation {op}")


def compare(got, want, name, lines):
    ok = True
    for k in ("mean", "p", "value", "p_nonpositive"):
        if k in want:
            d = abs(got[k] - want[k])
            if not d <= TOL:
                ok = False
                lines.append(f"    {name}: {k} differs by {d:.3e} (got {got[k]!r}, expected {want[k]!r})")
    if "ci95" in want:
        d = max(abs(got["ci95"][0] - want["ci95"][0]), abs(got["ci95"][1] - want["ci95"][1]))
        if not d <= TOL:
            ok = False
            lines.append(f"    {name}: ci95 differs by {d:.3e}")
    for k in ("wins", "losses", "K", "count"):
        if k in want and got[k] != want[k]:
            ok = False
            lines.append(f"    {name}: {k} is {got[k]}, expected {want[k]}")
    return ok


def max_abs_diff(got, want):
    d = 0.0
    for k in ("mean", "p", "value", "p_nonpositive"):
        if k in want:
            d = max(d, abs(got[k] - want[k]))
    if "ci95" in want:
        d = max(d, abs(got["ci95"][0] - want["ci95"][0]), abs(got["ci95"][1] - want["ci95"][1]))
    return d


def run_block(path, results_dir, cache):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    ctx = {"results": results_dir, "cache": cache}
    lines = []
    ok = True
    worst = 0.0
    got = {}
    quantities = spec.get("quantities", [])
    ids = [q["id"] for q in quantities]
    if len(set(ids)) != len(ids):
        return False, worst, ["    duplicate quantity ids in this block"]
    for q in sorted(quantities, key=lambda q: q["kind"] == "derived"):
        try:
            got[q["id"]] = derive(q, got) if q["kind"] == "derived" else compute(q, ctx)
        except (ValueError, KeyError) as e:
            ok = False
            msg = str(e)
            lines.append(f"    {msg if msg.startswith(q['id'] + ': ') else q['id'] + ': ' + msg}")
            continue
        except OSError as e:
            ok = False
            lines.append(f"    {q['id']}: cannot read {e.filename or e}")
            continue
        if "expected" in q:
            worst = max(worst, max_abs_diff(got[q["id"]], q["expected"]))
            ok = compare(got[q["id"]], q["expected"], q["id"], lines) and ok
    for fam in spec.get("families", []):
        members = fam["members"]
        missing = [m for m in members if m not in got or "p" not in got[m]]
        if missing:
            ok = False
            lines.append(f"    family {fam['name']}: members without a computed p-value: {missing[:3]}")
            continue
        decisions, counts = family_counts({m: got[m] for m in members})
        want = fam["expected"]
        if sorted(want["decisions"]) != sorted(members):
            ok = False
            lines.append(f"    family {fam['name']}: expected decisions do not list exactly the members")
            continue
        for m in members:
            adj, dec = decisions[m]
            w_adj, w_dec = want["decisions"][m]
            worst = max(worst, abs(adj - w_adj))
            if not abs(adj - w_adj) <= TOL or dec != w_dec:
                ok = False
                lines.append(f"    family {fam['name']}, {m}: Holm-adjusted p {adj!r} / {dec}, expected {w_adj!r} / {w_dec}")
        if counts != want["counts"]:
            ok = False
            lines.append(f"    family {fam['name']}: counts {counts}, expected {want['counts']}")
    for item in spec.get("reported_only", []):
        lines.append(f"    reported only: {item['id']} = {item['value']} {item.get('unit', '')}".rstrip())
    return ok, worst, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=os.path.join(HERE, "results"),
                    help="directory laid out like results/ (per_draw/<block>.csv); default: results/")
    ap.add_argument("--expected", default=os.path.join(HERE, "expected"), help="directory with the expected values")
    ap.add_argument("--only", action="append", default=[], help="run only this block (file name in expected/ without .json); repeatable")
    args = ap.parse_args()
    names = sorted(n[:-5] for n in os.listdir(args.expected) if n.endswith(".json"))
    if args.only:
        unknown = [n for n in args.only if n not in names]
        if unknown:
            sys.exit(f"unknown block(s): {unknown}")
        names = [n for n in names if n in args.only]
    cache = {}
    n_pass = 0
    for name in names:
        ok, worst, lines = run_block(os.path.join(args.expected, name + ".json"), args.results, cache)
        n_pass += ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}  (max abs difference {worst:.3e})")
        for line in lines:
            print(line)
    print(f"{n_pass} of {len(names)} blocks passed")
    sys.exit(0 if n_pass == len(names) else 1)


if __name__ == "__main__":
    main()
