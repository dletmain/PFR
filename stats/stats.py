"""Paired statistics used for every comparison in the paper.

Each comparison pairs two methods on the same evaluation draws (episodes).
For draws k = 1, ..., K with accuracies a_k and b_k (fractions in [0, 1]),
the per-draw difference is d_k = 100 * (a_k - b_k), in percentage points.

* Mean difference and two-sided 95% confidence interval from Student's t
  distribution with K - 1 degrees of freedom.
* Two-sided paired t-test p-value.
* Wins and losses: number of draws with d_k > 0 and d_k < 0.
* Within a family of comparisons, Holm's step-down procedure controls the
  family-wise error rate; a comparison is significant at level alpha when its
  Holm-adjusted p-value is below alpha, and its direction is the sign of the
  mean difference.
"""
import math

import numpy as np
from scipy import stats as _st

__all__ = ["paired_summary", "holm", "decide", "family_counts"]


def paired_summary(a, b=None, scale=100.0):
    """Summarise paired per-draw differences.

    Parameters
    ----------
    a, b : array-like of shape (K,)
        Per-draw accuracies of the two methods on the same draws.  If ``b`` is
        None, ``a`` is taken to be the per-draw difference itself.
    scale : float
        Multiplier applied to the differences (100 gives percentage points).

    Returns
    -------
    dict with keys ``mean``, ``ci95`` (lower, upper), ``p``, ``wins``,
    ``losses`` and ``K``.
    """
    d = np.asarray(a, dtype=float) if b is None else np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d * scale
    K = int(d.size)
    if K < 2:
        raise ValueError("at least two paired draws are required")
    m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(K))
    p = float(2.0 * _st.t.sf(abs(m / se), K - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    q = float(_st.t.ppf(0.975, K - 1))
    return {"mean": m, "ci95": (m - q * se, m + q * se), "p": p,
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "K": K}


def holm(pvalues):
    """Holm step-down adjusted p-values (monotone non-decreasing, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    adj = np.empty(n)
    running = 0.0
    for rank, j in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (n - rank) * p[j]))
        adj[j] = running
    return adj


def decide(adjusted_p, mean, alpha=0.05):
    """Return 'positive', 'negative' or 'n.s.' for one comparison."""
    if adjusted_p < alpha:
        return "positive" if mean > 0 else "negative"
    return "n.s."


def family_counts(summaries, alpha=0.05):
    """Apply Holm within one family of paired summaries.

    Parameters
    ----------
    summaries : dict mapping a comparison name to the output of paired_summary.

    Returns
    -------
    (decisions, counts) where decisions maps each name to
    (adjusted p, decision) and counts gives the number of positive, n.s. and
    negative comparisons.
    """
    names = list(summaries)
    adj = holm([summaries[k]["p"] for k in names])
    decisions = {k: (float(adj[i]), decide(adj[i], summaries[k]["mean"], alpha)) for i, k in enumerate(names)}
    counts = {c: sum(1 for v in decisions.values() if v[1] == c) for c in ("positive", "n.s.", "negative")}
    return decisions, counts
