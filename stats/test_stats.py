"""Self-checks for stats.py (run: python stats/test_stats.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import decide, family_counts, holm, paired_summary  # noqa: E402


def test_holm_textbook():
    # Holm (1979) step-down: sorted p = 0.01, 0.02, 0.03, 0.04 with n = 4
    adj = holm([0.04, 0.01, 0.03, 0.02])
    assert np.allclose(adj, [0.06, 0.04, 0.06, 0.06])


def test_holm_monotone_and_capped():
    adj = holm([0.5, 0.4, 0.001])
    assert np.allclose(adj, [0.8, 0.8, 0.003])
    assert (holm(np.full(5, 0.9)) <= 1.0).all()


def test_paired_summary_matches_definition():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 0.9, 240)
    b = a - rng.normal(0.02, 0.01, 240)
    s = paired_summary(a, b)
    d = 100 * (a - b)
    assert abs(s["mean"] - d.mean()) < 1e-12
    assert s["K"] == 240 and s["wins"] + s["losses"] <= 240
    lo, hi = s["ci95"]
    assert lo < s["mean"] < hi and abs((s["mean"] - lo) - (hi - s["mean"])) < 1e-12


def test_decide_and_counts():
    assert decide(0.01, 1.0) == "positive" and decide(0.01, -1.0) == "negative" and decide(0.2, 3.0) == "n.s."
    summ = {"x": {"p": 1e-6, "mean": 2.0}, "y": {"p": 0.5, "mean": 0.1}}
    _, counts = family_counts(summ)
    assert counts == {"positive": 1, "n.s.": 1, "negative": 0}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all stats self-checks passed")
