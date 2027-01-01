"""Post hoc sensitivity checks of the MKP comparisons (section 2.16 of docs/mkp_result.md).

Written on 2027-01-02, after all runs, from saved results only. src.mkp.check_tables recomputes the tables:
- other corrections than Bonferroni for the 90 same-window tests: Holm also controls the family-wise
  error rate, Benjamini-Hochberg only the false discovery rate;
- exploratory equivalence tests (TOST). The margin was chosen after the results were seen;
- the LP bound instead of the best value seen as the reference of the gap.
"""

import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, t as student, ttest_1samp, ttest_ind, wilcoxon

from src.mkp.ablation import load
from src.mkp.fixed_budget import group_gaps, two_way, two_way_se
from src.mkp.mkp import solve_lp

MARGIN = 0.01  # percentage points
# (run, results file, prefix of the test sets, threshold fixed for the run)
RUNS = [(1, "m10", "test_", 0.05 / 6), (1, "m30", "test_", 0.05 / 6), (2, "m10_run2", "test2_", 0.05 / 3),
        (3, "m10_run3", "test2_", 0.05 / 3), (4, "m10_run4", "test3_", 0.05 / 3), (5, "m10_run5", "test4_", 0.05 / 2)]


def rejected(p, method, alpha=0.05):
    """Which hypotheses are rejected: 'bonferroni', 'holm' (both family-wise) or 'bh' (false discovery rate)."""
    p = np.asarray(p)
    if method == "bonferroni":
        return p <= alpha / len(p)
    if method == "bh":
        return false_discovery_control(p) <= alpha
    order = np.argsort(p, kind="stable")
    out = np.zeros(len(p), dtype=bool)
    out[order] = np.logical_and.accumulate(p[order] <= alpha / np.arange(len(p), 0, -1))
    return out


def tost(d, margin=MARGIN):
    """d[seed, instance]: (mean, low and high end of the 90% interval, p) with the variance of two_way.

    p < 0.05 if and only if the 90% interval lies inside (-margin, margin)."""
    se, df = two_way_se(d)
    half = student.ppf(0.95, df) * se
    return d.mean(), d.mean() - half, d.mean() + half, student.sf((margin - abs(d.mean())) / se, df)


def budget_pairs():
    """{(run, class, training size): (threshold, gap of lpdual[repeat, instance], gap of gnn_lp[seed, instance],
    reference / LP bound[instance])}"""
    out = {}
    for run, file, prefix, level in RUNS:
        for name, rows in json.loads(Path(f"results/MKP/fixed_budget_{file}.json").read_text()).items():
            size, m = re.fullmatch(rf"data/mkp/{prefix}n(\d+)_m(\d+)", name).groups()
            insts, best = load(name)
            ref = np.array([max(b, *(s[-1][2] for s in r.values())) for r, b in zip(rows, best, strict=True)])
            lp = np.array([v @ solve_lp(W, v, c)[0] for W, v, c in insts])
            assert (ref <= lp * (1 + 1e-9)).all()
            g = group_gaps(rows, best)
            for key in g.keys() - {"lpdual"}:
                trained = int(key.split("_n")[1]) if "_n" in key else 250 if run in (3, 5) else 50
                out[run, f"n = {size}, m = {m}", trained] = level, g["lpdual"], g[key], ref / lp
    return out


def budget_p(a, b):
    """p of the three tests used in the reports: over instances, over seeds, both random."""
    d = a.mean(0) - b
    seeds = ttest_ind(a.mean(1), b.mean(1), equal_var=False) if len(a) >= 5 else ttest_1samp(d.mean(1), 0)
    return np.array([wilcoxon(np.round(d.mean(0), 9)).pvalue, seeds.pvalue, two_way(d)[2]])


def with_lp(gap, ratio):
    """Gap to the LP bound from the gap to the reference; ratio = reference / LP bound."""
    return 100 - (100 - gap) * ratio
