"""Classical greedy keys on the 270 Chu & Beasley OR-Library MKP instances.

Rezoug et al. (2022) learn item scores from one feature, the Senju-Toyoda score, and
report gaps without the plain greedy on that score. This script measures the plain greedy.
Their follow-up (2025) gives per-instance gaps of the best of four models on 135 instances,
which allows a paired comparison.

Data: mknapcb1..9.txt and mkcbres.txt from
https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/ in data/orlib.

    python -m src.mkp.orlib --out results/MKP/orlib_greedy.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src.mkp.mkp import (dual_efficiency, greedy, lp_dual_key, scaled_efficiency, senju_toyoda,
                         solve_lp)

CLASSES = [(m, n) for m in (5, 10, 30) for n in (100, 250, 500)]  # mknapcb1..9
KEYS = {"scaled": scaled_efficiency, "senju_toyoda": senju_toyoda,
        "dual": dual_efficiency, "lpdual": lp_dual_key}
# Table 2 of the author manuscript, average gap in %, same class order.
REZOUG = {
    "SVR": [4.46, 3.31, 2.69, 5.11, 4.16, 3.05, 5.56, 4.54, 3.85],
    "GPR": [4.34, 3.14, 2.54, 5.01, 3.98, 2.82, 5.37, 4.45, 3.71],
    "BAR": [4.26, 3.20, 2.58, 5.03, 3.96, 3.05, 5.33, 4.38, 3.76],
    "RFR": [4.45, 3.55, 3.04, 5.66, 4.71, 3.87, 5.79, 5.13, 4.18],
    "NNR": [4.69, 3.87, 3.11, 6.14, 5.02, 3.77, 6.15, 5.43, 4.77],
}
# Table 5: optimum and gap (%) of the GPR solution, n = 500, instances 0-2, 10-12, 20-22.
REZOUG_GPR_500 = {
    5: ([120148, 117879, 121131, 218428, 221202, 217542, 295828, 308086, 299796],
        [1.8, 2.1, 3.7, 3.0, 4.0, 0.8, 3.1, 3.9, 2.6]),
    10: ([117821, 119249, 119215, 217377, 219077, 217847, 304387, 302379, 302417],
         [4.6, 2.6, 3.9, 1.9, 2.8, 2.8, 2.5, 2.8, 2.8]),
    30: ([116056, 114810, 116741, 218104, 214648, 215978, 301675, 300055, 305087],
         [5.6, 4.7, 3.9, 2.6, 2.9, 2.2, 2.7, 3.3, 2.6]),
}
# Rezoug et al. (2025), doi 10.1142/S1793830924501088, gap in % on instances 0-4, 10-14, 20-24 of each
# class. One line per class, same order as CLASSES; within it, instance by instance over the three
# tightness values. Tables 2-4: best of the four models (SVR, GPR, BAR, NNR) on each instance.
REZOUG_BEST4 = np.fromstring("""
0 .88 2.35  0 1.03 2.25  4.11 2.74 1.91  14.71 4.3 2.38  3.93 .44 3.39
2.78 4 2.31  6.98 1.54 2.17  2.12 1.78 2.74  5.54 1.98 2.5  2.31 1.48 1.93
1.83 2.97 2.67  2.13 2.78 2.56  3.69 .67 2.58  2.21 .6 2.09  3.42 1.75 2.08
0 4.2 2.22  4.34 3.77 2.54  7.91 2.98 2.92  7.51 2.99 2.51  6.28 3.5 2.47
2.37 2.98 2.5  5.19 3.52 2.76  5.59 3.93 2.6  4.75 5.41 3.1  9.86 3.02 2.85
4.57 1.9 2.47  2.59 2.56 2.66  3.91 2.79 2.77  1.74 1.43 2.18  4.55 2.26 2.22
0 3.73 3.25  9.67 4.15 2.37  10.14 8.35 3.49  4.58 2.11 2.79  6.5 6.52 3.15
6.67 3.32 3.56  6.14 3.83 2.9  3.65 3.77 2.53  4.18 2.53 2.91  5.28 4 2.79
5.64 2.55 2.68  4.74 2.89 3.22  3.93 2.02 2.62  6.57 3.14 3.03  7.06 2.81 3.14
""", sep=" ").reshape(9, 5, 3).transpose(0, 2, 1)  # class, tightness, instance
# Tables 6-8: their genetic algorithm started from that solution, mean of 20 runs.
REZOUG_GAML = np.fromstring("""
0 .25 .04  0 .23 .25  .27 .37 .12  .69 .21 .17  .34 .01 .06
.26 .21 .16  .24 .19 .06  .33 .14 .1  .36 .2 .08  .48 .15 .11
.14 .18 .11  .19 .26 .13  .19 .1 .15  .18 .07 .11  .21 .14 .16
0 .85 .01  .77 .73 .29  .78 .51 .22  1.06 .65 .2  1.19 .48 .01
.38 .5 .22  .56 .46 .27  .47 .39 .22  .49 .5 .33  .7 .35 .28
.57 .35 .27  .43 .36 .19  .44 .35 .32  .44 .24 .27  .46 .46 .22
0 1.09 .42  1 .88 .35  1.45 1 .38  1.41 .47 .47  1.62 .66 .34
1.01 .93 .39  1.49 .83 .35  1.31 .91 .32  1.16 .83 .38  1.21 .79 .48
1.49 .87 .63  .99 .82 .76  1.29 .58 .51  1.21 1.01 .51  1.21 .94 .45
""", sep=" ").reshape(9, 5, 3).transpose(0, 2, 1)
# Fig. 4: the BAR prediction is V-shaped in the normalised score, with its minimum near 0.8.
FOLDS = (0.78, 0.80, 0.82, 0.84)


def rezoug_score(W, v, c):
    """Eq. 1: Senju-Toyoda with profit and weight terms divided by their instance means."""
    e = np.maximum(W.sum(axis=1) - c, 0) @ W
    return (v / v.mean()) / (e / e.mean())


def read_orlib(path):
    """Yields (W, v, c). Format: K, then per instance n m opt, v (n), W (m x n), c (m)."""
    a = np.array(Path(path).read_text().split(), dtype=float).astype(np.int64)
    pos = 1
    for _ in range(a[0]):
        n, m = a[pos:pos + 2]
        v, W, c = np.split(a[pos + 3:pos + 3 + n + m * n + m], [n, n + m * n])
        yield W.reshape(m, n), v, c
        pos += 3 + n + m * n + m
    assert pos == len(a), f"{path}: {len(a) - pos} values left over"


def read_results(path):
    """mkcbres.txt -> ({name: best feasible value}, {name: LP value})."""
    rows = re.findall(r"^\s*(\d+\.\d+-\d+)\s+(\S+)", Path(path).read_text(), re.M)
    half = len(rows) // 2
    return tuple({k: float(x) for k, x in part} for part in (rows[:half], rows[half:]))


def greedy_prefix(scores, W, c):
    """Greedy that stops at the first item that does not fit."""
    order = np.argsort(-scores, kind="stable")
    fits = np.all(np.cumsum(W[:, order], axis=1) <= c[:, None], axis=0)
    x = np.zeros(W.shape[1], dtype=np.int8)
    x[order[fits]] = 1  # loads grow with every item, so fits is a prefix
    return x


def followup(rows, key):
    """Gaps of a greedy key on the 135 instances of the follow-up: class x tightness x instance."""
    return np.array([r[key] for r in rows]).reshape(9, 3, 10)[:, :, :5]


def report_followup(rows):
    print("\nbest of four models (2025) on 135 instances, gap % by tightness 0.25, 0.50, 0.75 | all")
    for name, g in (("best of four", REZOUG_BEST4), ("GAML", REZOUG_GAML)):
        print(name.ljust(20), g.mean((0, 2)).round(2), f"| {g.mean():.2f}")
    for key in ("senju_toyoda", "senju_toyoda_prefix", "lpdual"):
        g = followup(rows, key)
        d = g - REZOUG_BEST4
        new = REZOUG_BEST4 > 0  # a gap of exactly 0 is probably a memorised training instance
        print(key.ljust(20), g.mean((0, 2)).round(2), f"| {g.mean():.2f}; minus best of four {d.mean():+.3f},",
              f"p = {wilcoxon(d.ravel()).pvalue:.1e}, without gaps of 0 {d[new].mean():+.3f},",
              f"p = {wilcoxon(d[new]).pvalue:.1e}; better by > 0.1, within 0.1, worse by > 0.1:",
              *(f"{(d[:, a] < -.1).sum()}/{(abs(d[:, a]) <= .1).sum()}/{(d[:, a] > .1).sum()}" for a in range(3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/orlib"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    best, lp = read_results(args.data / "mkcbres.txt")
    rows = []
    for k, (m, n) in enumerate(CLASSES, 1):
        for i, (W, v, c) in enumerate(read_orlib(args.data / f"mknapcb{k}.txt")):
            name = f"{m}.{n}-{i:02d}"
            x_lp, _ = solve_lp(W, v, c)
            assert W.shape == (m, n) and abs(v @ x_lp / lp[name] - 1) < 1e-6, name
            row = {"name": name, "best": best[name], "lp": lp[name]}
            for key, f in KEYS.items():
                s = f(W, v, c)
                for tag, x in (("", greedy(s, W, c)), ("_prefix", greedy_prefix(s, W, c))):
                    assert np.all(W @ x <= c)
                    row[key + tag] = 100 * (1 - int(v @ x) / best[name])
            for z in FOLDS:
                x = greedy(np.abs(rezoug_score(W, v, c) - z), W, c)
                row[f"fold_{z:.2f}"] = 100 * (1 - int(v @ x) / best[name])
            rows.append(row)
    cols = [key + tag for tag in ("", "_prefix") for key in KEYS]
    cols += [f"fold_{z:.2f}" for z in FOLDS]
    G = np.array([[r[c] for c in cols] for r in rows]).reshape(len(CLASSES), 30, len(cols))
    print("gap to best known, %".ljust(24), *(f"{m}.{n}".rjust(7) for m, n in CLASSES), "    all")
    for j, c in enumerate(cols):
        print(c.ljust(24), *(f"{g:7.2f}" for g in G[:, :, j].mean(1)), f"{G[:, :, j].mean():7.2f}")
    for c, g in REZOUG.items():
        print(f"Rezoug {c}".ljust(24), *(f"{x:7.2f}" for x in g), f"{np.mean(g):7.2f}")
    flat = G.reshape(-1, len(cols))
    d = flat[:, cols.index("senju_toyoda")] - flat[:, cols.index("lpdual")]
    print(f"senju_toyoda - lpdual: mean {d.mean():+.3f} points, lpdual better/worse on "
          f"{(d > 0).sum()}/{(d < 0).sum()} of {len(d)}, Wilcoxon p = {wilcoxon(d).pvalue:.1e}")
    print("\nby tightness, %".ljust(25), "   0.25    0.50    0.75")
    for j, c in enumerate(cols):
        print(c.ljust(24), *(f"{g:7.2f}" for g in G[:, :, j].reshape(-1, 3, 10).mean((0, 2))))
    print("\nn = 500, gap to the optimum in Table 5: Rezoug GPR | plain senju_toyoda")
    value = {r["name"]: (1 - r["senju_toyoda"] / 100) * r["best"] for r in rows}
    for m, (opt, gpr) in REZOUG_GPR_500.items():
        names = [f"{m}.500-{i:02d}" for i in (0, 1, 2, 10, 11, 12, 20, 21, 22)]
        print(f"m={m}", gpr, "|", [round(100 * (1 - value[k] / o), 1) for k, o in zip(names, opt)])
    report_followup(rows)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
