"""Classical greedy keys on the 270 Chu & Beasley OR-Library MKP instances.

Rezoug et al. (2022) learn item scores from one feature, the Senju-Toyoda score, and
report gaps without the plain greedy on that score. This script measures the plain greedy.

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
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
