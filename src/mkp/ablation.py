"""Does core-ILP win because of the LP key, or because of any small exact search?

Score ablation: subset_ilp(core=True) as in core_highspy.py, only the item scores change.
  lpdual   x_lp, ties by dual efficiency (the method under test)
  xlp_rand x_lp, ties in random order: LP solution without the dual prices
  scaled, senju_toyoda   classical keys without an LP
  random   uniform scores
Window ablation: start from greedy_lpdual, free M items, solve them exactly, greedy fill.
Only the choice of the M items changes.
  win_lp   the lpdual core window
  win_rand M uniform random items
  lns_rand win_rand repeated, keeping improvements, for the time core lpdual took
One thread, highspy, window ILPs limited to 10 s. Seconds include the key and its LP.
Random methods run DRAWS times per instance and are averaged per instance before testing.

    python -m src.mkp.ablation --data data/mkp/test_n50 5.100 --out results/MKP/ablation.json
    python -m src.mkp.ablation --report results/MKP/ablation.json
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from src.mkp.core_highspy import init_worker
from src.mkp.mkp import (core_start, greedy, load_instance, lp_dual_key, scaled_efficiency,
                         senju_toyoda, solve_highs, solve_lp, subset_ilp)
from src.mkp.orlib import CLASSES, read_orlib, read_results
from src.mkp.time_to_opt import best_seen, value_at

KEYS = ("lpdual", "xlp_rand", "scaled", "senju_toyoda", "random")
WINDOWS = ("win_lp", "win_rand", "lns_rand")
RANDOM = ("xlp_rand", "random", "win_rand", "lns_rand")
ORLIB, RUNS = Path("data/orlib"), Path("results/MKP")


def score(name, W, v, c, rng):
    if name == "random":
        return rng.random(len(v))
    if name == "xlp_rand":  # noise below the 1e-9 rounding of lp_dual_key only breaks ties
        return np.round(solve_lp(W, v, c)[0], 9) + 1e-10 * rng.random(len(v))
    return {"lpdual": lp_dual_key, "scaled": scaled_efficiency, "senju_toyoda": senju_toyoda}[name](W, v, c)


def free_items(x0, idx, order, W, v, c, limit=10.0):
    """Re-optimise the items idx exactly with the rest fixed at x0, then greedy fill in order."""
    x = x0.copy()
    x[idx] = 0
    x[idx] = solve_highs(W[:, idx], v[idx], c - W @ x, limit)[0]
    load = W @ x
    for i in order:
        if not x[i] and np.all(load + W[:, i] <= c):
            x[i] = 1
            load += W[:, i]
    return x


def window(name, W, v, c, M, rng, budget):
    """Returns (x, number of window ILPs)."""
    t = time.perf_counter()
    order = np.argsort(-lp_dual_key(W, v, c), kind="stable")
    x = greedy(None, W, c, order)
    if name == "win_lp":
        s = core_start(order, W, c, M)
        return free_items(x, order[s:s + M], order, W, v, c), 1
    if name == "win_rand":
        return free_items(x, rng.choice(len(v), M, replace=False), order, W, v, c), 1
    k = 0
    while (left := budget - (time.perf_counter() - t)) > 0:
        y = free_items(x, rng.choice(len(v), M, replace=False), order, W, v, c, min(left, 10.0))
        x, k = (y if v @ y > v @ x else x), k + 1
    return x, k


def run_instance(task, sizes, draws):
    """{method+M: [[seconds, value, window ILPs], ... one per draw]}; greedy_{key} has no M."""
    seed, (W, v, c) = task
    rng = np.random.default_rng([0, seed])
    row = {}

    def rec(name, fn):
        t = time.perf_counter()
        x, k = fn()
        dt = time.perf_counter() - t
        assert np.all(W @ x <= c), f"{name}: infeasible"
        row.setdefault(name, []).append([dt, int(v @ x), k])
        return dt

    for key in KEYS:
        for _ in range(draws if key in RANDOM else 1):
            rec(f"greedy_{key}", lambda: (greedy(score(key, W, v, c, rng), W, c), 0))
    for M in sizes:
        for key in KEYS:
            for _ in range(draws if key in RANDOM else 1):
                rec(f"{key}{M}", lambda: (subset_ilp(score(key, W, v, c, rng), W, v, c, top_m=M,
                                                     core=True, solver=solve_highs), 1))
        budget = row[f"lpdual{M}"][0][0]
        for name in WINDOWS:
            for _ in range(draws if name in RANDOM else 1):
                rec(f"{name}{M}", lambda: window(name, W, v, c, M, rng, budget))
    return row


def load(name):
    """Instances and reference values of a generated directory or an OR-Library class."""
    if Path(name).is_dir():
        a = [load_instance(f) for f in sorted(Path(name).glob("*.npz"))]
        return [x[:3] for x in a], [x[4] for x in a]
    k = CLASSES.index(tuple(map(int, name.split(".")))) + 1
    best = read_results(ORLIB / "mkcbres.txt")[0]
    return list(read_orlib(ORLIB / f"mknapcb{k}.txt")), [best[f"{name}-{i:02d}"] for i in range(30)]


def col(rows, name, j):
    """Mean over draws of column j, per instance."""
    return np.array([np.mean([d[j] for d in r[name]]) for r in rows])


def report(name, rows, best):
    """HiGHS columns: first saved time_to_opt.py run of the class, value held at the method's time."""
    runs = [[r[f"{name}-{i:02d}"] for i in range(len(rows))] for f in sorted(RUNS.glob(f"time_to_opt_{name}_r*.json"))
            for r in [json.loads(f.read_text())]] if not Path(name).is_dir() else []
    for r in runs:
        best = best_seen(r, best)
    opt = np.array([max(b, *(d[1] for m in r.values() for d in m)) for r, b in zip(rows, best)])

    def versus(a, b):
        d = np.round(a - b, 6)
        return f"{(d > 0).sum():3}/{(d < 0).sum():<3} {wilcoxon(d).pvalue if d.any() else 1.0:7.0e}"

    print(f"\n== {name}, {len(rows)} instances")
    print("greedy gap% | " + "  ".join(f"{k} {100 * (1 - col(rows, f'greedy_{k}', 1) / opt).mean():.3f}" for k in KEYS))
    print("method             s   gap%  ILPs | reference better/worse, p (lpdual; win_lp for random windows) | "
          "HiGHS warm gap% same time, method better/worse, p")
    for M in [int(k[6:]) for k in rows[0] if k.startswith("lpdual")]:
        for m in KEYS + WINDOWS:
            val = col(rows, f"{m}{M}", 1) / opt
            ref = col(rows, f"{'win_lp' if m in ('win_rand', 'lns_rand') else 'lpdual'}{M}", 1) / opt
            line = (f"{m + str(M):15}{col(rows, f'{m}{M}', 0).mean():6.3f} {100 * (1 - val).mean():7.4f} "
                    f"{col(rows, f'{m}{M}', 2).mean():5.0f} | {versus(ref, val)}")
            if runs:
                hi = np.array([np.mean([value_at(h["warm"]["trace"], d[0]) for d in r[f"{m}{M}"]])
                               for r, h in zip(rows, runs[0])]) / opt
                line += (f" | {100 * (1 - hi).mean():7.4f} {versus(val, hi)}" if hi.all()
                         else f" | no solution yet on {(hi == 0).sum()}")
            print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[], help="instance directories or OR-Library classes such as 5.100")
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 20])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--count", type=int, help="only COUNT instances, evenly spaced")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path, nargs="+", help="only report saved runs")
    args = ap.parse_args()
    for f in args.report or []:
        for name, rows in json.loads(f.read_text()).items():
            report(name, rows, load(name)[1])
    out = {}
    with Pool(args.workers, init_worker, ([],)) as pool:
        for name in args.data:
            insts, best = load(name)
            tasks = list(enumerate(insts))
            if args.count:
                pick = np.linspace(0, len(insts) - 1, args.count).astype(int)
                tasks = [tasks[i] for i in pick]
            t = time.perf_counter()
            out[name] = pool.map(partial(run_instance, sizes=args.windows, draws=args.draws), tasks, chunksize=1)
            print(f"{name}: {time.perf_counter() - t:.0f} s")
            if args.out:
                args.out.write_text(json.dumps(out))
            if not args.count:
                report(name, out[name], best)
            else:
                for k in out[name][0]:
                    print(f"  {k:18} {col(out[name], k, 0).mean():7.3f} s")


if __name__ == "__main__":
    main()
