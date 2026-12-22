"""Core-ILP against full HiGHS at equal time: highspy, one thread, on both sides.

Per instance and window size M it runs core{M}, then full{M} (cold) and warm{M}
(started from greedy_lpdual) with exactly the time core{M} took. warm@{B} gives the
warm-started solver a fixed budget of B ms. The actual time of every run is saved.
Workers take whole instances, so every paired comparison stays inside one process.

  python -m src.mkp.core_highspy --test_dirs data/mkp/test_n50 data/mkp/test_n100
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.mkp.anytime import warm
from src.mkp.evaluate import paired
from src.mkp.mkp import load_instance, lp_dual_key, solve_highs, subset_ilp


def core(W, v, c, M):
    return subset_ilp(lp_dual_key(W, v, c), W, v, c, top_m=M, core=True, solver=solve_highs)


def run_instance(path: Path, windows: list, budget_ms: list) -> dict:
    W, v, c, _, opt = load_instance(path)
    row = {}

    def rec(name, fn):
        t = time.perf_counter()
        x = fn()
        dt = time.perf_counter() - t
        row[name], row[f"{name}:ms"] = float(v @ x) / opt, dt * 1e3
        return dt

    for M in windows:
        t = rec(f"core{M}", lambda: core(W, v, c, M))
        rec(f"full{M}", lambda: solve_highs(W, v, c, t)[0])
        rec(f"warm{M}", lambda: warm(W, v, c, t))
    for b in budget_ms:
        rec(f"warm@{b}", lambda: warm(W, v, c, b / 1000))
    return row


def run_dir(d: Path, windows: list, budget_ms: list, count: int | None = None, workers: int = 1) -> dict:
    files = sorted(d.glob("*.npz"))[:count]
    with Pool(workers) as pool:
        rows = pool.map(partial(run_instance, windows=windows, budget_ms=budget_ms), files, chunksize=1)
    return {k: [r[k] for r in rows] for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 20, 25, 30])
    ap.add_argument("--budget_ms", type=int, nargs="*", default=[20, 50, 100, 200, 500, 1000, 2000])
    ap.add_argument("--count", type=int, help="only the first COUNT instances")
    ap.add_argument("--workers", type=int, default=4, help="parallel instances; keep below the physical cores")
    ap.add_argument("--out", type=Path, default=Path("results/MKP/core_highspy.json"))
    args = ap.parse_args()
    out = {}
    for d in args.test_dirs:
        out[str(d)] = rows = run_dir(d, args.windows, args.budget_ms, args.count, args.workers)
        print(f"== {d}")
        for k in (k for k in rows if not k.endswith(":ms")):
            print(f"  {k:10} ratio {np.mean(rows[k]):.5f}  ms {np.mean(rows[k + ':ms']):8.1f}")
        for M in args.windows:
            for b in (f"full{M}", f"warm{M}"):
                s = paired(rows[f"core{M}"], rows[b])
                print(f"  core{M} vs {b}  {s['diff']:+.5f}  win {s['win']:.3f}  lose {s['lose']:.3f}  p {s['p']:.2g}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
