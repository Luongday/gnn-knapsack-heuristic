"""Generate an MKP dataset solved to optimality with HiGHS, or near it with --core_labels.

Usage:
  python -m src.mkp.generate data/mkp/train --count 1000 --n 50 --m 5 \
      --tightness 0.25 0.5 0.75 --seed 0 --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.mkp.ablation import free_items
from src.mkp.mkp import (core_start, generate_instance, greedy, lp_dual_key, save_instance,
                         solve_exact, solve_highs, subset_ilp)


def core_solution(W, v, c, limit=10.0):
    """Near-optimal x where the full ILP is too slow: lpdual core-ILP with M = 30, then the 40-item
    window of that solution solved again. Items outside the windows follow the lpdual order."""
    key = lp_dual_key(W, v, c)
    x = subset_ilp(key, W, v, c, top_m=30, time_limit=limit, core=True, solver=solve_highs)
    order = np.argsort(-key, kind="stable")
    s = core_start(order, W, c, 40)
    y = free_items(x, order[s:s + 40], order, W, v, c, limit)
    return y if v @ y > v @ x else x


def _make(job):
    idx, out_dir, n, m, tightness, seed, time_limit, highspy, core = job
    rng = np.random.default_rng([seed, idx])
    W, v, c = generate_instance(n, m, tightness[idx % len(tightness)], rng)
    t0 = time.perf_counter()
    if core:
        x = core_solution(W, v, c)
        opt, proven = int(v @ x), False
    elif highspy:
        x, opt, proven = solve_highs(W, v, c, time_limit, x0=greedy(lp_dual_key(W, v, c), W, c))
    else:
        x, opt, proven = solve_exact(W, v, c, time_limit=time_limit)
    save_instance(Path(out_dir) / f"instance_{idx:04d}.npz", W, v, c, x, opt, proven)
    return proven, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--tightness", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time_limit", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--highspy", action="store_true",
                    help="warm-started single-thread highspy, faster than scipy; same optimum")
    ap.add_argument("--core_labels", action="store_true",
                    help="near-optimal labels from two core ILPs of at most 10 s; ignores --time_limit")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(args.out_dir), args.n, args.m, args.tightness, args.seed, args.time_limit,
             args.highspy, args.core_labels)
            for i in range(args.count)]
    t0 = time.perf_counter()
    proven, times = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, (p, t) in enumerate(pool.map(_make, jobs, chunksize=4), 1):
            proven.append(p)
            times.append(t)
            if k % 100 == 0:
                print(f"[{k}/{args.count}] {time.perf_counter() - t0:.0f}s", flush=True)

    meta = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "generator": "Chu-Beasley",
            "solver": ("lpdual core, not proven" if args.core_labels else
                       "HiGHS (highspy)" if args.highspy else "HiGHS (scipy.optimize.milp)"),
            "unproven": int(len(proven) - sum(proven)),
            "solve_time_median_s": float(np.median(times)),
            "solve_time_max_s": float(np.max(times))}
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
