"""Core-ILP against full HiGHS at equal time: highspy, one thread, on both sides.

Per instance and window size M it runs core{M}, then full{M} (cold) and warm{M}
(started from greedy_lpdual) with exactly the time core{M} took. warm@{B} gives the
warm-started solver a fixed budget of B ms, full@{B} the cold one. {model}+core{M} takes
the window from a GNN's scores; its time includes features (one LP) and inference.
{model}+warm{M} is the warm-started solver with the time {model}+core{M} took.
The actual time of every run is saved. Workers take whole instances, so every paired
comparison stays inside one process.

  python -m src.mkp.core_highspy --test_dirs data/mkp/test_n50 data/mkp/test_n100 \
      --models gnn_lp=results/MKP/gnn_lp.pt --out results/MKP/core_highspy_r1.json
  python -m src.mkp.core_highspy --out results/MKP/core_highspy_r1.json --plot docs/mkp_anytime.png
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from src.mkp.anytime import plot_dirs, warm
from src.mkp.evaluate import paired
from src.mkp.gnn import featurize, load_model, predict
from src.mkp.mkp import greedy, load_instance, lp_dual_key, solve_highs, subset_ilp

MODELS = {}  # name -> (model, lp_feats), filled once per worker
CPU = torch.device("cpu")


def init_worker(specs: list) -> None:
    """Load models, then run every code path once so imports are not timed."""
    torch.set_num_threads(1)
    MODELS.clear()
    MODELS.update((name, load_model(path, CPU)) for name, path in specs)
    W, v = np.random.default_rng(0).integers(1, 1000, (5, 20)), np.arange(1, 21)
    c = W.sum(axis=1) // 2
    core(W, v, c, 5)
    warm(W, v, c, 1.0)
    for m in MODELS.values():
        model_core(m, W, v, c, 5)


def core(W, v, c, M):
    return subset_ilp(lp_dual_key(W, v, c), W, v, c, top_m=M, core=True, solver=solve_highs)


def model_core(m, W, v, c, M):
    model, lp_feats = m
    p = predict(model, featurize(W, v, c, lp_feats), CPU)
    return subset_ilp(p, W, v, c, top_m=M, core=True, solver=solve_highs)


def run_instance(path: Path, windows: list, budget_ms: list) -> dict:
    W, v, c, _, opt = load_instance(path)
    row = {}

    def rec(name, fn):
        t = time.perf_counter()
        x = fn()
        dt = time.perf_counter() - t
        assert np.all(W @ x <= c), f"{name}: infeasible solution on {path.name}"
        row[name], row[f"{name}:ms"] = float(v @ x) / opt, dt * 1e3
        return dt

    rec("greedy", lambda: greedy(lp_dual_key(W, v, c), W, c))
    for M in windows:
        t = rec(f"core{M}", lambda: core(W, v, c, M))
        rec(f"full{M}", lambda: solve_highs(W, v, c, t)[0])
        rec(f"warm{M}", lambda: warm(W, v, c, t))
        for name, m in MODELS.items():
            t = rec(f"{name}+core{M}", lambda: model_core(m, W, v, c, M))
            rec(f"{name}+warm{M}", lambda: warm(W, v, c, t))
    for b in budget_ms:
        rec(f"warm@{b}", lambda: warm(W, v, c, b / 1000))
        rec(f"full@{b}", lambda: solve_highs(W, v, c, b / 1000)[0])
    return row


def run_dir(d: Path, windows: list, budget_ms: list, count: int | None = None, workers: int = 1,
            models: list = ()) -> dict:
    files = sorted(d.glob("*.npz"))[:count]
    with Pool(workers, init_worker, (list(models),)) as pool:
        rows = pool.map(partial(run_instance, windows=windows, budget_ms=budget_ms), files, chunksize=1)
    return {k: [r[k] for r in rows] for k in rows[0]}


def summary(rows: dict) -> dict:
    """Mean ratio and ms, with the method names anytime.plot_dirs groups by."""
    def label(k):
        if k == "greedy":
            return "greedy_lpdual"
        if k.startswith("core"):
            return f"lpdual+{k}"
        return f"{k}ms".replace("full@", "highs@").replace("warm@", "highs_warm@") if "@" in k else k
    return {label(k): {"ratio": float(np.mean(rows[k])), "ms": float(np.mean(rows[f"{k}:ms"]))}
            for k in rows if not k.endswith(":ms") and (k == "greedy" or "@" in k or "core" in k)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=[], help="name=checkpoint.pt")
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 20, 25, 30])
    ap.add_argument("--budget_ms", type=int, nargs="*", default=[20, 50, 100, 200, 500, 1000, 2000])
    ap.add_argument("--count", type=int, help="only the first COUNT instances")
    ap.add_argument("--workers", type=int, default=4, help="parallel instances; keep below the physical cores")
    ap.add_argument("--out", type=Path, default=Path("results/MKP/core_highspy.json"))
    ap.add_argument("--plot", type=Path, help="write a ratio-vs-time figure from --out")
    args = ap.parse_args()
    if args.test_dirs:
        run(args)
    if args.plot:
        plot_dirs([(d, summary(r)) for d, r in json.loads(args.out.read_text()).items()], args.plot)


def run(args) -> None:
    models = [tuple(s.split("=", 1)) for s in args.models]
    out = {}
    for d in args.test_dirs:
        out[str(d)] = rows = run_dir(d, args.windows, args.budget_ms, args.count, args.workers, models)
        print(f"== {d}")
        for k in (k for k in rows if not k.endswith(":ms")):
            print(f"  {k:16} ratio {np.mean(rows[k]):.5f}  ms {np.mean(rows[k + ':ms']):8.1f}")
        for M in args.windows:
            pairs = [(f"core{M}", f"full{M}"), (f"core{M}", f"warm{M}")]
            pairs += [(f"{name}+core{M}", b) for name, _ in models for b in (f"core{M}", f"{name}+warm{M}")]
            for a, b in pairs:
                s = paired(rows[a], rows[b])
                print(f"  {a} vs {b}  {s['diff']:+.5f}  win {s['win']:.3f}  lose {s['lose']:.3f}  p {s['p']:.2g}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
