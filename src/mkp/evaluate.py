"""Compare MKP heuristics and trained GNNs against the stored optimum.

Baselines: greedy by scaled efficiency, greedy by LP-dual efficiency,
LP + subset ILP (exact ILP on top-M items by x_lp, then greedy fill),
dual + core ILP (M-item window around the dual-greedy split point), and
HiGHS stopped at a time budget (best incumbent).
For each model: greedy by prob, prob + subset ILP, prob + core ILP, and how close the model
is to the baselines (Spearman vs dual efficiency and vs x_lp, identical-solution
rate vs dual greedy).

Usage:
  python -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 \
      --models gnn=results/MKP/gnn.pt gnn_lp=results/MKP/gnn_lp.pt --top_m 30
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from src.mkp.gnn import featurize, load_model, predict
from src.mkp.mkp import (dual_efficiency, greedy, load_instance, scaled_efficiency,
                         solve_exact, solve_lp, subset_ilp)


def timed(rows, name, fn):
    t0 = time.perf_counter()
    out = fn()
    rows[f"{name}:ms"].append((time.perf_counter() - t0) * 1000)
    return out


def evaluate_dir(d: Path, models: dict, top_m: int, budget_ms: list, device) -> dict:
    rows = defaultdict(list)
    for f in sorted(d.glob("instance_*.npz")):
        W, v, c, _, opt = load_instance(f)
        def r(x):
            assert np.all(W @ x <= c), f"infeasible solution on {f.name}"
            return v @ x / opt

        rows["greedy_se"].append(r(timed(rows, "greedy_se", lambda: greedy(scaled_efficiency(W, v, c), W, c))))
        x_dual = timed(rows, "greedy_dual", lambda: greedy(dual_efficiency(W, v, c), W, c))
        dual = dual_efficiency(W, v, c)
        rows["greedy_dual"].append(r(x_dual))
        x_lp = solve_lp(W, v, c)[0]
        for b in budget_ms:
            rows[f"highs@{b}ms"].append(r(timed(rows, f"highs@{b}ms",
                                                lambda: solve_exact(W, v, c, b / 1000)[0])))
        rows[f"lp+sub{top_m}"].append(r(timed(rows, f"lp+sub{top_m}",
                                              lambda: subset_ilp(solve_lp(W, v, c)[0], W, v, c, top_m))))
        rows[f"dual+core{top_m}"].append(r(timed(rows, f"dual+core{top_m}",
                                                 lambda: subset_ilp(dual_efficiency(W, v, c), W, v, c, top_m, core=True))))
        for name, (model, lp_feats) in models.items():
            p = timed(rows, name, lambda: predict(model, featurize(W, v, c, lp_feats), device))
            x = greedy(p, W, c)
            rows[name].append(r(x))
            rows[f"{name}+sub{top_m}"].append(r(timed(rows, f"{name}+sub{top_m}",
                                                      lambda: subset_ilp(p, W, v, c, top_m))))
            rows[f"{name}+core{top_m}"].append(r(timed(rows, f"{name}+core{top_m}",
                                                       lambda: subset_ilp(p, W, v, c, top_m, core=True))))
            rows[f"{name}:same_as_dual"].append(float(np.array_equal(x, x_dual)))
            rows[f"{name}:beats_dual"].append(float(v @ x > v @ x_dual))
            rows[f"{name}:loses_dual"].append(float(v @ x < v @ x_dual))
            rows[f"{name}:rho_dual"].append(spearmanr(p, dual)[0])
            rows[f"{name}:rho_xlp"].append(spearmanr(p, x_lp)[0])
    # model+sub time includes the model scoring step
    for name in models:
        for proc in ("sub", "core"):
            rows[f"{name}+{proc}{top_m}:ms"] = list(np.add(rows[f"{name}+{proc}{top_m}:ms"], rows[f"{name}:ms"]))
    return {k: float(np.mean(x)) for k, x in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--models", nargs="*", default=[], help="name=checkpoint.pt")
    ap.add_argument("--top_m", type=int, default=30)
    ap.add_argument("--budget_ms", type=int, nargs="+", default=[10, 50, 200],
                    help="time limits for the truncated HiGHS baseline")
    ap.add_argument("--out", type=Path, default=Path("results/MKP/eval.json"))
    args = ap.parse_args()

    device = torch.device("cpu")  # per-instance inference; fair timing vs CPU baselines
    models = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        models[name] = load_model(path, device)

    out = {}
    for d in args.test_dirs:
        res = evaluate_dir(d, models, args.top_m, args.budget_ms, device)
        meta = json.loads((d / "meta.json").read_text())
        res["exact:ms"] = meta["solve_time_median_s"] * 1000
        res["exact:unproven"] = meta["unproven"]
        out[str(d)] = res
        print(f"\n== {d}")
        for k, val in res.items():
            print(f"  {k:28} {val:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
