"""Ratio vs time for MKP: where each method sits on the anytime curve.

Per instance it runs
  - greedy_lpdual and each model's greedy (the fast end of the curve),
  - highs@B ms for every budget B (HiGHS' own anytime curve),
  - lpdual+coreM and model+coreM for every window size M,
  - highs=lpdual+coreM: HiGHS given exactly the time lpdual+coreM took on that
    instance, so core-ILP and HiGHS are compared at equal time, instance by instance.
With --warm, HiGHS (through highspy) also starts from the greedy_lpdual solution:
  - highs_warm@B ms, and highs_warm=lpdual+coreM at the core-ILP's time; the greedy
    time counts toward the limit,
  - hpy=lpdual+coreM: the same highspy call without the start (checks highspy vs scipy).
The core window is still solved with scipy, so use core_highspy.py for a fair
core-ILP vs highspy comparison.
Per-instance ratios and times are saved; the summary prints mean ratio, mean and
p95 ms, and paired stats (core-ILP vs time-matched HiGHS, model vs lpdual per M).

Usage:
  python -m src.mkp.anytime --test_dirs data/mkp/test_n50 \
      --models gnn_lp=results/MKP/gnn_lp.pt --out results/MKP/anytime_n50.json
  python -m src.mkp.anytime --plot docs/mkp_anytime.png \
      --inputs results/MKP/anytime_n50.json results/MKP/anytime_n100.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.mkp.evaluate import paired, timed
from src.mkp.gnn import featurize, load_model, predict
from src.mkp.mkp import greedy, load_instance, lp_dual_key, solve_exact, solve_highs, subset_ilp


def warm(W, v, c, limit_s: float):
    """greedy_lpdual, then HiGHS from that solution for what is left of limit_s."""
    t0 = time.perf_counter()
    x0 = greedy(lp_dual_key(W, v, c), W, c)
    return solve_highs(W, v, c, limit_s - (time.perf_counter() - t0), x0)[0]


def run_dir(d: Path, models: dict, windows: list, budget_ms: list, device, warm_start=False) -> dict:
    rows = defaultdict(list)
    for f in sorted(d.glob("instance_*.npz")):
        W, v, c, _, opt = load_instance(f)
        def r(x):
            assert np.all(W @ x <= c), f"infeasible solution on {f.name}"
            return v @ x / opt

        rows["greedy_lpdual"].append(r(timed(rows, "greedy_lpdual", lambda: greedy(lp_dual_key(W, v, c), W, c))))
        for b in budget_ms:
            rows[f"highs@{b}ms"].append(r(timed(rows, f"highs@{b}ms", lambda: solve_exact(W, v, c, b / 1000)[0])))
            if warm_start:
                rows[f"highs_warm@{b}ms"].append(r(timed(rows, f"highs_warm@{b}ms", lambda: warm(W, v, c, b / 1000))))
        for M in windows:
            name = f"lpdual+core{M}"
            rows[name].append(r(timed(rows, name, lambda: subset_ilp(lp_dual_key(W, v, c), W, v, c, M, core=True))))
            t = rows[f"{name}:ms"][-1] / 1000
            rows[f"highs={name}"].append(r(timed(rows, f"highs={name}", lambda: solve_exact(W, v, c, t)[0])))
            if warm_start:
                rows[f"highs_warm={name}"].append(r(timed(rows, f"highs_warm={name}", lambda: warm(W, v, c, t))))
                rows[f"hpy={name}"].append(r(timed(rows, f"hpy={name}", lambda: solve_highs(W, v, c, t)[0])))
        for mname, (model, lp_feats) in models.items():
            p = timed(rows, mname, lambda: predict(model, featurize(W, v, c, lp_feats), device))
            t_model = rows[f"{mname}:ms"][-1]
            rows[mname].append(r(greedy(p, W, c)))
            for M in windows:
                name = f"{mname}+core{M}"
                rows[name].append(r(timed(rows, name, lambda: subset_ilp(p, W, v, c, M, core=True))))
                rows[f"{name}:ms"][-1] += t_model  # include model + LP time
    methods = [k for k in rows if ":" not in k]
    summary = {k: {"ratio": float(np.mean(rows[k])), "ms": float(np.mean(rows[f"{k}:ms"])),
                   "ms_p95": float(np.percentile(rows[f"{k}:ms"], 95))} for k in methods}
    pairs = {}
    for M in windows:
        pairs[f"lpdual+core{M} vs highs=lpdual+core{M}"] = paired(rows[f"lpdual+core{M}"], rows[f"highs=lpdual+core{M}"])
        if warm_start:
            pairs[f"lpdual+core{M} vs highs_warm=lpdual+core{M}"] = paired(rows[f"lpdual+core{M}"], rows[f"highs_warm=lpdual+core{M}"])
            pairs[f"highs_warm=lpdual+core{M} vs hpy=lpdual+core{M}"] = paired(rows[f"highs_warm=lpdual+core{M}"], rows[f"hpy=lpdual+core{M}"])
        for mname in models:
            pairs[f"{mname}+core{M} vs lpdual+core{M}"] = paired(rows[f"{mname}+core{M}"], rows[f"lpdual+core{M}"])
    return {"summary": summary, "paired": pairs,
            "per_instance": {k: [float(t) for t in x] for k, x in rows.items()}}


def plot(inputs: list, out: Path) -> None:
    plot_dirs([(d, res["summary"]) for p in inputs for d, res in json.loads(Path(p).read_text()).items()], out)


def plot_dirs(dirs: list, out: Path) -> None:
    """dirs: [(test dir, {method: {"ratio", "ms"}})], methods named as in run_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(dirs), figsize=(6 * len(dirs), 4.5), squeeze=False)
    for ax, (d, s) in zip(axes[0], dirs):
        gap = lambda k: max(1 - s[k]["ratio"], 1e-5)  # ratios can exceed 1 by solver tolerance
        groups = defaultdict(list)
        for k in s:
            if k.startswith("highs@"):
                groups["HiGHS (budget)"].append(k)
            elif k.startswith("highs_warm@"):
                groups["HiGHS warm start (budget)"].append(k)
            elif "+core" in k and "=" not in k:
                groups[k.split("+core")[0] + "+core (M)"].append(k)
        for label, keys in groups.items():
            keys.sort(key=lambda k: s[k]["ms"])
            ax.plot([s[k]["ms"] for k in keys], [gap(k) for k in keys], "o-", label=label)
            if label.endswith("(M)"):
                for k in keys:
                    ax.annotate(k.split("+core")[1], (s[k]["ms"], gap(k)), fontsize=7,
                                textcoords="offset points", xytext=(3, 3))
        greedy_keys = [k for k in s if "+" not in k and "@" not in k and "=" not in k]
        ax.scatter([s[k]["ms"] for k in greedy_keys], [gap(k) for k in greedy_keys], marker="x",
                   color="k", label="greedy")
        for j, k in enumerate(greedy_keys):  # alternate label side so close points stay readable
            ax.annotate(k, (s[k]["ms"], gap(k)), fontsize=7, textcoords="offset points",
                        xytext=(3, -10 if j % 2 else 5))
        ax.set(xscale="log", yscale="log", xlabel="mean ms / instance (CPU)",
               ylabel="1 - ratio (mean gap to optimum)", title=Path(d).name)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=[], help="name=checkpoint.pt")
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 15, 20, 25, 30])
    ap.add_argument("--budget_ms", type=int, nargs="+", default=[5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ap.add_argument("--warm", action="store_true", help="add HiGHS warm-started from greedy_lpdual (needs highspy)")
    ap.add_argument("--out", type=Path, default=Path("results/MKP/anytime.json"))
    ap.add_argument("--plot", type=Path, help="write a ratio-vs-time figure")
    ap.add_argument("--inputs", type=Path, nargs="*", help="JSON files to plot (default: --out)")
    args = ap.parse_args()

    if args.test_dirs:
        device = torch.device("cpu")
        torch.set_num_threads(1)  # same conditions as evaluate.py
        models = {}
        for spec in args.models:
            name, path = spec.split("=", 1)
            models[name] = load_model(path, device)
        out = {}
        for d in args.test_dirs:
            out[str(d)] = res = run_dir(d, models, args.windows, args.budget_ms, device, args.warm)
            print(f"\n== {d}")
            for k, st in sorted(res["summary"].items(), key=lambda kv: kv[1]["ms"]):
                print(f"  {k:28} ratio {st['ratio']:.5f}  ms {st['ms']:8.1f}  p95 {st['ms_p95']:8.1f}")
            for k, st in res["paired"].items():
                print(f"  {k:44} diff {st['diff']:+.5f}  win {st['win']:.3f}  lose {st['lose']:.3f}  p {st['p']:.3g}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
    if args.plot:
        plot(args.inputs or [args.out], args.plot)


if __name__ == "__main__":
    main()
