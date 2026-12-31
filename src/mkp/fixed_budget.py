"""gnn_lp against lpdual with one fixed time budget for both keys, on new test sets.

The equal-time run of gnn_orlib.py capped lpdual at the time gnn_lp took, and its outcome
depends on which side is capped. Here neither key sets the time of the other. Both use the same
loop: greedy, then core-ILP on windows of 30, 40, 50, ... items until 95% of the budget is
used. The best solution counts. The time includes the LP, the features and the network.

Fixed before the run (2026-12-31), after seeing the OR-Library results:
- data: 200 new instances per class, n = 100, 250, 500 and m = 10, 30 (seed 1000 * m + n of
  src.mkp.generate, --highspy --time_limit 0.8);
- models: gnn_lp trained on n = 50 with the same m, training seeds 0 to 4, no selection;
- budget: 2 s for m = 10 and 5 s for m = 30, about the mean time of gnn_lp with M = 30 on OR-Library;
- test: gap averaged over the five seeds per instance, two-sided Wilcoxon against lpdual, one
  test per class, Bonferroni over the six classes (0.05/6 = 0.0083). The mean difference
  and its 95% interval are reported for every class, whatever p is;
- reference: best value seen by any method or by the generator, because the optima are not proven.
Everything else in the saved steps (single windows, single seeds, pooled classes) is exploratory.

Second run, m = 10 only, fixed on 2026-12-31 before its training and after seeing the first run.
In the first run gnn_lp was worse at n = 250 and 500, but mostly because of two of the five
training seeds. Question: does the result hold for the training procedure, not only for those models?
- models: ten new training seeds, 5 to 14, same data and settings, no selection, none dropped;
- data: 200 new instances per class, n = 100, 250, 500 (generator seed 1000 * m + n + 1);
- budget: 2 s, same loop;
- test: mean difference per training seed (over instances), two-sided one-sample t-test over the ten
  seeds, Bonferroni over the three classes (0.05/3 = 0.0167). The instance-level Wilcoxon of the first
  run is reported next to it. The five old models are not pooled with the new ones.

Third run, m = 10 only, fixed on 2026-12-31 before its training and after seeing the first two runs.
All models so far were trained on n = 50. Question: does the loss of gnn_lp come from that size?
- models: ten training seeds, 0 to 9, trained on 1000 instances with n = 250 (generator seed 250,
  validation seed 251, 200 instances), otherwise the same settings, no selection, none dropped;
- labels: generate --core_labels, near-optimal and not proven, built from the lpdual order;
- data: the three test sets of the second run, so that both training sizes share instances;
- budget: 2 s, same loop; lpdual is run again next to the new models;
- main test: as in the second run, gnn_lp trained on n = 250 against lpdual, t-test over the ten
  seeds, threshold 0.05/3 = 0.0167;
- second test: mean gap per seed, ten seeds trained on n = 250 against the ten seeds of the second run,
  two-sided Welch t-test, same threshold. The two runs are separate, so the change of lpdual between them is
  reported as the size of the run-to-run noise.

    python -m src.mkp.fixed_budget --data data/mkp/test_n100_m30 --budget 5 --out F \\
        --models gnn_lp_s0=results/MKP/gnn_lp_m30_s0.pt ...
    python -m src.mkp.fixed_budget --report F ...
    python -m src.mkp.fixed_budget --report F --against G   # second test of the third run
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import t as student, ttest_1samp, ttest_ind, wilcoxon

from src.mkp.ablation import load
from src.mkp.core_highspy import CPU, MODELS, init_worker
from src.mkp.gnn import featurize, predict
from src.mkp.mkp import greedy, lp_dual_key, solve_highs, subset_ilp


def anytime(key, W, v, c, budget, M=30):
    """[[window size (0 = greedy), seconds since the start, best value so far], ...]"""
    t0 = time.perf_counter()
    s = key(W, v, c)
    best, size, steps = int(v @ greedy(s, W, c)), 0, []
    while True:
        steps.append([size, time.perf_counter() - t0, best])
        if steps[-1][1] >= 0.95 * budget or size == len(v):
            return steps
        size = min(size + 10 if size else M, len(v))
        x = subset_ilp(s, W, v, c, top_m=size, time_limit=budget - (time.perf_counter() - t0),
                       core=True, solver=solve_highs)
        assert np.all(W @ x <= c), f"window {size}: infeasible"
        best = max(best, int(v @ x))


def run_instance(inst, budget):
    keys = {"lpdual": lp_dual_key,
            **{name: (lambda W, v, c, m=m, lp=lp: predict(m, featurize(W, v, c, lp), CPU))
               for name, (m, lp) in MODELS.items()}}
    return {name: anytime(key, *inst, budget) for name, key in keys.items()}


def report(name, rows, best):
    """Print one class; returns gap lpdual - gap gnn_lp per instance (positive: gnn_lp better)."""
    opt = np.array([max(b, *(s[-1][2] for s in r.values())) for r, b in zip(rows, best)])
    seeds = [s for s in rows[0] if s != "lpdual"]
    gap = {s: 100 * (1 - np.array([r[s][-1][2] for r in rows]) / opt) for s in rows[0]}
    sec = {s: np.mean([r[s][-1][1] for r in rows]) for s in rows[0]}
    model = np.mean([gap[s] for s in seeds], axis=0)
    d = np.round(gap["lpdual"] - model, 9)
    per_seed = [(gap["lpdual"] - gap[s]).mean() for s in seeds]
    half = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    print(f"{name}: {len(d)} instances, {sec['lpdual']:.2f} s against {np.mean([sec[s] for s in seeds]):.2f} s, "
          f"gap lpdual {gap['lpdual'].mean():.4f} gnn_lp {model.mean():.4f}, difference {d.mean():+.4f} "
          f"+- {half:.4f}, gnn_lp better/worse {(d > 0).sum()}/{(d < 0).sum()}, "
          f"p {wilcoxon(d).pvalue if d.any() else 1.0:.2g}, "
          f"p over seeds {ttest_1samp(per_seed, 0).pvalue:.2g}; per seed "
          + " ".join(f"{x:+.4f}" for x in per_seed), flush=True)
    return d


def compare(name, new, old, best):
    """Two runs on the same instances: mean gap per training seed, two-sided Welch t-test.

    Positive differences favour the models of `new`. Returns (gaps new, gaps old, change of lpdual, p)."""
    assert len(new) == len(old) == len(best)
    opt = np.array([max(b, *(s[-1][2] for r in rs for s in r.values())) for *rs, b in zip(new, old, best)])

    def gaps(rows):
        g = {s: 100 * (1 - np.array([r[s][-1][2] for r in rows]) / opt).mean() for s in rows[0]}
        return g.pop("lpdual"), np.array(list(g.values()))
    (lp_new, a), (lp_old, b) = gaps(new), gaps(old)
    p = ttest_ind(a, b, equal_var=False).pvalue
    print(f"{name}: gap gnn_lp {a.mean():.4f} against {b.mean():.4f}, difference {b.mean() - a.mean():+.4f}, "
          f"Welch p {p:.2g}; lpdual {lp_new:.4f} against {lp_old:.4f}", flush=True)
    return a, b, lp_old - lp_new, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[], help="instance directories")
    ap.add_argument("--models", nargs="*", default=[], help="gnn_lp_s<k>=checkpoint.pt")
    ap.add_argument("--budget", type=float, help="seconds per instance and key")
    ap.add_argument("--count", type=int, help="only the first COUNT instances (smoke test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path, nargs="+", default=[], help="only report saved runs")
    ap.add_argument("--against", type=Path, help="compare the training seeds of each --report run with this run")
    args = ap.parse_args()
    for f in args.report:
        for name, rows in json.loads(f.read_text()).items():
            best = load(name)[1]
            report(name, rows, best)
            if args.against:
                compare(name, rows, json.loads(args.against.read_text())[name], best)
    if not args.data:
        return
    if not (args.budget and args.models and args.out):
        ap.error("--data needs --budget, --models and --out")
    out = {}
    with Pool(args.workers, init_worker, ([s.split("=", 1) for s in args.models],)) as pool:
        for name in args.data:
            insts, best = (x[:args.count] for x in load(name))
            out[name] = pool.map(partial(run_instance, budget=args.budget), insts, chunksize=1)
            args.out.write_text(json.dumps(out))
            report(name, out[name], best)


if __name__ == "__main__":
    main()
