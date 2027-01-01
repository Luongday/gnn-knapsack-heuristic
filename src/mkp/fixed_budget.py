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

Fourth run, m = 10 only, fixed on 2027-01-01 after seeing the third run and before generating its data.
The third run was disturbed: at n = 100 the greedy step of lpdual, which is fixed work, slowed down from
2 ms to 14-18 ms in the last three fifths, and lpdual lost far more than the models. lpdual was timed once per
instance and always first, and the t-test over training seeds treats that one timing as exact. So:
- models: the ten n = 250 seeds of the third run and the ten n = 50 seeds of the second, none dropped;
- lpdual is timed five times per instance (--repeats 5), and all 25 runs of an instance are in random order;
- a timed run, whatever the key, starts when the machine is calm and is repeated (at most five tries, the last
  one counts) when the machine is not calm right after it. Calm: the best of three greedy lpdual solutions
  takes less than twice the fastest one seen by that worker for that size. The slowdowns come from the host
  in bursts of 1-3 s that hit all workers, also with nothing else running under WSL;
- data: 200 new instances per class, n = 100, 250, 500 (generator seed 1000 * m + n + 2, --highspy --time_limit 0.8);
- budget: 2 s, same loop;
- tests: two-sided Welch t-test on the mean gap per training seed or per repeat, threshold 0.05/3 = 0.0167:
  gnn_lp_n250 against lpdual (main), gnn_lp_n250 against gnn_lp_n50 (second), and gnn_lp_n50 against
  lpdual (repeats the second run). The Wilcoxon test over instances is reported next to it;
- the third run is reported too, with its disturbance. No class is rerun because of its result. If the median
  greedy step of a fifth of a class is above twice the median of the class, that is reported.

Fifth run, m = 10, n = 250 and 500 only, fixed on 2027-01-01 after seeing all earlier runs and before generating
its data. The third and fourth runs disagree on gnn_lp_n250 against lpdual: +0.0018 and -0.0116 at n = 250,
-0.0023 and -0.0049 at n = 500. The instances differ, and a t-test over training seeds takes them as fixed. So:
- models: the ten n = 250 seeds of the third and fourth runs, none dropped; the n = 50 models are left out;
- data: 500 new instances per class instead of 200 (generator seed 1000 * m + n + 3, --highspy --time_limit 0.8);
- lpdual is timed twice per instance (five timings differed by at most 0.0009 in the fourth run); random order,
  calm-machine rule, 2 s budget and loop as in the fourth run;
- main test, one per class: mean difference over seeds and instances, two-sided t-test whose squared standard
  error is the sum of the one over instances and the one over training seeds (two_way), threshold 0.05/2 = 0.025.
  This test was chosen after seeing the earlier runs, and it is stricter than the one over seeds alone;
- reading: below the threshold, the sign says which side is better in that class. Above it, no difference is
  shown, which is not a proof of equality; the 95% interval is reported in every case;
- second analysis: the same test on the 900 instances of runs 3, 4 and 5 together (--pool). It contains results seen
  before this design, so it is not an independent confirmation;
- the rule on disturbances and on reruns is that of the fourth run.

    python -m src.mkp.fixed_budget --data data/mkp/test_n100_m30 --budget 5 --out F \\
        --models gnn_lp_s0=results/MKP/gnn_lp_m30_s0.pt ...
    python -m src.mkp.fixed_budget --report F ...
    python -m src.mkp.fixed_budget --report F --against G   # second test of the third run
    python -m src.mkp.fixed_budget --data D ... --budget 2 --repeats 5 --out F \\
        --models gnn_lp_n250_s0=... gnn_lp_n50_s5=...               # fourth run
    python -m src.mkp.fixed_budget --pool RUN3 RUN4 RUN5     # second analysis of the fifth run
"""
from __future__ import annotations

import argparse
import json
import re
import time
from functools import partial
from itertools import combinations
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


FASTEST = {}  # seconds of a greedy lpdual solution, by instance shape


def calm(W, v, c):
    """Whether the machine runs at normal speed, judged only by fixed work."""
    t = [time.perf_counter()]
    for _ in range(3 if W.shape in FASTEST else 500):  # the first call sets the reference
        greedy(lp_dual_key(W, v, c), W, c)
        t.append(time.perf_counter())
    FASTEST[W.shape] = min(np.diff(t).min(), FASTEST.get(W.shape, np.inf))
    return np.diff(t)[-3:].min() < 2 * FASTEST[W.shape]


def calm_anytime(key, inst, budget, tries=5, patience=60.0):
    """anytime() on a calm machine; the last try counts even if the machine was slow."""
    for _ in range(tries):
        end = time.perf_counter() + patience
        while not calm(*inst) and time.perf_counter() < end:
            time.sleep(0.2)
        steps = anytime(key, *inst, budget)
        if calm(*inst):
            break
    return steps


def run_instance(inst, budget, repeats=1):
    """Steps of every key. With repeats > 1, lpdual is timed that many times and the order is random."""
    keys = {**({f"lpdual_r{k}": lp_dual_key for k in range(repeats)} if repeats > 1 else {"lpdual": lp_dual_key}),
            **{name: (lambda W, v, c, m=m, lp=lp: predict(m, featurize(W, v, c, lp), CPU))
               for name, (m, lp) in MODELS.items()}}
    order = np.random.default_rng(inst[1]).permutation(list(keys)) if repeats > 1 else keys
    run = calm_anytime if repeats > 1 else lambda key, inst, budget: anytime(key, *inst, budget)
    steps = {str(name): run(keys[name], inst, budget) for name in order}
    return {name: steps[name] for name in keys}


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


def group_gaps(rows, best):
    """{group: gap[seed or repeat, instance]}; the group is the key name without _s<k> or _r<k>."""
    opt = np.array([max(b, *(s[-1][2] for s in r.values())) for r, b in zip(rows, best)])
    out = {}
    for s in rows[0]:
        out.setdefault(re.sub(r"_[rs]\d+$", "", s), []).append(100 * (1 - np.array([r[s][-1][2] for r in rows]) / opt))
    return {g: np.array(x) for g, x in out.items()}


def two_way_se(d):
    """d[seed, instance]: standard error of the mean and its degrees of freedom, seeds and instances random."""
    var = np.array([d.mean(1 - k).var(ddof=1) / d.shape[k] for k in (0, 1)])
    return var.sum() ** 0.5, var.sum() ** 2 / (var ** 2 / (np.array(d.shape) - 1)).sum()


def two_way(d):
    """d[seed, instance]: (mean, 95% half-width, p), two-sided t-test with both seeds and instances random.

    The noise of single runs is counted in both variances, which errs on the safe side."""
    se, df = two_way_se(d)
    return d.mean(), student.ppf(0.975, df) * se, 2 * student.sf(abs(d.mean()) / se, df)


def pool_runs(runs, sizes=(250, 500)):
    """Models trained on n = 250 against lpdual over the instances of several runs; positive: gnn_lp better."""
    out = {}
    for n in sizes:
        ds = []
        for run in runs:
            name, = (k for k in run if k.endswith(f"_n{n}_m10"))
            gap = group_gaps(run[name], load(name)[1])
            ds.append(gap["lpdual"].mean(0) - gap.get("gnn_lp_n250", gap.get("gnn_lp")))
        out[n] = two_way(np.hstack(ds))
        print(f"n = {n}, m = 10: per run {' '.join(f'{d.mean():+.4f}' for d in ds)}, together "
              f"{sum(d.shape[1] for d in ds)} instances {out[n][0]:+.4f} +- {out[n][1]:.4f}, p {out[n][2]:.2g}")
    return out


def report_groups(name, rows, best):
    """Fourth run: every pair of groups. Positive differences favour the first group of the pair."""
    gap = group_gaps(rows, best)
    ms = 1000 * np.array([np.median([r[s][0][1] for s in r if s.startswith("lpdual")]) for r in rows])
    print(f"{name}: greedy step of lpdual, median ms by fifth of the run "
          + " ".join(f"{np.median(x):.1f}" for x in np.array_split(ms, 5)))
    for g, x in gap.items():
        print(f"  {g}: gap {x.mean():.4f}, per seed or repeat {x.mean(1).min():.4f} to {x.mean(1).max():.4f}")
    out = {}
    for a, b in combinations(reversed(gap), 2):
        d = np.round(gap[b].mean(0) - gap[a].mean(0), 9)
        w = ttest_ind(gap[b].mean(1), gap[a].mean(1), equal_var=False)
        ci = w.confidence_interval()
        out[a, b] = d.mean(), w.pvalue
        print(f"  {a} against {b}: difference {d.mean():+.4f} [{ci.low:+.4f}, {ci.high:+.4f}], Welch p {w.pvalue:.2g}; "
              f"instances better/worse {(d > 0).sum()}/{(d < 0).sum()}, p {wilcoxon(d).pvalue if d.any() else 1.0:.2g}",
              flush=True)
        if b == "lpdual":
            mean, half, p = two_way(gap[b].mean(0) - gap[a])
            print(f"    seeds and instances random: {mean:+.4f} +- {half:.4f}, p {p:.2g}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[], help="instance directories")
    ap.add_argument("--models", nargs="*", default=[], help="gnn_lp_s<k>=checkpoint.pt")
    ap.add_argument("--budget", type=float, help="seconds per instance and key")
    ap.add_argument("--repeats", type=int, default=1, help="timings of lpdual per instance; > 1 also randomises the order")
    ap.add_argument("--count", type=int, help="only the first COUNT instances (smoke test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path, nargs="+", default=[], help="only report saved runs")
    ap.add_argument("--against", type=Path, help="compare the training seeds of each --report run with this run")
    ap.add_argument("--pool", type=Path, nargs="+", help="runs with the n = 250 models, tested together")
    args = ap.parse_args()
    if args.pool:
        pool_runs([json.loads(f.read_text()) for f in args.pool])
    for f in args.report:
        for name, rows in json.loads(f.read_text()).items():
            best = load(name)[1]
            (report if "lpdual" in rows[0] else report_groups)(name, rows, best)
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
            out[name] = pool.map(partial(run_instance, budget=args.budget, repeats=args.repeats), insts, chunksize=1)
            args.out.write_text(json.dumps(out))
            (report if args.repeats == 1 else report_groups)(name, out[name], best)


if __name__ == "__main__":
    main()
