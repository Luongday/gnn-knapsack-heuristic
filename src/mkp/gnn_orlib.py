"""Trained GNNs with and without LP features on OR-Library, several training seeds.

Every score goes through plain greedy and through the same core-ILP (highspy, one thread,
window ILP limited to 10 s); only the scores change. Models are trained on n = 50, first on
m = 5, then on the m of the class.
Checkpoints named <model>_s<k> count as training seeds of one model. Values are averaged
over seeds per instance before testing, so the test unit is the instance, not the seed.

Fixed before the first run: the main comparisons are core-ILP with gnn and with gnn_lp
against lpdual, for every class and window that was run.
The runs with matched m were added after the m = 5 models did badly on m = 10 and 30.

    python -m src.mkp.gnn_orlib --data 5.100 --models gnn_s0=results/MKP/gnn.pt ... --out F
    python -m src.mkp.gnn_orlib --report F
"""
from __future__ import annotations

import argparse
import json
import re
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from src.mkp.ablation import RUNS, load
from src.mkp.core_highspy import CPU, MODELS, init_worker
from src.mkp.gnn import featurize, predict
from src.mkp.mkp import (core_start, dual_efficiency, greedy, lp_dual_key, scaled_efficiency,
                         solve_highs, subset_ilp)
from src.mkp.time_to_opt import best_seen

KEYS = {"lpdual": lp_dual_key, "scaled": scaled_efficiency}


def run_instance(inst, sizes):
    """{score name: {"greedy" or M: [seconds, value], "rho": .., "overlapM": ..}}.

    Seconds include the scores (and their LP). rho: Spearman with dual efficiency.
    overlapM: share of the lpdual core window that is also in this window.
    """
    W, v, c = inst
    scores = {**KEYS, **{name: (lambda W, v, c, m=m, lp=lp: predict(m, featurize(W, v, c, lp), CPU))
                         for name, (m, lp) in MODELS.items()}}
    dual, windows, row = dual_efficiency(W, v, c), {}, {}
    for name, f in scores.items():
        t = time.perf_counter()
        s = f(W, v, c)
        t_score = time.perf_counter() - t
        order = np.argsort(-s, kind="stable")
        r = row[name] = {"rho": float(spearmanr(s, dual)[0])}
        for M in ("greedy", *sizes):
            t = time.perf_counter()
            x = (greedy(s, W, c) if M == "greedy" else
                 subset_ilp(s, W, v, c, top_m=M, core=True, solver=solve_highs))
            r[str(M)] = [t_score + time.perf_counter() - t, int(v @ x)]
            assert np.all(W @ x <= c), f"{name} {M}: infeasible"
            if M != "greedy":
                start = core_start(order, W, c, M)
                w = set(order[start:start + M].tolist())
                r[f"overlap{M}"] = len(w & windows.setdefault(M, w)) / M  # lpdual comes first
    return row


def versus(a, b):
    """Instances where a is better/worse than b, and the Wilcoxon p."""
    d = np.round(a - b, 9)
    return f"{(d > 0).sum():3}/{(d < 0).sum():<3} {wilcoxon(d).pvalue if d.any() else 1.0:7.0e}"


def seen(rows, best):
    """best, raised to the best value any score reached in these rows."""
    return [max(b, *(e[1] for s in r.values() for k, e in s.items() if k == "greedy" or k.isdigit()))
            for r, b in zip(rows, best)]


def report(name, rows, best):
    if not Path(name).is_dir():  # best values also seen in the saved HiGHS runs of the class
        for f in sorted(RUNS.glob(f"time_to_opt_{name}_r*.json")):
            r = json.loads(f.read_text())
            best = best_seen([r[f"{name}-{i:02d}"] for i in range(len(rows))], best)
    procs = [k for k in rows[0]["lpdual"] if k == "greedy" or k.isdigit()]
    opt = np.array(seen(rows, best))
    groups = {}
    for s in rows[0]:
        groups.setdefault(re.sub(r"_s\d+$", "", s), []).append(s)

    def gap(s, p):
        return 100 * (1 - np.array([r[s][p][1] for r in rows]) / opt)

    print(f"\n== {name}, {len(rows)} instances")
    print("Spearman with dual efficiency: " + "  ".join(
        f"{g} {np.mean([[r[s]['rho'] for s in ss] for r in rows]):.3f}" for g, ss in groups.items()))
    print("proc   score         s   gap%  sd over seeds [min, max] overlap >9.5s | "
          "better/worse than lpdual, p; seeds better/worse with p<0.05 | than scaled, p")
    for p in procs:
        mean = {g: np.mean([gap(s, p) for s in ss], axis=0) for g, ss in groups.items()}
        for g, ss in groups.items():
            seed = np.array([gap(s, p).mean() for s in ss])
            sec = np.array([[r[s][p][0] for s in ss] for r in rows])
            line = f"{p:6} {g:7} {sec.mean():7.3f} {seed.mean():7.4f} "
            line += f"{seed.std(ddof=1):.4f} [{seed.min():.4f}, {seed.max():.4f}]" if len(ss) > 1 else " " * 23
            line += (f"  {np.mean([[r[s][f'overlap{p}'] for s in ss] for r in rows]):.2f}"
                     if p != "greedy" else "      ") + f"  {(sec > 9.5).mean():4.0%}"
            if g != "lpdual":
                ref = mean["lpdual"]
                d = [np.round(ref - gap(s, p), 9) for s in ss]
                sig = [np.sign(x.mean()) for x in d if x.any() and wilcoxon(x).pvalue < 0.05]
                line += f" | {versus(ref, mean[g])}; {sig.count(1)}/{sig.count(-1)} of {len(ss)}"
                line += f" | {versus(mean['scaled'], mean[g])}"
            print(line)
        if {"gnn", "gnn_lp"} <= groups.keys():
            print(f"       gnn_lp better/worse than gnn: {versus(mean['gnn'], mean['gnn_lp'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[], help="instance directories or OR-Library classes such as 5.100")
    ap.add_argument("--models", nargs="*", default=[], help="name=checkpoint.pt, seeds as <model>_s<k>")
    ap.add_argument("--windows", type=int, nargs="*", default=[10, 20, 30])
    ap.add_argument("--count", type=int, help="only the first COUNT instances of each tightness third")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path, nargs="+",
                    help="only report saved runs, one reference value per instance over all files")
    args = ap.parse_args()
    runs = [(name, rows) for f in args.report or [] for name, rows in json.loads(f.read_text()).items()]
    best = {name: load(name)[1] for name, _ in runs}
    for name, rows in runs:
        best[name] = seen(rows, best[name])
    for name, rows in runs:
        report(name, rows, best[name])
    if not args.data:
        return
    out = {}
    with Pool(args.workers, init_worker, ([s.split("=", 1) for s in args.models],)) as pool:
        for name in args.data:
            insts, best = load(name)
            if args.count:
                pick = [i for k in (0, 10, 20) for i in range(k, k + args.count)]
                insts, best = [insts[i] for i in pick], [best[i] for i in pick]
            t = time.perf_counter()
            out[name] = pool.map(partial(run_instance, sizes=args.windows), insts, chunksize=1)
            print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
            if args.out:
                args.out.write_text(json.dumps(out))
            if args.count:
                for s, r in out[name][0].items():
                    print(f"  {s}", {k: round(float(np.mean([x[s][k][0] for x in out[name]])), 3)
                                     for k in r if k == "greedy" or k.isdigit()})
            else:
                report(name, out[name], best)


if __name__ == "__main__":
    main()
