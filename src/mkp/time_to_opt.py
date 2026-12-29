"""How long does HiGHS need on a Chu & Beasley class, and does core-ILP get there sooner?

One highspy run per instance, one thread, gap 0, cold and warm-started from greedy_lpdual.
The run logs every improving solution, so it gives the time to the optimal value, the time
to the proof, and the value HiGHS holds at the moment core{M} finishes. Seconds include the
greedy for the warm run and the LP for core{M}. The window ILP stops after 10 s. Gaps are
to the best value seen in any run or in mkcbres.txt, which is the optimum when proven.

    python -m src.mkp.time_to_opt --out results/MKP/time_to_opt_5.100.json
    python -m src.mkp.time_to_opt --cls 10.100 --limit 30 --windows 10 15 20 25 30 40 --out a.json
    python -m src.mkp.time_to_opt --report a.json b.json   # several runs, one reference value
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

from src.mkp.core_highspy import core, init_worker
from src.mkp.mkp import greedy, lp_dual_key, solve_highs
from src.mkp.orlib import CLASSES, read_orlib, read_results

WINDOWS = (10, 15, 20, 25, 30)


def value_at(trace, t):
    """Best value found by time t; 0 before the first solution."""
    return max((val for s, val in trace if s <= t), default=0)


def time_to(trace, value):
    """First time a solution of at least this value exists; inf if never."""
    return min((s for s, val in trace if val >= value), default=float("inf"))


def run_instance(inst, windows, limit):
    W, v, c = inst
    row = {}
    for M in windows:
        t = time.perf_counter()
        x = core(W, v, c, M)
        row[f"core{M}"] = [time.perf_counter() - t, int(v @ x)]
        assert np.all(W @ x <= c)
    for name in ("cold", "warm"):
        trace, x0 = [], None
        t = time.perf_counter()
        if name == "warm":
            x0 = greedy(lp_dual_key(W, v, c), W, c)
            trace.append((time.perf_counter() - t, int(v @ x0)))
        used, log = time.perf_counter() - t, []
        x, value, proven = solve_highs(W, v, c, limit, x0, log)
        total = time.perf_counter() - t
        trace += [(used + s, val) for s, val in log]
        assert np.all(W @ x <= c) and value == value_at(trace, total), "trace misses the final solution"
        row[name] = {"trace": trace, "total": total, "value": value, "proven": proven}
    return row


def best_seen(rows, best):
    return np.array([max(b, r["cold"]["value"], r["warm"]["value"],
                         *(x[1] for k, x in r.items() if k.startswith("core"))) for r, b in zip(rows, best)])


def report(rows, best, windows):
    opt = best_seen(rows, best)
    print(f"proven cold/warm {sum(r['cold']['proven'] for r in rows)}/"
          f"{sum(r['warm']['proven'] for r in rows)} of {len(rows)}, "
          f"best value above the reference on {(opt > np.array(best)).sum()}")
    for name in ("cold", "warm"):
        find = np.array([time_to(r[name]["trace"], o) for r, o in zip(rows, opt)])
        total = np.array([r[name]["total"] for r in rows])
        print(f"{name} reaches the best value on {np.isfinite(find).sum()}, gap% at the end "
              f"{100 * (1 - np.array([r[name]['value'] for r in rows]) / opt).mean():.4f}")
        for what, s in (("to best", find), ("to end", total)):
            by = " ".join(f"{np.mean(s[i:i + 10]):7.2f}" for i in range(0, len(s), 10))
            print(f"{name} {what:10} s: mean {s.mean():7.2f} median {np.median(s):7.2f} "
                  f"max {s.max():7.2f} | mean by tightness {by}")
    print("\n  M  core s (max)   core gap%  best | same time: HiGHS gap%, win/lose, p | median s to core's value, x core time")
    for M in windows:
        t, val = np.array([r[f"core{M}"] for r in rows]).T
        for name in ("cold", "warm"):
            at = np.array([value_at(r[name]["trace"], s) for r, s in zip(rows, t)])
            d = (val - at) / opt
            catch = np.array([time_to(r[name]["trace"], x) for r, x in zip(rows, val)])
            p = wilcoxon(d).pvalue if d.any() else 1.0
            print(f"{M:3} {t.mean():7.3f} {t.max():6.2f} {100 * (1 - val / opt).mean():9.4f} {(val == opt).sum():6}/{len(rows)} | {name} "
                  f"{100 * (1 - at / opt).mean():8.4f} {(d > 0).sum():3}/{(d < 0).sum()} {p:8.1e} | "
                  f"{np.median(catch):7.2f} {np.median(catch / t):6.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/orlib"))
    ap.add_argument("--cls", default="5.100", choices=[f"{m}.{n}" for m, n in CLASSES])
    ap.add_argument("--windows", type=int, nargs="+", default=WINDOWS)
    ap.add_argument("--index", type=int, nargs="*", default=range(30))
    ap.add_argument("--limit", type=float, default=600.0, help="seconds per full HiGHS run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path, nargs="+", help="only report saved runs of one class")
    args = ap.parse_args()
    if args.report:
        runs = [json.loads(f.read_text()) for f in args.report]
        known, _ = read_results(args.data / "mkcbres.txt")
        best = [known[k] for k in runs[0]]
        for r in runs:
            best = best_seen([r[k] for k in runs[0]], best)
        for f, r in zip(args.report, runs):
            print(f"\n== {f}")
            rows = [r[k] for k in runs[0]]
            report(rows, best, [int(k[4:]) for k in rows[0] if k.startswith("core")])
        return
    insts = list(read_orlib(args.data / f"mknapcb{CLASSES.index(tuple(map(int, args.cls.split(".")))) + 1}.txt"))
    best, _ = read_results(args.data / "mkcbres.txt")
    with Pool(args.workers, init_worker, ([],)) as pool:
        rows = pool.map(partial(run_instance, windows=args.windows, limit=args.limit),
                        [insts[i] for i in args.index], chunksize=1)
    names = [f"{args.cls}-{i:02d}" for i in args.index]
    if args.out:
        args.out.write_text(json.dumps(dict(zip(names, rows)), indent=1))
    report(rows, [best[k] for k in names], args.windows)


if __name__ == "__main__":
    main()
