"""How long does HiGHS need on Chu & Beasley 5.100, and does core-ILP get there sooner?

One highspy run per instance, one thread, gap 0, cold and warm-started from greedy_lpdual.
The run logs every improving solution, so it gives the time to the optimal value, the time
to the proof, and the value HiGHS holds at the moment core{M} finishes. Seconds include the
greedy for the warm run and the LP for core{M}.

    python -m src.mkp.time_to_opt --out results/MKP/time_to_opt_5.100.json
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
from src.mkp.orlib import read_orlib, read_results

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


def report(rows, best, windows):
    opt = np.array([max(r["cold"]["value"], r["warm"]["value"], b) for r, b in zip(rows, best)])
    print(f"proven cold/warm {sum(r['cold']['proven'] for r in rows)}/"
          f"{sum(r['warm']['proven'] for r in rows)} of {len(rows)}, "
          f"proven value differs from mkcbres on "
          f"{sum(r['cold']['proven'] and r['cold']['value'] != b for r, b in zip(rows, best))}")
    for name in ("cold", "warm"):
        find = np.array([time_to(r[name]["trace"], o) for r, o in zip(rows, opt)])
        total = np.array([r[name]["total"] for r in rows])
        for what, s in (("to optimum", find), ("to proof", total)):
            by = " ".join(f"{np.mean(s[i:i + 10]):7.2f}" for i in range(0, len(s), 10))
            print(f"{name} {what:10} s: mean {s.mean():7.2f} median {np.median(s):7.2f} "
                  f"max {s.max():7.2f} | mean by tightness {by}")
    print("\n  M  core s   core gap%  optimal | same time: HiGHS gap%, win/lose, p | median s to core's value, x core time")
    for M in windows:
        t, val = np.array([r[f"core{M}"] for r in rows]).T
        for name in ("cold", "warm"):
            at = np.array([value_at(r[name]["trace"], s) for r, s in zip(rows, t)])
            d = (val - at) / opt
            catch = np.array([time_to(r[name]["trace"], x) for r, x in zip(rows, val)])
            p = wilcoxon(d).pvalue if d.any() else 1.0
            print(f"{M:3} {t.mean():7.3f} {100 * (1 - val / opt).mean():9.4f} {(val == opt).sum():6}/{len(rows)} | {name} "
                  f"{100 * (1 - at / opt).mean():8.4f} {(d > 0).sum():3}/{(d < 0).sum()} {p:8.1e} | "
                  f"{np.median(catch):7.2f} {np.median(catch / t):6.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/orlib"))
    ap.add_argument("--index", type=int, nargs="*", default=range(30))
    ap.add_argument("--limit", type=float, default=600.0, help="seconds per full HiGHS run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    insts = list(read_orlib(args.data / "mknapcb1.txt"))
    best, _ = read_results(args.data / "mkcbres.txt")
    with Pool(args.workers, init_worker, ([],)) as pool:
        rows = pool.map(partial(run_instance, windows=WINDOWS, limit=args.limit),
                        [insts[i] for i in args.index], chunksize=1)
    if args.out:
        args.out.write_text(json.dumps(dict(zip([f"5.100-{i:02d}" for i in args.index], rows)), indent=1))
    report(rows, [best[f"5.100-{i:02d}"] for i in args.index], WINDOWS)


if __name__ == "__main__":
    main()
