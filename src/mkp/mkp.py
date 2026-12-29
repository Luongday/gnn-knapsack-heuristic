"""Multi-dimensional 0/1 knapsack (MKP): instances, exact solver, heuristics.

    max v.x  s.t.  W x <= c,  x in {0,1}^n      (W is m x n)

Instances follow Chu & Beasley (1998): w_ij ~ U{1..1000},
c_j = tightness * sum_i w_ij, v_i = sum_j w_ij / m + 500 * U(0,1).
Exact solving and LP relaxation use HiGHS through scipy.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


def generate_instance(n: int, m: int, tightness: float, rng: np.random.Generator):
    W = rng.integers(1, 1001, size=(m, n))
    c = np.floor(tightness * W.sum(axis=1)).astype(np.int64)
    v = np.floor(W.sum(axis=0) / m + 500 * rng.random(n)).astype(np.int64)
    return W, v, c


def solve_exact(W, v, c, time_limit: float = 60.0):
    """Returns (x, value, proven_optimal).

    mip_rel_gap=0: HiGHS' default 1e-4 gap is as large as the effects we measure.
    No incumbent at the time limit -> x = 0 (always feasible), proven = False.
    """
    n = len(v)
    res = milp(-v, constraints=LinearConstraint(W, -np.inf, c),
               integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if res.x is None:
        return np.zeros(n, dtype=np.int8), 0, False
    x = np.round(res.x).astype(np.int8)
    return x, int(v @ x), res.status == 0


def solve_highs(W, v, c, time_limit: float = 60.0, x0=None, trace: list | None = None):
    """solve_exact through highspy, which can start from a feasible solution x0.

    scipy's milp has no warm start and no thread option. Gap 0 as in solve_exact, one
    thread: highspy's default uses about 3 cores, which breaks equal-time comparisons.
    trace: gets (seconds since the call, value) for every improving solution.
    Returns (x, value, proven_optimal); no incumbent -> x = 0, proven = False.
    """
    t0 = time.perf_counter()
    import highspy  # optional dependency: anytime.py --warm, core_highspy.py

    m, n = W.shape
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", max(float(time_limit), 1e-6))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("threads", 1)
    h.setOptionValue("parallel", "off")
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = -np.asarray(v, dtype=float)
    lp.col_lower_, lp.col_upper_ = np.zeros(n), np.ones(n)
    lp.row_lower_, lp.row_upper_ = np.full(m, -highspy.kHighsInf), np.asarray(c, dtype=float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.arange(0, m * n + 1, m, dtype=np.int32)
    lp.a_matrix_.index_ = np.tile(np.arange(m, dtype=np.int32), n)
    lp.a_matrix_.value_ = np.asarray(W, dtype=float).T.ravel()
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    h.passModel(lp)
    if x0 is not None:
        sol = highspy.HighsSolution()
        sol.col_value = [float(t) for t in x0]
        sol.value_valid = True
        h.setSolution(sol)
    if trace is not None:
        h.cbMipImprovingSolution += lambda e: trace.append(
            (time.perf_counter() - t0, round(-e.data_out.objective_function_value)))
    h.run()
    if h.getInfo().primal_solution_status != 2:  # 2 = feasible
        return np.zeros(n, dtype=np.int8), 0, False
    x = np.round(h.getSolution().col_value).astype(np.int8)
    return x, int(v @ x), h.getModelStatus() == highspy.HighsModelStatus.kOptimal


def solve_lp(W, v, c):
    """LP relaxation. Returns (x_lp, duals >= 0 per constraint)."""
    res = linprog(-v, A_ub=W, b_ub=c, bounds=(0, 1), method="highs")
    return res.x, -res.ineqlin.marginals


def greedy(scores, W, c, order=None):
    """Add items by descending score while all constraints stay feasible."""
    x = np.zeros(W.shape[1], dtype=np.int8)
    load = np.zeros(W.shape[0], dtype=np.int64)
    for i in (np.argsort(-np.asarray(scores), kind="stable") if order is None else order):
        if np.all(load + W[:, i] <= c):
            x[i] = 1
            load += W[:, i]
    return x


def scaled_efficiency(W, v, c):
    """v_i / sum_j w_ij / c_j  (classic MKP greedy key)."""
    return v / (W / c[:, None]).sum(axis=0)


def senju_toyoda(W, v, c):
    """v_j / sum_i w_ij * (sum_l w_il - c_i): weights scaled by constraint overflow (1968).

    The only input feature of Rezoug et al. (2022), up to a per-instance constant.
    """
    return v / (np.maximum(W.sum(axis=1) - c, 0) @ W + 1e-9)


def dual_efficiency(W, v, c):
    """v_i / sum_j u_j w_ij with u = LP duals (Pirkul 1987 surrogate key)."""
    _, u = solve_lp(W, v, c)
    return v / (u @ W + 1e-9)


def lp_dual_key(W, v, c):
    """Rank items by x_lp, ties broken by dual efficiency; returned as scores.

    Every fractional LP item has dual efficiency exactly 1 (complementary
    slackness), so the dual key alone orders the split items by float noise.
    x_lp carries that information; the dual key orders items with equal x_lp.
    """
    x_lp, u = solve_lp(W, v, c)
    order = np.lexsort((-v / (u @ W + 1e-9), -np.round(x_lp, 9)))
    key = np.empty(len(v))
    key[order] = -np.arange(len(v), dtype=float)
    return key


def core_start(order, W, c, top_m):
    """Position in order where the top_m window centred on the first overflowing item starts."""
    load = np.cumsum(W[:, order], axis=1)
    split = int(np.argmax(~np.all(load <= c[:, None], axis=0)))
    return max(0, min(split - top_m // 2, W.shape[1] - top_m))


def subset_ilp(scores, W, v, c, top_m: int = 30, time_limit: float = 10.0,
               core: bool = False, solver=solve_exact):
    """Exact ILP on a window of top_m items in score order, then greedy fill.

    core=False: window is the top_m items, the rest start at 0 (MKP analogue of
    dp_subset_decode in src/core/decode_utils.py).
    core=True: window is centred on the first item greedy rejects; items before
    it are fixed to 1 (a greedy prefix, so feasible). Classic MKP core problem.
    solver: solve_exact (scipy) or solve_highs (highspy) for the window ILP.
    """
    order = np.argsort(-np.asarray(scores), kind="stable")
    start = core_start(order, W, c, top_m) if core else 0
    top = order[start:start + top_m]
    x = np.zeros(len(v), dtype=np.int8)
    x[order[:start]] = 1
    x_top, _, _ = solver(W[:, top], v[top], c - W @ x, time_limit=time_limit)
    x[top] = x_top
    load = W @ x
    for i in order[start + top_m:]:
        if np.all(load + W[:, i] <= c):
            x[i] = 1
            load += W[:, i]
    return x


def save_instance(path: Path, W, v, c, x, opt, proven: bool) -> None:
    np.savez_compressed(path, weights=W, values=v, capacities=c,
                        solution=x, opt_value=np.int64(opt), proven=proven)


def load_instance(path: Path):
    with np.load(path) as a:
        return a["weights"], a["values"], a["capacities"], a["solution"], int(a["opt_value"])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W, v, c = generate_instance(30, 5, 0.5, rng)
    x, opt, proven = solve_exact(W, v, c)
    assert proven and np.all(W @ x <= c) and v @ x == opt
    for key in (scaled_efficiency(W, v, c), dual_efficiency(W, v, c), lp_dual_key(W, v, c)):
        xg = greedy(key, W, c)
        assert np.all(W @ xg <= c) and v @ xg <= opt
    # subset ILP over all items is exact
    assert v @ subset_ilp(np.zeros(30), W, v, c, top_m=30) == opt
    for key in (scaled_efficiency(W, v, c), -scaled_efficiency(W, v, c)):
        xc = subset_ilp(key, W, v, c, top_m=10, core=True)
        assert np.all(W @ xc <= c) and v @ xc <= opt
    # tiny brute-force cross-check
    W2, v2, c2 = generate_instance(10, 3, 0.4, rng)
    best = max(int(v2 @ b) for b in (np.array([(k >> i) & 1 for i in range(10)]) for k in range(1024))
               if np.all(W2 @ b <= c2))
    assert solve_exact(W2, v2, c2)[1] == best
    # no incumbent at the time limit -> empty (feasible) solution, not a crash
    W3, v3, c3 = generate_instance(100, 5, 0.5, np.random.default_rng(0))
    x3, val3, proven3 = solve_exact(W3, v3, c3, time_limit=1e-4)
    assert not proven3 and np.all(W3 @ x3 <= c3) and val3 == v3 @ x3
    print("mkp self-check ok")
