"""Correctness tests for src/mkp. Tiny instances, CPU only.

Run: .venv/bin/python -m pytest tests/test_mkp.py -q
"""

import itertools
import json
import sys

import numpy as np
import pytest
import torch

from src.mkp import anytime, evaluate, generate, gnn, orlib
from src.mkp.mkp import (dual_efficiency, generate_instance, greedy, load_instance,
                         lp_dual_key, save_instance, scaled_efficiency, senju_toyoda, solve_exact,
                         solve_lp, subset_ilp)

# (n, m, tightness, seed): small enough to brute force 2^n
CASES = [(10, 2, 0.25, 1), (12, 3, 0.5, 2), (14, 5, 0.75, 3), (12, 4, 0.1, 4)]


def inst(n, m, t, seed):
    return generate_instance(n, m, t, np.random.default_rng(seed))


def brute_force(W, v, c):
    n = len(v)
    X = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.int64)  # [2^n, n]
    feas = np.all(X @ W.T <= c, axis=1)
    return int((X[feas] @ v).max())


def feasible(W, x, c):
    return set(np.unique(x)) <= {0, 1} and np.all(W @ x <= c)


# ---------------- instance generation ----------------

def test_generate_shapes_ranges_formula():
    n, m, t = 30, 4, 0.5
    W, v, c = inst(n, m, t, 0)
    assert W.shape == (m, n) and v.shape == (n,) and c.shape == (m,)
    assert W.min() >= 1 and W.max() <= 1000
    assert np.array_equal(c, np.floor(t * W.sum(axis=1)).astype(np.int64))
    base = W.sum(axis=0) / m
    assert np.all(v >= np.floor(base)) and np.all(v <= base + 500)


def test_generate_deterministic_per_seed():
    a, b, d = inst(20, 3, 0.5, 7), inst(20, 3, 0.5, 7), inst(20, 3, 0.5, 8)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], d[0])


def test_generate_make_deterministic_and_roundtrip(tmp_path):
    job = lambda d, idx: (idx, str(d), 12, 3, [0.25, 0.5, 0.75], 0, 30.0, False, False)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for idx in range(3):
        generate._make(job(tmp_path / "a", idx))
    generate._make(job(tmp_path / "b", 1))
    W1, v1, c1, x1, opt1 = load_instance(tmp_path / "a" / "instance_0001.npz")
    W2, v2, c2, x2, opt2 = load_instance(tmp_path / "b" / "instance_0001.npz")
    assert np.array_equal(W1, W2) and np.array_equal(v1, v2) and opt1 == opt2
    # tightness cycles with idx: idx 1 -> 0.5
    assert np.array_equal(c1, np.floor(0.5 * W1.sum(axis=1)).astype(np.int64))
    assert feasible(W1, x1, c1) and v1 @ x1 == opt1 == brute_force(W1, v1, c1)
    # different idx -> different instance
    W0 = load_instance(tmp_path / "a" / "instance_0000.npz")[0]
    assert not np.array_equal(W0, W1)


def test_generate_highspy_same_optimum(tmp_path):
    pytest.importorskip("highspy")
    proven, _ = generate._make((1, str(tmp_path), 12, 3, [0.25, 0.5, 0.75], 0, 30.0, True, False))
    W, v, c, x, opt = load_instance(tmp_path / "instance_0001.npz")
    assert proven and feasible(W, x, c) and v @ x == opt == brute_force(W, v, c)


def test_core_labels_feasible_and_no_worse_than_core_ilp():
    pytest.importorskip("highspy")
    W, v, c = inst(60, 3, 0.5, 1)
    x = generate.core_solution(W, v, c)
    core = subset_ilp(lp_dual_key(W, v, c), W, v, c, top_m=30, core=True)
    assert feasible(W, x, c) and v @ core <= v @ x <= solve_exact(W, v, c)[1]


def test_save_load_roundtrip(tmp_path):
    W, v, c = inst(10, 2, 0.5, 0)
    x, opt, proven = solve_exact(W, v, c)
    p = tmp_path / "instance_0000.npz"
    save_instance(p, W, v, c, x, opt, proven)
    W2, v2, c2, x2, opt2 = load_instance(p)
    assert all(np.array_equal(a, b) for a, b in [(W, W2), (v, v2), (c, c2), (x, x2)])
    assert opt2 == opt and isinstance(opt2, int)


# ---------------- exact / LP ----------------

@pytest.mark.parametrize("case", CASES)
def test_solve_exact_matches_brute_force(case):
    W, v, c = inst(*case)
    x, val, proven = solve_exact(W, v, c)
    assert proven and feasible(W, x, c)
    assert val == int(v @ x) == brute_force(W, v, c)


@pytest.mark.parametrize("case", CASES)
def test_lp_is_upper_bound_and_duals_nonneg(case):
    W, v, c = inst(*case)
    x_lp, u = solve_lp(W, v, c)
    assert x_lp.shape == (len(v),) and u.shape == (len(c),)
    assert np.all(x_lp >= -1e-9) and np.all(x_lp <= 1 + 1e-9)
    assert np.all(W @ x_lp <= c + 1e-6)
    assert np.all(u >= -1e-9)
    assert v @ x_lp >= brute_force(W, v, c) - 1e-6


# ---------------- greedy ----------------

@pytest.mark.parametrize("case", CASES)
def test_greedy_feasible_and_maximal(case):
    W, v, c = inst(*case)
    opt = brute_force(W, v, c)
    for key in (scaled_efficiency(W, v, c), dual_efficiency(W, v, c), np.zeros(len(v)),
                np.random.default_rng(0).random(len(v))):
        x = greedy(key, W, c)
        assert feasible(W, x, c) and v @ x <= opt
        load = W @ x
        # no rejected item fits any more (greedy only rejects when it does not fit)
        for i in np.flatnonzero(x == 0):
            assert not np.all(load + W[:, i] <= c)


def test_greedy_respects_explicit_order():
    W = np.array([[5, 5, 5]])
    c = np.array([10])
    assert greedy(None, W, c, order=[2, 1, 0]).tolist() == [0, 1, 1]
    assert greedy(np.array([3.0, 2.0, 1.0]), W, c).tolist() == [1, 1, 0]


def test_scaled_efficiency_formula():
    W = np.array([[2, 4], [1, 1]])
    v = np.array([10, 10])
    c = np.array([4, 2])
    # item 0: 10 / (2/4 + 1/2) = 10; item 1: 10 / (4/4 + 1/2) = 6.667
    assert np.allclose(scaled_efficiency(W, v, c), [10.0, 20 / 3])


# ---------------- subset / core ILP decode ----------------

@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("core", [False, True])
@pytest.mark.parametrize("top_m", [1, 3, 6, 50])
def test_subset_ilp_feasible_and_bounded(case, core, top_m):
    W, v, c = inst(*case)
    opt = brute_force(W, v, c)
    rng = np.random.default_rng(top_m)
    for key in (dual_efficiency(W, v, c), -scaled_efficiency(W, v, c), rng.random(len(v))):
        x = subset_ilp(key, W, v, c, top_m=top_m, core=core)
        assert x.shape == (len(v),) and feasible(W, x, c)
        assert v @ x <= opt


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("core", [False, True])
def test_subset_ilp_full_window_is_optimal(case, core):
    W, v, c = inst(*case)
    n = len(v)
    for top_m in (n, n + 5):
        x = subset_ilp(np.random.default_rng(0).random(n), W, v, c, top_m=top_m, core=core)
        assert v @ x == brute_force(W, v, c)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("top_m", [1, 2, 4, 7])
def test_core_ilp_at_least_greedy_prefix(case, top_m):
    # The core window always reaches the split item, so the full greedy prefix
    # order[:k] is feasible for (fixed prefix + window ILP) -> core >= its value.
    W, v, c = inst(*case)
    key = dual_efficiency(W, v, c)
    order = np.argsort(-key, kind="stable")
    k = int(np.all(np.cumsum(W[:, order], axis=1) <= c[:, None], axis=0).sum())
    x = subset_ilp(key, W, v, c, top_m=top_m, core=True)
    assert v @ x >= v[order[:k]].sum()


def test_core_ilp_when_everything_fits():
    # no prefix overflows -> argmax returns 0; decode must still take every item
    W, v, _ = inst(10, 3, 0.5, 0)
    c = W.sum(axis=1)
    for core in (False, True):
        assert subset_ilp(np.arange(10.0), W, v, c, top_m=4, core=core).tolist() == [1] * 10


# ---------------- GNN ----------------

@pytest.mark.parametrize("lp_feats", [False, True])
def test_featurize_and_forward_shapes(lp_feats):
    torch.manual_seed(0)
    n, m, B = 12, 3, 4
    feats = [gnn.featurize(*inst(n, m, 0.5, s), lp_feats) for s in range(B)]
    fi = 2 if lp_feats else 1
    xi, xc, A = feats[0]
    assert xi.shape == (n, fi) and xc.shape == (m, fi) and A.shape == (m, n)
    assert all(t.dtype == torch.float32 for t in feats[0])
    W, v, c = inst(n, m, 0.5, 0)
    assert torch.allclose(A, torch.tensor(n * W / c[:, None], dtype=torch.float32))
    assert torch.isclose(xi[:, 0].max(), torch.tensor(1.0))

    model = gnn.MKPGNN(fi, fi, hidden=16, layers=2)
    Xi, Xc, XA = (torch.stack(t) for t in zip(*feats))
    out = model(Xi, Xc, XA)
    assert out.shape == (B, n) and torch.isfinite(out).all()
    # batching must not mix instances
    single = model(Xi[1:2], Xc[1:2], XA[1:2])
    assert torch.allclose(out[1:2], single, atol=1e-5)
    # permutation equivariance over items
    perm = torch.randperm(n)
    out_p = model(Xi[:, perm], Xc, XA[:, :, perm])
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)
    p = gnn.predict(model, feats[0], torch.device("cpu"))
    assert p.shape == (n,) and np.all((p >= 0) & (p <= 1))


def _write_dir(d, count, n=12, m=3, seed=0):
    d.mkdir(parents=True)
    for idx in range(count):
        generate._make((idx, str(d), n, m, [0.25, 0.5, 0.75], seed, 30.0, False, False))
    (d / "meta.json").write_text(json.dumps({"solve_time_median_s": 0.01, "unproven": 0}))


def test_train_main_save_load_and_evaluate(tmp_path, monkeypatch):
    tr, va, ck = tmp_path / "train", tmp_path / "val", tmp_path / "m.pt"
    _write_dir(tr, 8, seed=0)
    _write_dir(va, 3, seed=1)
    monkeypatch.setattr(sys, "argv", ["gnn", "--train", str(tr), "--val", str(va),
                                      "--out", str(ck), "--lp_feats", "--epochs", "2",
                                      "--hidden", "8", "--layers", "1", "--batch", "4",
                                      "--device", "cpu"])
    gnn.main()
    model, lp = gnn.load_model(ck, torch.device("cpu"))
    assert lp is True

    insts, feats = gnn.load_dir(va, True)
    r = gnn.greedy_ratio(model, insts, feats, torch.device("cpu"))
    assert 0 < r <= 1

    n = 12
    res = evaluate.evaluate_dir(va, {"g": (model, lp)}, top_m=n, budget_ms=[5000],
                                device=torch.device("cpu"))
    # every ratio is v@x/opt with opt proven -> in (0, 1]; full-window ILPs are exact
    ratios = {k: x for k, x in res.items() if ":" not in k and isinstance(x, float)}
    assert all(0 < x <= 1 + 1e-12 for x in ratios.values()), ratios
    for k in (f"lp+sub{n}", f"dual+core{n}", f"lpdual+core{n}", f"g+sub{n}", f"g+core{n}", "highs@5000ms"):
        assert res[k] == pytest.approx(1.0), k
    assert res["greedy_dual"] <= 1 and res["greedy_se"] <= 1
    assert 0 <= res["g:same_as_dual"] <= 1
    assert res["g+sub12:ms"] >= res["g:ms"]  # model time is folded into decode time
    # per-instance ratios are saved and the paired stats agree with them
    pi = res["per_instance"]
    assert np.mean(pi["g"]) == pytest.approx(res["g"])
    st = res["paired"]["g vs greedy_lpdual"]
    assert st["diff"] == pytest.approx(np.mean(np.subtract(pi["g"], pi["greedy_lpdual"])))
    assert 0 <= st["p"] <= 1 and st["win"] + st["lose"] <= 1


def test_evaluate_ratio_matches_manual(tmp_path):
    d = tmp_path / "t"
    _write_dir(d, 2)
    res = evaluate.evaluate_dir(d, {}, top_m=3, budget_ms=[5000], device=torch.device("cpu"))
    manual = []
    for f in sorted(d.glob("instance_*.npz")):
        W, v, c, _, opt = load_instance(f)
        manual.append(v @ greedy(scaled_efficiency(W, v, c), W, c) / opt)
    assert res["greedy_se"] == pytest.approx(np.mean(manual))


def test_solve_exact_no_incumbent_returns_empty():
    W, v, c = generate_instance(100, 5, 0.5, np.random.default_rng(0))
    x, val, proven = solve_exact(W, v, c, time_limit=1e-4)
    assert not proven and feasible(W, x, c) and val == v @ x


@pytest.mark.parametrize("case", CASES)
def test_lp_dual_key_orders_by_xlp_then_dual(case):
    W, v, c = inst(*case)
    key = lp_dual_key(W, v, c)
    x_lp, _ = solve_lp(W, v, c)
    de = dual_efficiency(W, v, c)
    order = np.argsort(-key, kind="stable")
    xs, ds = np.round(x_lp[order], 9), de[order]
    assert np.all(np.diff(xs) <= 0)                           # x_lp non-increasing
    assert np.all(np.diff(ds)[np.diff(xs) == 0] <= 1e-12)     # ties by dual, descending
    assert feasible(W, greedy(key, W, c), c)


def test_anytime_full_window_exact_and_time_matched(tmp_path):
    d = tmp_path / "t"
    _write_dir(d, 3)
    model = gnn.MKPGNN(2, 2, hidden=8, layers=1)
    res = anytime.run_dir(d, {"g": (model, True)}, windows=[4, 12], budget_ms=[5000],
                          device=torch.device("cpu"))
    s, pi = res["summary"], res["per_instance"]
    for k in ("lpdual+core12", "g+core12", "highs@5000ms"):  # full window / long budget are exact
        assert s[k]["ratio"] == pytest.approx(1.0), k
    assert all(0 < x <= 1 + 1e-12 for k, xs in pi.items() if ":" not in k for x in xs)
    # model decode time includes model time; matched HiGHS gets the core time as its limit
    assert all(a >= b for a, b in zip(pi["g+core4:ms"], pi["g:ms"]))
    assert s["highs=lpdual+core4"]["ms"] > 0
    st = res["paired"]["g+core4 vs lpdual+core4"]
    assert st["diff"] == pytest.approx(np.mean(np.subtract(pi["g+core4"], pi["lpdual+core4"])))
    out = tmp_path / "a.json"
    out.write_text(json.dumps({str(d): res}))
    anytime.plot([out], tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 0


def test_seeds_groups_by_seed_suffix_and_keeps_lpdual_only():
    from src.mkp import seeds
    st = lambda d: {"diff": d, "win": 0.0, "lose": 0.0, "p": 1.0}
    res = {"paired": {"g_s0 vs greedy_lpdual": st(1), "g_s1 vs greedy_lpdual": st(2),
                      "g_s0+core20 vs lpdual+core20": st(3), "g_s0 vs greedy_dual": st(9)}}
    out = seeds.summarize(res)
    assert [s["diff"] for s in out["g vs greedy_lpdual"]] == [1, 2]
    assert set(out) == {"g vs greedy_lpdual", "g+core20 vs lpdual+core20"}


@pytest.mark.parametrize("case", CASES)
def test_solve_highs_matches_brute_force_and_keeps_warm_start(case):
    pytest.importorskip("highspy")
    from src.mkp.mkp import solve_highs
    W, v, c = inst(*case)
    x, val, proven = solve_highs(W, v, c)
    assert proven and feasible(W, x, c) and val == v @ x == brute_force(W, v, c)
    # with no time to search, a warm start still returns at least the start value
    x0 = greedy(lp_dual_key(W, v, c), W, c)
    xw, valw, _ = solve_highs(W, v, c, time_limit=1e-6, x0=x0)
    assert feasible(W, xw, c) and valw >= v @ x0


def test_anytime_warm_start_rows(tmp_path):
    pytest.importorskip("highspy")
    d = tmp_path / "t"
    _write_dir(d, 2)
    res = anytime.run_dir(d, {}, windows=[4], budget_ms=[1, 5000], device=torch.device("cpu"),
                          warm_start=True)
    s, pi = res["summary"], res["per_instance"]
    assert s["highs_warm@5000ms"]["ratio"] == pytest.approx(1.0)
    # warm start never ends below the greedy it starts from
    assert all(a >= g - 1e-12 for a, g in zip(pi["highs_warm@1ms"], pi["greedy_lpdual"]))
    assert all(a >= g - 1e-12 for a, g in zip(pi["highs_warm=lpdual+core4"], pi["greedy_lpdual"]))
    assert "lpdual+core4 vs highs_warm=lpdual+core4" in res["paired"]
    assert "hpy=lpdual+core4" in s


def test_core_highspy_rows(tmp_path):
    pytest.importorskip("highspy")
    from src.mkp import core_highspy
    from src.mkp.mkp import solve_highs
    W, v, c = inst(*CASES[0])
    key = lp_dual_key(W, v, c)
    # the window ILP is solved to optimality, so the library cannot change its value
    a, b = (subset_ilp(key, W, v, c, top_m=4, core=True, solver=s) for s in (solve_exact, solve_highs))
    assert v @ a == v @ b
    d = tmp_path / "t"
    _write_dir(d, 3)
    gnn.save_model(gnn.MKPGNN(2, 2, 8, 1), tmp_path / "g.pt", True, 8, 1)
    rows = core_highspy.run_dir(d, windows=[12], budget_ms=[5000], workers=2,
                                models=[("g", tmp_path / "g.pt")])
    names = ("greedy", "core12", "full12", "warm12", "g+core12", "g+warm12", "warm@5000", "full@5000")
    assert set(rows) == {k + s for k in names for s in ("", ":ms")}
    # n = 12: a window of all items is exact whatever the scores
    for k in ("core12", "g+core12", "warm@5000", "full@5000"):
        assert rows[k] == pytest.approx([1.0] * 3)
    s = core_highspy.summary(rows)
    assert set(s) == {"greedy_lpdual", "lpdual+core12", "g+core12", "highs@5000ms", "highs_warm@5000ms"}
    anytime.plot_dirs([("t", s)], tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 0


def test_orlib_reader_and_senju_toyoda(tmp_path):
    f = tmp_path / "cb.txt"
    # two instances with different shapes; values wrap over lines as in OR-Library
    f.write_text("2\n 3 2 0\n 10 20\n 30\n 1 2 3\n 4 5 6\n 3 10\n 2 1 0\n 7 8 5 6 9\n")
    (W, v, c), (W2, v2, c2) = orlib.read_orlib(f)
    assert W.tolist() == [[1, 2, 3], [4, 5, 6]] and v.tolist() == [10, 20, 30] and c.tolist() == [3, 10]
    assert W2.tolist() == [[5, 6]] and v2.tolist() == [7, 8] and c2.tolist() == [9]
    # overflow per constraint: 6-3=3, 15-10=5 -> denominators 23, 31, 39
    np.testing.assert_allclose(senju_toyoda(W, v, c), [10 / 23, 20 / 31, 30 / 39])
    # order 2, 1, 0: item 2 fills constraint 0, so both greedy variants keep only item 2
    s = senju_toyoda(W, v, c)
    assert greedy(s, W, c).tolist() == orlib.greedy_prefix(s, W, c).tolist() == [0, 0, 1]
    # an item that does not fit ends the prefix greedy but not the normal greedy
    s = np.array([1.0, 3.0, 2.0])
    assert greedy(s, W, c).tolist() == [1, 1, 0]
    assert orlib.greedy_prefix(s, W, c).tolist() == [0, 1, 0]


def test_time_to_opt_trace(capsys):
    pytest.importorskip("highspy")
    from src.mkp import time_to_opt as tto
    trace = [(0.1, 5), (0.3, 9)]
    assert [tto.value_at(trace, t) for t in (0.05, 0.1, 0.2, 1.0)] == [0, 5, 5, 9]
    assert tto.time_to(trace, 6) == 0.3 and tto.time_to(trace, 10) == float("inf")
    insts = [inst(*case) for case in CASES[:3]]
    rows = [tto.run_instance(i, windows=(4, 20), limit=30) for i in insts]
    best = [brute_force(*i) for i in insts]
    for r, b in zip(rows, best):
        for name in ("cold", "warm"):
            assert r[name]["proven"] and r[name]["value"] == b
            assert tto.time_to(r[name]["trace"], b) <= r[name]["total"]
        assert r["core20"][1] == b  # the window holds every item
    assert tto.best_seen(rows, [0] * 3).tolist() == best
    tto.report(rows, best, (4, 20))
    assert "proven cold/warm 3/3 of 3" in capsys.readouterr().out


def test_ablation_arms(capsys):
    pytest.importorskip("highspy")
    from src.mkp import ablation as ab
    from src.mkp.mkp import core_start
    rng = np.random.default_rng(0)
    insts = [inst(*case) for case in CASES[:3]]
    for W, v, c in insts:
        n, g = len(v), greedy(lp_dual_key(W, v, c), W, c)
        # random ties never reorder items with different x_lp
        x_lp = np.round(solve_lp(W, v, c)[0], 9)
        assert np.all(np.diff(x_lp[np.argsort(-ab.score("xlp_rand", W, v, c, rng))]) <= 0)
        order = np.argsort(-lp_dual_key(W, v, c), kind="stable")
        assert 0 <= core_start(order, W, c, 4) <= n - 4
        for name in ab.WINDOWS:  # re-optimising around greedy never loses value
            x, k = ab.window(name, W, v, c, 4, rng, 0.05)
            assert np.all(W @ x <= c) and v @ x >= v @ g and k >= 1
        # all items free: exact
        assert v @ ab.free_items(g, np.arange(n), order, W, v, c) == brute_force(W, v, c)
    rows = [ab.run_instance((i, x), sizes=(4,), draws=2) for i, x in enumerate(insts)]
    assert all(len(r[f"{m}4"]) == (2 if m in ab.RANDOM else 1) for r in rows for m in ab.KEYS + ab.WINDOWS)
    assert ab.col([{"a": [[1, 5, 1], [3, 7, 1]]}], "a", 1).tolist() == [6]
    ab.report("tests", rows, [brute_force(*i) for i in insts])
    assert "lns_rand4" in capsys.readouterr().out


def test_gnn_orlib(capsys, monkeypatch):
    pytest.importorskip("highspy")
    from src.mkp import gnn_orlib as go
    models = {f"{g}_s{k}": (gnn.MKPGNN(d, d, 8, 1).eval(), d == 2)
              for g, d in (("gnn", 1), ("gnn_lp", 2)) for k in (0, 1)}
    monkeypatch.setattr(go, "MODELS", models)
    insts = [inst(*case) for case in CASES[:3]]
    rows = [go.run_instance(i, sizes=(4, 20)) for i in insts]
    best = [brute_force(*i) for i in insts]
    for r, b, (W, v, c) in zip(rows, best, insts):
        assert list(r) == ["lpdual", "scaled", *models]
        assert r["lpdual"]["greedy"][1] == v @ greedy(lp_dual_key(W, v, c), W, c)
        assert r["lpdual"]["overlap4"] == 1 and all(0 <= s["overlap4"] <= 1 for s in r.values())
        assert all(s["4"][1] <= b for s in r.values())
        if len(v) <= 20:  # the window holds every item, so any scores give the optimum
            assert all(s["20"][1] == b for s in r.values())
    go.report("tests", rows, best)
    out = capsys.readouterr().out
    assert "of 2 |" in out and "gnn_lp better/worse than gnn" in out
    # one shared reference: raised by a better value, never lowered; rho and overlap are ignored
    assert go.seen([{"a": {"rho": 99.0, "greedy": [0, 5], "4": [0, 7], "overlap4": 99}}] * 2, [6, 9]) == [7, 9]


def test_gnn_orlib_equal_time(capsys, monkeypatch):
    """lpdual gets at most the time the model took, and its rows feed the report."""
    pytest.importorskip("highspy")
    import time

    from src.mkp import gnn_orlib as go
    W, v, c = inst(200, 10, 0.5, 0)  # a window of 100 items takes far longer than 0.3 s
    t = time.perf_counter()
    x = go.lpdual_within(W, v, c, 100, 0.3)
    assert time.perf_counter() - t < 2 and feasible(W, x, c)
    monkeypatch.setattr(go, "MODELS", {f"gnn_lp_s{k}": (gnn.MKPGNN(2, 2, 8, 1).eval(), True) for k in (0, 1)})
    insts = [inst(*case) for case in CASES[:3]]
    rows = [go.run_instance(i, sizes=(4,), equal_time=True) for i in insts]
    best = [brute_force(*i) for i in insts]
    for r, b in zip(rows, best):
        assert "lpdual@4" not in r["lpdual"] and "lpdual@4" not in r["scaled"]
        assert all(0 < r[s]["lpdual@4"][1] <= b for s in ("gnn_lp_s0", "gnn_lp_s1"))
    go.report("tests", rows, best)
    assert "lpdual@4 in the time of gnn_lp" in capsys.readouterr().out
    # the equal-time value also counts toward the shared reference
    assert go.seen([{"a": {"4": [0, 7], "lpdual@4": [0, 8]}}], [6]) == [8]


def test_gnn_orlib_grow():
    """The time lpdual left unused goes to larger windows; the result never drops below greedy."""
    pytest.importorskip("highspy")
    from src.mkp import gnn_orlib as go
    W, v, c = inst(*CASES[0])
    g = int(v @ greedy(lp_dual_key(W, v, c), W, c))
    row = {"lpdual": {"greedy": [0.001, g], "4": [0.01, g]},
           "gnn_lp_s0": {"4": [5.0, g], "lpdual@4": [0.01, 0]},   # finished early, no solution
           "gnn_lp_s1": {"4": [0.01, g], "lpdual@4": [0.01, 0]}}  # stopped by the limit
    out = go.grow((W, v, c), row, 4)
    assert out["gnn_lp_s0"]["lpdual@4+"][1] == brute_force(W, v, c)
    assert out["gnn_lp_s1"]["lpdual@4+"] == [0.01, g]
    assert out["gnn_lp_s0"]["lpdual@4"] == [0.01, 0] and "lpdual@4+" not in out["lpdual"]


def test_fixed_budget(capsys, monkeypatch):
    """Both keys get the same budget, keep greedy as a floor and reach the optimum once a window holds all items."""
    pytest.importorskip("highspy")
    from src.mkp import fixed_budget as fb
    W, v, c = inst(*CASES[0])
    g = int(v @ greedy(lp_dual_key(W, v, c), W, c))
    steps = fb.anytime(lp_dual_key, W, v, c, budget=5.0, M=4)
    assert [s[0] for s in steps] == [0, 4, 10] and steps[0][2] == g
    assert steps[-1][0] == len(v) and steps[-1][2] == brute_force(W, v, c)
    assert all(a[1] < b[1] and a[2] <= b[2] for a, b in zip(steps, steps[1:]))
    assert fb.anytime(lp_dual_key, W, v, c, budget=0.0, M=4) == [[0, pytest.approx(0, abs=1), g]]
    big = inst(200, 10, 0.5, 0)  # a window of 100 items takes far longer than 0.3 s
    steps = fb.anytime(lp_dual_key, *big, budget=0.3, M=100)
    assert steps[-1][1] < 2 and len(steps) == 2

    monkeypatch.setattr(fb, "MODELS", {f"gnn_lp_s{k}": (gnn.MKPGNN(2, 2, 8, 1).eval(), True) for k in (0, 1)})
    insts = [inst(*case) for case in CASES[:3]]
    rows = [fb.run_instance(i, budget=1.0) for i in insts]
    assert all(list(r) == ["lpdual", "gnn_lp_s0", "gnn_lp_s1"] for r in rows)
    # the difference is gap lpdual - gap gnn_lp: positive when the GNN is better
    rows = [{"lpdual": [[0, 1.0, 90]], "gnn_lp_s0": [[0, 1.0, 99]], "gnn_lp_s1": [[0, 1.0, 97]]}] * 3
    d = fb.report("tests", rows, [100] * 3)
    assert d == pytest.approx([8.0] * 3) and "+8.0000" in capsys.readouterr().out
    # second run on the same instances: gaps 5 and 7 against 1 and 3, and lpdual is 2 points worse
    old = [{"lpdual": [[0, 1.0, 88]], "gnn_lp_s2": [[0, 1.0, 95]], "gnn_lp_s3": [[0, 1.0, 93]]}] * 3
    a, b, change, p = fb.compare("tests", rows, old, [100] * 3)
    assert a == pytest.approx([1, 3]) and b == pytest.approx([5, 7]) and change == pytest.approx(2)
    assert p == pytest.approx(0.1056, abs=1e-3)  # t = 4 / sqrt(2), 2 degrees of freedom

    # fourth run: wait for a calm machine, repeated lpdual, random order, tests between groups
    monkeypatch.setattr(fb, "FASTEST", {})
    fb.calm(*insts[0])
    assert 0 < fb.FASTEST[insts[0][0].shape] < 1
    fb.FASTEST[insts[0][0].shape] = 1e-9  # never calm: all tries are used and the last one counts
    runs = []
    monkeypatch.setattr(fb, "anytime", lambda *a: runs.append(a) or len(runs))
    assert not fb.calm(*insts[0]) and fb.calm_anytime(lp_dual_key, insts[0], 1.0, tries=3, patience=0) == 3
    monkeypatch.undo()
    monkeypatch.setattr(fb, "FASTEST", {})
    monkeypatch.setattr(fb, "MODELS", {f"gnn_lp_s{k}": (gnn.MKPGNN(2, 2, 8, 1).eval(), True) for k in (0, 1)})
    r = fb.run_instance(insts[0], budget=1.0, repeats=3)
    assert list(r) == ["lpdual_r0", "lpdual_r1", "lpdual_r2", "gnn_lp_s0", "gnn_lp_s1"]
    assert r["lpdual_r0"][-1][2] == r["lpdual_r2"][-1][2] == brute_force(*insts[0])
    row = {k: [[0, 1.0, x]] for k, x in {"lpdual_r0": 98, "lpdual_r1": 96, "gnn_lp_n50_s0": 95, "gnn_lp_n50_s1": 93,
                                         "gnn_lp_n250_s0": 99, "gnn_lp_n250_s1": 97}.items()}
    out = fb.report_groups("tests", [row] * 5, [100] * 5)
    assert {k: round(x[0], 6) for k, x in out.items()} == {("gnn_lp_n250", "gnn_lp_n50"): 4, ("gnn_lp_n250", "lpdual"): 1,
                                                           ("gnn_lp_n50", "lpdual"): -3}
    assert out["gnn_lp_n250", "gnn_lp_n50"][1] == pytest.approx(0.1056, abs=1e-3)


def test_two_way_keeps_its_level():
    """Random seeds and instances, no true difference: about 5% of p values below 0.05, and the mean is right."""
    from src.mkp.fixed_budget import two_way
    rng = np.random.default_rng(0)
    p = [two_way(rng.normal(size=(10, 1)) + 5 * rng.normal(size=(1, 60)) + rng.normal(size=(10, 60)))[2]
         for _ in range(2000)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.065
    mean, half, p = two_way(1 + 0.01 * rng.normal(size=(10, 60)))
    assert mean == pytest.approx(1, abs=0.01) and half < 0.01 and p < 1e-6


def test_sensitivity():
    from src.mkp.sensitivity import rejected, tost, with_lp
    p = [0.04, 0.001, 0.02, 0.013, 0.9]  # Holm stops at 0.02 > 0.05/3, Benjamini-Hochberg accepts up to 0.04 = 0.05 * 4/5
    assert rejected(p, "bonferroni").tolist() == [False, True, False, False, False]
    assert rejected([0.001, 0.0125, 0.9, 0.024, 0.9], "holm").tolist() == [True, True, False, False, False]
    assert rejected([0.011, 0.001, 0.9], "holm").tolist() == [True, True, False]
    assert rejected([0.03, 0.02, 0.9], "holm").tolist() == [False, False, False]  # 0.03 <= 0.05/1 alone is not enough
    assert rejected(p, "bh").tolist() == [True, True, True, True, False]
    d = np.random.default_rng(0).normal(size=(10, 200)) / 100
    for shift in (0, 0.005, 0.0097, -0.0097, 0.02):
        mean, low, high, q = tost(d - d.mean() + shift)
        assert mean == pytest.approx(shift, abs=1e-12)
        assert (q < 0.05) == (-0.01 < low and high < 0.01)
    assert with_lp(100 * (1 - 90 / 95), 95 / 100) == pytest.approx(10)  # value 90, reference 95, LP bound 100


def test_rezoug_followup_tables():
    # Table 9 of the follow-up gives the class means of its Tables 6-8: guards the transcription
    table9 = [0.26, 0.21, 0.13, 0.34, 0.18, 0.11, 0.18, 0.15, 0.13, 0.76, 0.65, 0.15, 0.52, 0.44, 0.26,
              0.47, 0.35, 0.26, 1.09, 0.82, 0.39, 1.24, 0.86, 0.39, 1.24, 0.84, 0.57]
    assert np.abs(orlib.REZOUG_GAML.mean(2).ravel() - table9).max() < 0.01
    assert orlib.REZOUG_BEST4[0, 0].tolist() == [0, 0, 4.11, 14.71, 3.93]  # class 5.100, tightness 0.25
    rows = [{"k": i} for i in range(270)]  # class-major, then tightness, ten instances each
    assert orlib.followup(rows, "k")[1, 2].tolist() == [50, 51, 52, 53, 54]
