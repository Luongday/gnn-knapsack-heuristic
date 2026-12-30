"""Time every 0/1 knapsack method under the same conditions: CPU, one thread, one process.

Neural times include graph construction, inference and decode. Methods alternate on each
instance, so machine noise hits all of them alike; ratios are against the exact DP.

Usage (repo root): python src/scripts/time_kp01.py [--runs 3] [--out results/time_kp01.json]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.decode_utils import dp_subset_decode, greedy_feasible_decode
from src.core.instance_loader import load_instance
from src.gnn.Knapsack_GNN.Graph_builder import build_knapsack_graph_inference
from src.gnn.Knapsack_GNN.model import load_checkpoint
from src.solvers.BB.bb_baseline_eval import solve_knapsack_bb
from src.solvers.DP.dp_baseline_eval import solve_knapsack_dp
from src.solvers.Greedy.greedy_baseline_eval import solve_knapsack_greedy

GNN, P5 = "results/GNN/gnn_best.pt", "results/P5/GNN/gnn_best.pt"
SETS = {"small": ("data/cross_scale/test_small", GNN), "n100": ("data/cross_scale/test_n100", GNN),
        "n200": ("data/cross_scale/test_n200", GNN),
        "pisinger_t5": ("data/pisinger_t5/test/type_05_almost_strongly_corr", P5)}


def methods(model):
    def probs(W, V, C):
        with torch.no_grad():
            g = build_knapsack_graph_inference(W.tolist(), V.tolist(), C, k=16, graph_type="knn")
            return torch.sigmoid(model(g)).view(-1)

    def tensors(*arrays):
        return [torch.tensor(a, dtype=torch.float32) for a in arrays]

    def ratio_dp(W, V, C):
        w, v = tensors(W, V)
        return np.flatnonzero(dp_subset_decode(v / w, w, v, C, top_m=30))

    def gnn(W, V, C):
        return np.flatnonzero(greedy_feasible_decode(probs(W, V, C), *tensors(W), C))

    def gnn_dp(W, V, C):
        return np.flatnonzero(dp_subset_decode(probs(W, V, C), *tensors(W, V), C, top_m=30))

    return {"greedy": solve_knapsack_greedy, "ratio+DP30": ratio_dp, "dp": solve_knapsack_dp,
            "bb": lambda W, V, C: solve_knapsack_bb(W, V, C, max_nodes=2_000_000, timeout_sec=5)[0],
            "gnn": gnn, "gnn+DP30": gnn_dp}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results/time_kp01.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = {}
    for name, (d, ckpt) in SETS.items():
        inst = [load_instance(p) for p in sorted(Path(d).glob("*.npz"))]
        assert inst, f"no .npz in {d}"
        model = load_checkpoint(ckpt, torch.device("cpu"), dropout=0.0).eval()
        solvers = methods(model)
        rows = out[name] = {m: {"ms": [[] for _ in range(args.runs)], "value": []} for m in solvers}
        for solve in solvers.values():
            solve(*inst[0][:2], int(inst[0][2]))  # warm-up, not timed
        for run in range(args.runs):
            for W, V, C in inst:
                for m, solve in solvers.items():
                    t = time.perf_counter()
                    x = np.asarray(solve(W, V, int(C)), dtype=int)
                    rows[m]["ms"][run].append((time.perf_counter() - t) * 1e3)
                    assert W[x].sum() <= C, (name, m)
                    if run == 0:
                        rows[m]["value"].append(int(V[x].sum()))
        for m, r in rows.items():
            means = np.mean(r["ms"], axis=1)
            print(f"{name:12} {m:11} ratio {np.mean(np.divide(r['value'], rows['dp']['value'])):.5f}  "
                  f"ms mean {np.mean(means):8.2f} (runs {means.min():.2f}-{means.max():.2f})  "
                  f"median {np.median(r['ms']):8.2f}", flush=True)
    args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
