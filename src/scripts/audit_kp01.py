"""Checks behind docs/negative_result.md, from saved results.

1. Paired comparison of every solver with Greedy (per-instance ratios, Wilcoxon).
2. Is dqn_best.pt a trained network? Compares it with the network the training seed
   initialises, before any gradient update, and scores best, last and fresh networks.

Usage (repo root): python src/scripts/audit_kp01.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rl.DQN.train_dqn import QNetwork, evaluate_dqn_on_set, load_instances_for_training, set_seed

RESULTS = {"small": "results/compare_small", "n100": "results/compare_n100",
           "n200": "results/compare_n200", "pisinger_t5": "results/P5/compare"}
T5 = "type_05_almost_strongly_corr"
DQN = {"results/DQN": [f"data/cross_scale/test_{t}" for t in ("small", "n100", "n200")],
       "results/P5/DQN": [f"data/pisinger_t5/test/{T5}"]}


def paired(name, path):
    d = pd.read_csv(f"{path}/compare/merged_results.csv")
    greedy = d.greedy_value / d.dp_value
    print(f"\n== {name} ({len(d)} instances), Greedy {greedy.mean():.4f}")
    for s in ("gnn_eval", "gnnDP_dp", "reinforce_eval", "dqn", "s2v_dqn", "ga", "bb"):
        ratio = d[f"{s}_value"] / d.dp_value
        x = (ratio - greedy).round(9)
        same = np.mean([set(json.loads(a)) == set(json.loads(b))
                        for a, b in zip(d[f"{s}_selected_items"], d.greedy_selected_items)])
        p = wilcoxon(x).pvalue if x.any() else 1.0
        print(f"  {s:15} {ratio.mean():.4f}  diff {x.mean():+.5f}  win/lose {(x > 0).sum()}/{(x < 0).sum()}"
              f"  p {p:.1e}  same set {same:.3f}")


def dqn_init(run, tests, seeds=20):
    ck = {k: torch.load(f"{run}/{f}.pt", map_location="cpu", weights_only=False)
          for k, f in (("best", "dqn_best"), ("last", "dqn"))}
    shape = ck["best"]["state_dim"], ck["best"]["hidden_dim"]
    set_seed(json.loads(Path(run, "train_meta.json").read_text())["seed"])
    init = QNetwork(*shape).state_dict()
    nets = {}
    for k, c in ck.items():
        nets[k] = QNetwork(*shape)
        nets[k].load_state_dict(c["model_state"])
        delta = max((init[n] - w).abs().max().item() for n, w in c["model_state"].items())
        print(f"\n{run} {k}: max |weight - initial weight| = {delta:.3g}", end="")
    print()

    def score(net, inst):
        return evaluate_dqn_on_set(net, inst, torch.device("cpu"), limit=len(inst))["avg_ratio"]
    for t in tests:
        inst = load_instances_for_training(Path(t))
        fresh = []
        for s in range(seeds):
            torch.manual_seed(s)
            fresh.append(score(QNetwork(*shape), inst[:50]))
        best50 = score(nets["best"], inst[:50])
        print(f"  {t}: best {score(nets['best'], inst):.4f}, last {score(nets['last'], inst):.4f}; first 50: "
              f"best {best50:.4f}, {sum(abs(f - best50) < 5e-5 for f in fresh)}/{seeds} fresh networks equal it")


if __name__ == "__main__":
    for item in RESULTS.items():
        paired(*item)
    for item in DQN.items():
        dqn_init(*item)
