"""Seed variance: paired stats of every seed against lpdual, from evaluate.py JSON.

Models named <prefix>_s<k> in the eval file count as seeds of one model.

Usage:
  python -m src.mkp.seeds results/MKP/eval_seeds_m20.json results/MKP/eval_seeds_m30.json
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np


def summarize(res: dict) -> dict:
    """{comparison without seed suffix: [per-seed paired stats]}."""
    out = {}
    for k, st in res["paired"].items():
        if k.split(" vs ")[1].startswith(("lpdual", "greedy_lpdual")):
            out.setdefault(re.sub(r"_s\d+", "", k), []).append(st)
    return out


def main() -> None:
    for path in sys.argv[1:]:
        for d, res in json.loads(open(path).read()).items():
            print(f"\n== {path} :: {d}")
            for k, sts in summarize(res).items():
                diffs = np.array([s["diff"] for s in sts])
                ps = [s["p"] for s in sts]
                print(f"  {k:36} seeds {len(sts)}  diff {diffs.mean():+.5f} ± {diffs.std(ddof=1):.5f}"
                      f"  [{diffs.min():+.5f}, {diffs.max():+.5f}]  p<0.05: {sum(p < 0.05 for p in ps)}"
                      f"  p: {' '.join(f'{p:.2g}' for p in ps)}")


if __name__ == "__main__":
    main()
