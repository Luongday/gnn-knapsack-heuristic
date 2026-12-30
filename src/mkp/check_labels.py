"""Prove the optimum of stored MKP instances with gap 0 and compare with the stored labels.

Older test sets were labelled with HiGHS' default gap 1e-4, so a label can be slightly low.

Usage: python -m src.mkp.check_labels data/mkp/test_n50 data/mkp/test_n100 [--out labels.json]
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.mkp.mkp import load_instance, solve_highs


def check(path):
    W, v, c, x, label = load_instance(path)
    y, value, proven = solve_highs(W, v, c, 1800, x0=x)
    assert np.all(W @ y <= c) and np.all(W @ x <= c) and v @ x == label and v @ y == value, path
    return path.name, int(label), int(value), bool(proven)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = {}
    with Pool(args.workers) as pool:
        for d in args.dirs:
            rows = out[str(d)] = pool.map(check, sorted(d.glob("*.npz")), chunksize=1)
            assert rows, f"no .npz in {d}"
            print(f"{d}: {sum(r[3] for r in rows)}/{len(rows)} proven, label below the optimum on "
                  f"{sum(r[2] > r[1] for r in rows)}, max relative gap "
                  f"{max((r[2] - r[1]) / r[2] for r in rows):.1e}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(out))
