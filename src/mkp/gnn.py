"""Bipartite item-constraint GNN for MKP, trained on optimal solutions (BCE).

Graph: n item nodes, m constraint nodes, complete bipartite edges with
coefficient a_ij = n * w_ij / c_j (scaled so it does not shrink with n).
Message passing is dense ([B, m, n, H]); m is small so this is cheap.

Item features deliberately exclude any greedy efficiency key (lesson from
docs/negative_result.md): v_i / max v, plus LP relaxation x_lp when --lp_feats.

Usage:
  python -m src.mkp.gnn --train data/mkp/train --val data/mkp/val \
      --out results/MKP/gnn_lp.pt --lp_feats --device cuda
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.mkp.mkp import greedy, load_instance, solve_lp


def featurize(W, v, c, lp_feats: bool):
    """Returns item feats [n, Fi], constraint feats [m, Fc], coefficients [m, n]."""
    m, n = W.shape
    A = n * W / c[:, None]
    item = [v / v.max()]
    cons = [c / W.sum(axis=1)]
    if lp_feats:
        x_lp, u = solve_lp(W, v, c)
        item.append(x_lp)
        cons.append(u * c / max(float(v @ x_lp), 1e-9))  # share of LP bound per constraint
    f = lambda cols: torch.tensor(np.stack(cols, axis=1), dtype=torch.float32)
    return f(item), f(cons), torch.tensor(A, dtype=torch.float32)


class Layer(nn.Module):
    def __init__(self, H: int):
        super().__init__()
        self.wi, self.wc = nn.Linear(H, H), nn.Linear(H, H, bias=False)
        self.we = nn.Linear(1, H, bias=False)
        self.to_c, self.to_i = nn.Linear(H, H), nn.Linear(H, H)
        self.ln_c, self.ln_i = nn.LayerNorm(H), nn.LayerNorm(H)

    def forward(self, h, g, A):
        e = torch.relu(self.wi(h)[:, None] + self.wc(g)[:, :, None] + self.we(A[..., None]))
        g = self.ln_c(g + self.to_c(e.mean(2)))
        h = self.ln_i(h + self.to_i(e.mean(1)))
        return h, g


class MKPGNN(nn.Module):
    def __init__(self, item_dim: int, cons_dim: int, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.item_in, self.cons_in = nn.Linear(item_dim, hidden), nn.Linear(cons_dim, hidden)
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, xi, xc, A):  # [B,n,Fi], [B,m,Fc], [B,m,n] -> logits [B,n]
        h, g = self.item_in(xi), self.cons_in(xc)
        for layer in self.layers:
            h, g = layer(h, g, A)
        return self.head(h).squeeze(-1)


def load_dir(d: Path, lp_feats: bool):
    insts = [load_instance(f) for f in sorted(Path(d).glob("instance_*.npz"))]
    feats = [featurize(W, v, c, lp_feats) for W, v, c, _, _ in insts]
    return insts, feats


def stack(feats, insts):
    xi, xc, A = (torch.stack(t) for t in zip(*feats))
    y = torch.tensor(np.stack([x for *_, x, _ in insts]), dtype=torch.float32)
    return xi, xc, A, y


@torch.no_grad()
def predict(model, feat, device) -> np.ndarray:
    model.eval()
    xi, xc, A = (t[None].to(device) for t in feat)
    return torch.sigmoid(model(xi, xc, A))[0].cpu().numpy()


def greedy_ratio(model, insts, feats, device) -> float:
    return float(np.mean([v @ greedy(predict(model, f, device), W, c) / opt
                          for (W, v, c, _, opt), f in zip(insts, feats)]))


def save_model(model, path: Path, lp_feats: bool, hidden: int, layers: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "lp_feats": lp_feats,
                "hidden": hidden, "layers": layers}, path)


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    model = MKPGNN(2 if ck["lp_feats"] else 1, 2 if ck["lp_feats"] else 1,
                   ck["hidden"], ck["layers"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["lp_feats"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lp_feats", action="store_true")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tr_insts, tr_feats = load_dir(args.train, args.lp_feats)
    va_insts, va_feats = load_dir(args.val, args.lp_feats)
    xi, xc, A, y = (t.to(device) for t in stack(tr_feats, tr_insts))  # train set must share (m, n)

    model = MKPGNN(xi.shape[-1], xc.shape[-1], args.hidden, args.layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best, t0 = -1.0, time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm, total = torch.randperm(len(y), device=device), 0.0
        for k in range(0, len(y), args.batch):
            b = perm[k:k + args.batch]
            loss = loss_fn(model(xi[b], xc[b], A[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        if ep % 5 == 0 or ep == args.epochs:
            r = greedy_ratio(model, va_insts, va_feats, device)
            tag = ""
            if r > best:
                best, tag = r, " *"
                save_model(model, args.out, args.lp_feats, args.hidden, args.layers)
            print(f"ep {ep:3d} loss {total / len(y):.4f} val_greedy_ratio {r:.4f}"
                  f" {time.perf_counter() - t0:.0f}s{tag}", flush=True)
    print(f"best val greedy ratio {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
