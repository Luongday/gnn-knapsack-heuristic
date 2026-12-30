# CLAUDE.md

Research project: can GNN / RL heuristics beat classical solvers on knapsack problems?
Two finished studies, both null results (learned models collapse to the classical greedy key;
the gains come from exact search on a subset, not from learning):

- Main report in paper form, both problems: `docs/bao_cao.md`. The two reports below are its appendices.
- 0/1 knapsack: `docs/negative_result.md`, code in `src/gnn`, `src/rl`, `src/solvers`, `src/core`.
- Multi-dimensional knapsack (MKP, current direction): `docs/mkp_result.md`, code in `src/mkp/`.

Reports and README are written in Vietnamese. Code, comments, commits and PRs are in English.

## Environment

- Python: `.venv/bin/python` (3.14, torch 2.14.1+cu130). GPU: RTX 5060 Laptop 8 GB (`--device cuda`).
  WSL2 with 16 logical CPUs and about 10 GB RAM: keep parallel jobs at 4 workers or fewer
  (more workers slow each other down and distort timings).
- Run everything from the repo root as modules: `.venv/bin/python -m src.mkp.evaluate ...`.
- `tail` is aliased oddly in this shell; use `/usr/bin/tail -n N`.
- `pkill -f <script>.py` from a Bash tool call kills the calling shell too. Use `pgrep` and kill by PID.
- Pisinger `genhard` seeds by instance id: generate one pool in a single call, then split
  train/val/test by file index.

## Commands

```bash
P=.venv/bin/python
$P -m pytest tests/ -q                     # MKP and report-table tests, CPU, < 15 s
$P -m pytest src/scripts/test_solvers.py -q  # 0/1 KP solver tests
$P -m src.mkp.mkp                          # MKP self-check
# MKP pipeline (data in gitignored data/mkp, models and eval JSON in gitignored results/MKP):
$P -m src.mkp.generate data/mkp/test_n50 --count 200 --n 50 --m 5 --seed 2
$P -m src.mkp.gnn --train data/mkp/train --val data/mkp/val --out results/MKP/gnn_lp.pt --lp_feats
$P -m src.mkp.evaluate --test_dirs data/mkp/test_n50 data/mkp/test_n100 \
    --models gnn_lp=results/MKP/gnn_lp.pt --budget_ms 5 10 20 50 200 --top_m 20 \
    --out results/MKP/eval_v2_m20.json
```

A full MKP evaluation takes about 20 minutes (M=20) to 40 minutes (M=30). Run it in the background.

## Evaluation rules (learned the hard way)

- Compare against the strongest classical baseline, not a convenient one. For MKP that is
  `lp_dual_key` (greedy by x_lp, dual-efficiency tie-break), not plain dual efficiency.
- Report paired statistics (mean diff, win/lose, Wilcoxon p) from per-instance results, and
  save the per-instance results so the numbers can be recomputed.
- Never pick hyperparameters (window size, budgets, checkpoints) on the test sets. Use `val`,
  or report every setting tried.
- Time every method under the same conditions: CPU, single thread, model and LP time included.
- Tables in `docs/bao_cao.md` are verbatim subsets of appendix tables, each with a `<!-- source: ... -->` comment.
  Change the appendix first, then the main report, then run `python -m src.mkp.check_tables`.
- Exact solves use `mip_rel_gap=0`. Note when a result is within solver tolerance.

## Git

- Branch from `dev` (local `main` goes stale), open a PR with `gh pr create --base main`,
  then merge with `gh pr merge <n> --merge`. Self-merge is pre-approved.
- After a merge: `git checkout dev && git pull origin main && git push origin dev && git fetch && git branch -f main origin/main`.
- Never commit `.claude/settings.local.json`, `.env`, `.cursor/`, `.mcp.json`, `data/`, `results/`
  or checkpoints. They are in `.gitignore`.

## Agents

Reusable roles live in `.claude/agents/` and can be used as subagents or teammates:
`architecture-reviewer` (read-only), `test-writer` (writes only under `tests/`), and
`critic` (read-only devil's advocate on result claims).
