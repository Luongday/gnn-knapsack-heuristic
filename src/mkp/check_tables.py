"""Recompute the tables of docs/mkp_result.md (sections 2 to 2.16) from saved results.

Not recomputed: numbers quoted from Rezoug et al. and the exact-solver row of section 2.

Each cell must equal the recomputed value rounded to the precision printed in the cell. The tables of
docs/bao_cao.md must be verbatim subsets of the tables in the two appendices. Prints the mismatches
and exits with status 1 if there are any. Reads only, takes under a minute:

    .venv/bin/python -m src.mkp.check_tables
"""

import contextlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t as student, ttest_1samp, ttest_ind, wilcoxon

from src.mkp.ablation import load
from src.mkp.fixed_budget import compare, group_gaps, two_way
from src.mkp.gnn_orlib import seen
from src.mkp.orlib import REZOUG_BEST4, REZOUG_GAML, followup, read_results
from src.mkp.sensitivity import budget_p, budget_pairs, rejected, tost, with_lp

R = 'results/MKP/'
DOC = Path('docs/mkp_result.md').read_text()
n = [0, 0]  # cells checked, mismatches


def J(name):
    return json.loads(Path(R + name).read_text())


def section(heading, doc=DOC):
    return re.split(r'\n#{2,3} ', doc.split('\n' + heading, 1)[1], maxsplit=1)[0]


def tables(text):
    """Markdown tables in `text` as lists of rows of plain cells, without the separator rows."""
    out, cur = [], []
    for line in text.splitlines() + ['']:
        if line.strip().startswith('|'):
            cur.append([c.strip().replace('*', '') for c in line.strip().strip('|').split('|')])
        elif cur:
            out.append([r for r in cur if not set(''.join(r)) <= set('-: ')])
            cur = []
    return out


def check_main_report(text=None):
    """Tables of the main report against the appendix tables named in their source comments.

    Columns are matched by header from left to right, because some headers (`p`) repeat. Returns the
    number of rows compared and the list of errors.
    """
    text = text or Path('docs/bao_cao.md').read_text()
    parts = re.split(r'<!-- source: (\S+) (.+?) -->\n', text)
    errors = ['table without a source comment'] * len(tables(parts[0]))
    rows = 0
    for path, heading, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        (header, *body_rows), *untagged = tables(body)
        errors += ['table without a source comment'] * len(untagged)
        source = set()
        for src_header, *src_rows in tables(section(heading, Path(path).read_text())):
            cols, start = [], 0
            for name in header:
                if name not in src_header[start:]:
                    break
                cols.append(src_header.index(name, start))
                start = cols[-1] + 1
            else:
                source |= {tuple(r[c] for c in cols) for r in src_rows}
        rows += len(body_rows)
        errors += [f'{path} {heading}: {r}' for r in body_rows if tuple(r) not in source]
    return rows, errors


def chk(where, cell, value):
    """Compare a printed cell with the recomputed value at the printed precision."""
    n[0] += 1
    s = cell.replace('−', '-').replace('+', '').replace('%', '').split(' ')[0]
    if 'e' in s:
        ok = abs(value - float(s)) <= 0.5 * 10.0 ** int(s.split('e')[1]) * 1.02
    else:
        digits = len(s.split('.')[1]) if '.' in s else 0
        ok = abs(value - float(s)) <= 0.5 * 10 ** -digits * 1.0001 + 1e-12
    if not ok:
        n[1] += 1
        print('MISMATCH', where, 'doc', cell, 'data', value)


def W(a, b, decimals=9):
    d = np.round(np.array(a) - np.array(b), decimals)
    return float(wilcoxon(d).pvalue) if d.any() else 1.0


def val(tr, t):
    return max([v for s, v in tr if s <= t] or [0])


def ttb(c, b, n):
    for f in sorted(Path(R).glob(f'time_to_opt_{c}_r*.json')):
        d = json.loads(f.read_text())
        for i in range(n):
            r = d[f'{c}-{i:02d}']
            b[i] = max(b[i], r['cold']['value'], r['warm']['value'], *(v[1] for q, v in r.items() if q.startswith('core')))
    return b


def check_2_to_2_7():
    """Main table, paired tests, seeds, anytime and equal-time highspy."""
    D = {'n50': 'data/mkp/test_n50', 'n100': 'data/mkp/test_n100'}
    e20, e30 = (J('eval_v2_m20.json'), J('eval_v2_m30.json'))
    for r in tables(section('## 2. Kết quả'))[0][1:]:
        k = r[0]
        for j, nn in ((1, 'n50'), (3, 'n100')):
            if k.startswith('exact'):
                continue
            src = (e30 if k.endswith('30') else e20)[D[nn]]
            chk(f'§2 {k} {nn}', r[j], src[k])
            chk(f'§2 {k} {nn} ms', r[j + 1], src[k + ':ms'])
            assert abs(np.mean(src['per_instance'][k]) - src[k]) < 1e-12

    def ps(src, name):
        return np.array(src['per_instance'][name])
    for r in tables(section('### 2.2'))[0][1:]:
        nn, proc, base = r[:3]
        src = (e30 if proc == 'core30' else e20)[D[nn]]
        a, b = ('gnn_lp', 'greedy_' + base) if proc == 'greedy' else (f'gnn_lp+{proc}', f'{base}+{proc}')
        d = ps(src, a) - ps(src, b)
        for c, x in zip(r[3:], (d.mean(), 100 * (d > 0).mean(), 100 * (d < 0).mean(), W(ps(src, a), ps(src, b)))):
            chk(f'§2.2 {r[:3]}', c, x)
    for r in tables(section('### 2.3'))[0][1:]:
        src = e20[D[r[0]]]
        a, b = (ps(src, 'lpdual+core20'), ps(src, 'highs@200ms'))
        d = a - b
        for c, x in zip(r[2:], (d.mean(), 100 * (d > 0).mean(), 100 * (d < 0).mean(), W(a, b))):
            chk(f'§2.3 {r[0]}', c, x)
    for r in tables(section('### 2.4'))[0][1:]:
        m = r[0].split()[0]
        for c, key, f in ((r[1], 'rho_dual', 1), (r[2], 'rho_xlp', 1), (r[3], 'same_as_dual', 100)):
            for t, nn in zip(c.split(' / '), ('n50', 'n100')):
                chk(f'§2.4 {m} {key} {nn}', t, f * e20[D[nn]][f'{m}:{key}'])
    r1 = J('core_highspy_r1.json')
    r2 = J('core_highspy_r2.json')
    r3 = J('core_highspy_r3.json')
    S = {M: J(f'eval_seeds_m{M}.json') for M in (10, 15, 20, 30)}
    for r in tables(section('### 2.5'))[0][1:]:
        nn, proc = r[:2]
        if proc == 'greedy':
            src = S[20][D[nn]]['per_instance']
            b = 'greedy_lpdual'
            nm = 'gnn_lp_s%d'
        elif proc == 'core25':
            src = r1[D[nn]]
            b = 'core25'
            nm = 'gnn_lp_s%d+core25'
        else:
            src = S[int(proc[4:])][D[nn]]['per_instance']
            b = 'lpdual+' + proc
            nm = 'gnn_lp_s%d+' + proc
        ds = [np.mean(np.array(src[nm % s]) - src[b]) for s in range(5)]
        p = [W(src[nm % s], src[b]) for s in range(5)]
        a, sd = r[2].split(' ± ')
        chk(f'§2.5 {r[:2]} mean', a, np.mean(ds))
        chk(f'§2.5 {r[:2]} sd', sd, np.std(ds, ddof=1))
        lo, hi = r[3].strip('[]').split(', ')
        chk(f'§2.5 {r[:2]} min', lo, min(ds))
        chk(f'§2.5 {r[:2]} max', hi, max(ds))
        chk(f'§2.5 {r[:2]} sig', r[4].split('/')[0], sum((x < 0.05 for x in p)))
    for r in tables(section('### 2.5'))[1][1:]:
        nn, proc, base = r[:3]
        src = S[10 if proc == 'greedy' else int(proc[4:])][D[nn]]['per_instance']
        suffix, b = ('', 'greedy_' + base) if proc == 'greedy' else ('+' + proc, f'{base}+{proc}')
        g = np.mean([src[f'gnn_lp_s{s}{suffix}'] for s in range(5)], axis=0)
        d = np.round(g - src[b], 9)
        for c, x in zip(r[3:], (d.mean(), 100 * (d > 0).mean(), 100 * (d < 0).mean(), W(g, src[b]))):
            chk(f'§2.5b {r[:3]}', c, x)
    A = {nn: J(f'anytime_{nn}.json')[D[nn]] for nn in D}
    for r in tables(section('### 2.6'))[0][1:]:
        s = A[r[0]]
        c = 'lpdual+' + r[1]
        P = s['per_instance']
        g = 'gnn_lp+' + r[1]
        v = (np.mean(P[c + ':ms']), np.mean(P[c]), np.mean(P['highs=' + c]), np.mean(P[c]) - np.mean(P['highs=' + c]), W(P[c], P['highs=' + c]), np.mean(P[g]) - np.mean(P[c]), W(P[g], P[c]))
        for x, y in zip(r[2:], v):
            chk(f'§2.6 {r[:2]}', x, y)
    runs = (r1, r2, r3)
    m3 = lambda nn, k: np.mean([x[D[nn]][k] for x in runs], axis=0)
    T = tables(section('### 2.7'))
    for r in T[0][1:]:
        nn, M = r[:2]
        a, b, c = (m3(nn, k + M) for k in ('core', 'full', 'warm'))
        v = (m3(nn, 'core' + M + ':ms').mean(), a.mean(), b.mean(), c.mean(), (a - b).mean(), W(a, b), (a - c).mean(), W(a, c))
        for x, y in zip(r[2:], v):
            chk(f'§2.7 {r[:2]}', x, y)
    for r in T[1][1:]:
        for j, nn in ((1, 'n50'), (4, 'n100')):
            chk(f'§2.7 B {r[0]} {nn} cold', r[j], m3(nn, 'full@' + r[0]).mean())
            chk(f'§2.7 B {r[0]} {nn} warm', r[j + 1], m3(nn, 'warm@' + r[0]).mean())
            chk(f'§2.7 B {r[0]} {nn} ms', r[j + 2], m3(nn, 'warm@' + r[0] + ':ms').mean())
    G = J('core_highspy_gnn.json')
    for r in T[2][1:]:
        for j, nn in ((1, 'n50'), (3, 'n100')):
            x = G[D[nn]]
            ds = []
            p = []
            for s in range(5):
                a, b = (x[f'gnn_lp_s{s}+core{r[0]}'], x[f'gnn_lp_s{s}+warm{r[0]}'])
                ds.append(np.mean(np.array(a) - b))
                p.append(W(a, b))
            a, sd = r[j].split(' ± ')
            w = f'§2.7 gnn M{r[0]} {nn}'
            chk(w, a, np.mean(ds))
            chk(w, sd, np.std(ds, ddof=1))
            chk(w, r[j + 1].split('/')[0], sum((q < 0.05 for q in p)))


def check_2_8():
    """Greedy keys on all OR-Library classes."""
    T = tables(section('### 2.8'))
    o = J('orlib_greedy.json')
    cl = T[0][0][1:10]
    key = {'greedy scaled': 'scaled', 'greedy Senju–Toyoda': 'senju_toyoda', 'greedy dual': 'dual', 'greedy lpdual': 'lpdual'}
    for r in T[0][1:]:
        if r[0] in key:
            g = {c: np.mean([x[key[r[0]]] for x in o if x['name'].startswith(c + '-')]) for c in cl}
            for c, x in zip(cl, r[1:]):
                chk(f'2.8 {r[0]} {c}', x, g[c])
            chk(f'2.8 {r[0]} all', r[10], np.mean([x[key[r[0]]] for x in o]))
    for z, x in zip(T[1][0][1:5], T[1][1][1:5]):
        chk('2.8 fold ' + z, x, np.mean([a['fold_' + z] for a in o]))
    st, stop, lpd = (followup(o, k) for k in ('senju_toyoda', 'senju_toyoda_prefix', 'lpdual'))
    for r, g in zip(T[2][1:], (REZOUG_BEST4, REZOUG_GAML, st, stop, lpd), strict=True):
        for x, y in zip(r[1:], [*g.mean((0, 2)), g.mean()], strict=True):
            chk('2.8 follow-up ' + r[0], x, y)
    for r, g in zip(T[3][1:], (st, stop, lpd), strict=True):
        d = g - REZOUG_BEST4
        for a, x in enumerate(r[1:]):
            e = d[:, a] if a < 3 else d
            for q, y in zip(x.split(' / '), ((e < -.1).sum(), (abs(e) <= .1).sum(), (e > .1).sum()), strict=True):
                chk('2.8 follow-up counts ' + r[0], q, y)


def check_2_9_and_2_10(bk):
    """Core-ILP against the saved HiGHS incumbent traces."""

    def cls(c, files, all_files):
        D = [J(f) for f in all_files]
        names = sorted(D[0])
        B = {}
        for k in names:
            B[k] = max([bk[k]] + [max(d[k]['cold']['value'], d[k]['warm']['value'], *(v[1] for q, v in d[k].items() if q.startswith('core'))) for d in D])
        return (names, B, [J(f) for f in files])

    def rows(tab, c, names, B, D, off):
        b = np.array([B[k] for k in names])
        for r in tab:
            M = r[off]
            for col, kind in ((off + 1, 's'), (off + 2, 'core')):
                cells = [x.strip() for x in r[col].split('/')]
                for i, d in enumerate(D):
                    x = np.array([d[k]['core' + M] for k in names])
                    chk(f'{c} M{M} {kind} run{i}', cells[i] if len(cells) > 1 else cells[0], x[:, 0].mean() if kind == 's' else 100 * (1 - x[:, 1] / b).mean())
            j = off + 3
            if c == '5.100':
                for d in D:
                    chk(f'{c} M{M} opt', r[j].split('/')[0], sum((d[k]['core' + M][1] >= B[k] for k in names)))
                j += 1
            for h in ('cold', 'warm'):
                g = [x.strip() for x in r[j].split('/')]
                p = [x.strip() for x in r[j + 1].split('/')]
                j += 2
                for i, d in enumerate(D):
                    a = np.array([d[k]['core' + M][1] for k in names]) / b
                    e = np.array([val(d[k][h]['trace'], d[k]['core' + M][0]) for k in names]) / b
                    chk(f'{c} M{M} {h} gap run{i}', g[i], 100 * (1 - e).mean())
                    chk(f'{c} M{M} {h} p run{i}', p[i], W(a, e))
    f5 = [f'time_to_opt_5.100_r{i}.json' for i in (1, 2)]
    T = tables(section('### 2.9'))
    N, B, D = cls('5.100', f5, f5)
    for r in T[0][1:]:
        h = 'warm' if r[0].startswith('warm') else 'cold'
        end = 'chứng minh' in r[0]
        for i, d in enumerate(D):
            t = [d[k][h]['total'] if end else next((s for s, v in d[k][h]['trace'] if v >= B[k])) for k in N]
            for x, y in zip(r[1:], (np.mean(t), np.median(t), max(t))):
                chk(f'2.9 {r[0]} run{i}', x.split(' / ')[i], y)
    rows(T[1][1:], '5.100', N, B, D, 0)
    T = tables(section('### 2.10'))[0][1:]
    for c, use, alls in (('10.100', (1, 3), (1, 2, 3)), ('5.250', (1, 2), (1, 2))):
        N, B, D = cls(c, [f'time_to_opt_{c}_r{i}.json' for i in use], [f'time_to_opt_{c}_r{i}.json' for i in alls])
        rows([r for r in T if r[0] == c], c, N, B, D, 1)


def check_2_11(bk):
    """Ablation of the key and the window."""
    A = J('ablation.json')
    T = tables(section('### 2.11'))
    nm = {'n50': 'data/mkp/test_n50', 'n100': 'data/mkp/test_n100'}
    opt = {}
    for c in T[0][0][2:]:
        k = nm.get(c, c)
        rows = A[k]
        b = list(load(k)[1])
        if c == k:
            b = ttb(c, b, len(rows))
        opt[c] = np.array([max(x, *(d[1] for m in r.values() for d in m)) for x, r in zip(b, rows)])

    def ag(c, m):
        return 100 * (1 - np.array([np.mean([d[1] for d in r[m]]) for r in A[nm.get(c, c)]]) / opt[c])
    cl = T[0][0][2:]
    for r in T[0][1:]:
        m = 'greedy_lpdual' if r[0].startswith('greedy') else r[0] + r[1]
        for c, x in zip(cl, r[2:]):
            chk(f'2.11 {m} {c}', x, ag(c, m).mean())
    for r in T[1][1:]:
        for x, (c, M) in zip(r[1:], (('n50', 20), ('n50', 30), ('n100', 20), ('n100', 30))):
            P = J(f'eval_v2_m{M}.json')[nm[c]]['per_instance']
            k = r[0].split()[0]
            if k in ('lpdual', 'scaled', 'gnn'):
                q = f'{k}+core{M}'
                if q not in P:
                    a = ag(c, k + str(M))
                else:
                    a = 100 * (1 - np.array(P[q]))
                chk(f'2.11b {k} {c} {M}', x, a.mean())

    G = J('core_highspy_gnn_nolp.json')
    for r in T[2][1:]:
        x = G[nm[r[0]]]
        core, warm = (np.array([x[f'gnn_s{s}+{k}{r[1]}'] for s in range(5)]) for k in ('core', 'warm'))
        d = (core - warm).mean()
        seeds = sum(W(a, b) < 0.05 and (a - b).mean() * d > 0 for a, b in zip(core, warm))
        ms = np.mean([x[f'gnn_s{s}+core{r[1]}:ms'] for s in range(5)])
        for cell, value in zip(r[2:], (ms, 100 * (1 - core.mean()), 100 * (1 - warm.mean()), d,
                                       W(core.mean(0), warm.mean(0)), seeds)):
            chk(f'2.11c {r[:2]}', cell.split('/')[0], value)


def check_2_12(bk):
    """GNNs on OR-Library and on the matched n = 50 test sets."""
    F = {'5': ['gnn_orlib_m20.json', 'gnn_orlib_m30.json', 'gnn_orlib_m30_rest.json'], 'm': ['gnn_orlib_matched_m10.json', 'gnn_orlib_matched_m30.json']}
    D = {k: [J(f) for f in v] for k, v in F.items()}
    extra = J('gnn_orlib_m30_30.100_rerun.json')
    T = tables(section('### 2.12'))
    cl = T[0][0][2:]
    best = {}
    for c in cl:
        b = [bk[f'{c}-{i:02d}'] for i in range(30)]
        b = ttb(c, b, 30)
        for d in D['5'] + D['m'] + [extra]:
            for i, r in enumerate(d.get(c, [])):
                b[i] = max(b[i], *(v[1] for s in r.values() for k, v in s.items() if k == 'greedy' or k.isdigit()))
        best[c] = np.array(b)

    def g(which, c, s, p):
        rs = next((d[c] for d in D[which] if c in d and p in d[c][0]['lpdual']))
        ss = [s] if s in rs[0] else [x for x in rs[0] if re.fullmatch(s + '_s\\d', x)]
        return 100 * (1 - np.array([[r[x][p][1] for r in rs] for x in ss]) / best[c])
    for r in T[0][1:]:
        s = r[0].split(',')[0]
        w = 'm' if 'đúng m' in r[0] else '5'
        p = 'greedy' if r[1] == '–' else r[1]
        for c, x in zip(cl, r[2:]):
            if not x:
                continue
            a = g(w, c, s, p)
            chk(f'2.12 {r[0]} M{p} {c}', x, a.mean())
    tests = []  # the 90 comparisons: (key, models, class, window, gaps of lpdual, gaps of the GNN, reference)
    for r in T[1][1:]:
        s, w = r[0].split(',')[0], 'm' if 'đúng m' in r[0] else '5'
        for m, x in zip(('5', '10', '30'), r[1:]):
            if x:
                pairs = [(g(w, c, 'lpdual', q)[0], g(w, c, s, q).mean(0))
                         for c in cl if c.startswith(m + '.') for q in ('10', '20', '30')]
                tests += [(s, w, c, int(q), *ab, best[c]) for (c, q), ab in zip(
                    ((c, q) for c in cl if c.startswith(m + '.') for q in ('10', '20', '30')), pairs, strict=True)]
                sig = [a.mean() - b.mean() for a, b in pairs if W(a, b) < 0.05 / 90]
                chk(f'2.12 count {r[0]} m{m}', x.split('/')[0], sum(d < 0 for d in sig))
                chk(f'2.12 no GNN win {r[0]} m{m}', '0', sum(d > 0 for d in sig))
    for r in T[2][1:]:
        m = r[0].split('= ')[1]
        for p, x in zip(('10', '20', '30'), r[1:]):
            d = np.concatenate([g('m', c, 'lpdual', p)[0] - g('m', c, 'gnn_lp', p).mean(0) for c in cl if c.startswith(m + '.')])
            chk(f'pooled m{m} M{p}', x, d.mean())
            chk(f'pooled p m{m} M{p}', re.search('p = ([^)]+)', x)[1], W(d, 0 * d))
    t = T[3]
    O = {m: J(f'gnn_n50_matched_m{m}.json') for m in ('10', '30')}
    for j, (m, p) in enumerate([(m, p) for m in ('10', '30') for p in ('greedy', '10', '20')], 1):
        k = next(iter(O[m]))
        rs = O[m][k]
        b = np.array([max(x, *(v[1] for s in r.values() for q, v in s.items() if q == 'greedy' or q.isdigit())) for x, r in zip(load(k)[1], rs)])
        G = lambda s: 100 * (1 - np.array([[r[x][p][1] for r in rs] for x in rs[0] if x == s or re.fullmatch(s + '_s\\d', x)]) / b)
        for r in t[1:]:
            if r[0] in ('lpdual', 'gnn_lp', 'gnn', 'scaled'):
                chk(f'n50 m{m} {p} {r[0]}', r[j], G(r[0]).mean())
            elif r[0].startswith('p,'):
                chk(f'n50 m{m} {p} p', r[j], W(G('lpdual')[0], G('gnn_lp').mean(0)))
            else:
                l = G('lpdual')[0]
                q = [(W(l, a), l.mean() - a.mean()) for a in G('gnn_lp')]
                assert r[j] == f'{sum((x < 0.05 and y > 0 for x, y in q))}/{sum((x < 0.05 and y < 0 for x, y in q))}', (m, p, r[j], q)
                n[0] += 1

    # equal time: reference values also raised by this run, the tables above keep theirs
    D = J('gnn_orlib_equal_time_grow.json')
    E = {}
    for c, rs in D.items():
        a = np.array([[[r[f'gnn_lp_s{s}'][k] for r in rs] for s in range(5)] for k in ('30', 'lpdual@30', 'lpdual@30+')])
        E[c] = a[..., 0].mean(1), 100 * (1 - a[..., 1].mean(1) / seen(rs, best[c]))
    for r in T[4][1:]:
        cs = [c for c in E if c == r[0] or r[0] == f"gộp m = {c.split('.')[0]}"]
        sec, gap = (np.concatenate([E[c][i] for c in cs], axis=1) for i in (0, 1))
        d, d2 = gap[1] - gap[0], gap[2] - gap[0]
        for x, y in zip(r[1:], (sec[0].mean(), sec[1].mean(), gap[0].mean(), gap[1].mean(), d.mean(), W(d, 0 * d),
                                gap[2].mean(), d2.mean(), W(d2, 0 * d2)), strict=True):
            chk(f'2.12 equal time {r[0]}', x, y)
        if len(cs) == 1:
            chk(f'2.12 equal time {r[0]} not significant', '0', min(W(d, 0 * d), W(d2, 0 * d2)) < 0.05 / 6)
    for r in T[5][1:]:  # same run, lpdual not capped at the time of gnn_lp
        full = np.array([x['lpdual']['30'] for x in D[r[0]]])
        sec, gap = E[r[0]]
        a = 100 * (1 - full[:, 1] / seen(D[r[0]], best[r[0]]))
        d = a - gap[0]
        for x, y in zip(r[1:], (sec[0].mean(), full[:, 0].mean(), gap[0].mean(), a.mean(), d.mean(), W(d, 0 * d)), strict=True):
            chk(f'2.12 uncapped {r[0]}', x, y)
    for r in T[-1][1:]:
        for c, cell in zip(T[-1][0][1:], r[1:]):
            rows = J(f'gnn_orlib_matched_m{c[:2]}.json')[c]
            chk(f'2.12 overlap {c} {r[0]}', cell, 100 * np.mean([x[f'gnn_lp_s{s}'][f'overlap{r[0]}'] for x in rows for s in range(5)]))
    return tests


def check_2_13():
    """One fixed budget for both keys, on new test sets; then the second run with ten new seeds."""
    D = {k: v for m in (10, 30) for k, v in J(f'fixed_budget_m{m}.json').items()}
    T = tables(section('### 2.13'))
    for r, r2 in zip(T[0][1:], T[1][1:], strict=True):
        assert r[0] == r2[0]
        gap, a = fixed_budget(D, r[0], 'test')
        seeds = gap[0] - gap[1:]
        d = np.round(seeds.mean(0), 9)
        p = [W(x, 0 * x) for x in d.T]
        fixed_budget_row('2.13', r, gap)
        end = seeds[..., 2].mean(1)
        for x, y in zip(r2[1:], (d[:, 0].mean(), p[0], a[0, :, 1, 1].mean(), a[1:, :, 1, 1].mean(),
                                 d[:, 1].mean(), p[1], end.min(), end.max()), strict=True):
            chk(f'2.13 exploratory {r[0]}', x, y)

    D, T = J('fixed_budget_m10_run2.json'), tables(section('### 2.14'))
    for r, r2, r3 in zip(T[0][1:], T[1][1:], T[2][1:], strict=True):
        assert r[0] == r2[0] == r3[0]
        gap, a = fixed_budget(D, r[0], 'test2')
        fixed_budget_row('2.14', r, gap)
        end = (gap[0] - gap[1:])[..., 2].mean(1)
        half = student.ppf(0.975, len(end) - 1) * end.std(ddof=1) / len(end) ** 0.5
        for x, y in zip([r2[1], r2[2].strip('±'), *r2[3:]],
                        (end.mean(), half, ttest_1samp(end, 0).pvalue, (end < 0).sum(), end.min(), end.max()), strict=True):
            chk(f'2.14 seeds {r[0]}', x, y)
        first = a[1:, :, 1, 1].mean(1)
        for x, y in zip(r3[1:], ((gap[0] - gap[1:])[..., 0].mean(), a[0, :, 1, 1].mean(), first.min(), first.max(),
                                 (gap[0] - gap[1:])[..., 1].mean(), spearmanr(first, end).statistic), strict=True):
            chk(f'2.14 exploratory {r[0]}', x, y)


def check_2_15():
    """Models trained on n = 250: the third run (test2), the fourth (test3) and the fifth (test4)."""
    runs = {i: J(f'fixed_budget_m10_run{i}.json') for i in (2, 3, 4, 5)}
    runs[1] = J('fixed_budget_m10.json')
    third, speed, gaps, tests, first, fifth, old = tables(section('### 2.15'))

    def data(i, label):
        size = re.findall(r'\d+', label)[0]
        name = f'data/mkp/test{["", 2, 2, 3, 4][i - 1]}_n{size}_m10'
        return name, runs[i][name], load(name)[1]

    for r in third[1:]:
        gap, _ = fixed_budget(runs[3], r[0], 'test2')
        d = (gap[0] - gap[1:])[..., 2].mean(1)
        half = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        name, rows, best = data(3, r[0])
        with contextlib.redirect_stdout(None):
            a, b, _, p = compare(name, rows, runs[2][name], best)
        opt = np.maximum(best, [max(s[-1][2] for q in pair for s in q.values())
                                for pair in zip(rows, runs[2][name], strict=True)])
        lp = [100 * (1 - np.array([q['lpdual'][-1][2] for q in runs[i][name]]) / opt).mean() for i in (2, 3)]
        for x, y in zip([*r[1:4], r[4].strip('±'), *r[5:8], *r[8].split(' / ')],
                        (gap[0, :, 2].mean(), gap[1:, :, 2].mean(), d.mean(), half, ttest_1samp(d, 0).pvalue,
                         b.mean() - a.mean(), p, *lp), strict=True):
            chk(f'2.15 third run {r[0]}', x, y)

    for r in speed[1:]:
        rows = data(int(r[1]), r[0])[1]
        ms = 1000 * np.array([np.median([q[s][0][1] for s in q if s.startswith('lpdual')]) for q in rows])
        for x, y in zip(r[2:], np.array_split(ms, 5), strict=True):
            chk(f'2.15 greedy step {r[0]} run {r[1]}', x, np.median(y))

    G = {}
    for r, r2 in zip(gaps[1:], first[1:], strict=True):
        assert r[0] == r2[0]
        _, rows, best = data(4, r[0])
        g = G[r[0]] = group_gaps(rows, best)
        keys = 'lpdual', 'gnn_lp_n50', 'gnn_lp_n250'
        for x, k in zip(r[1:], keys, strict=True):
            m = g[k].mean(1)
            for u, v in zip(re.findall(r'[\d.]+', x), (m.mean(), m.min(), m.max()), strict=True):
                chk(f'2.15 gap {r[0]} {k}', u, v)
        opt = np.array([max(b, *(s[-1][2] for s in q.values())) for q, b in zip(rows, best, strict=True)])
        # {group: mean over seeds and instances of (gap, seconds)} after greedy (step 0) and the first window (step 1)
        at = {(k, i): np.mean([[(100 * (1 - q[s][i][2] / o), q[s][i][1]) for q, o in zip(rows, opt)]
                               for s in rows[0] if re.sub(r'_[rs]\d+$', '', s) == k], axis=(0, 1)) for k in keys for i in (0, 1)}
        for x, y in zip(r2[1:], [at['lpdual', i][0] - at[k, i][0] for i in (0, 1) for k in keys[1:]]
                        + [at[k, 1][1] for k in keys], strict=True):
            chk(f'2.15 exploratory {r[0]}', x, y)

    names = {'n = 250 so với lpdual (chính)': ('gnn_lp_n250', 'lpdual'), 'n = 250 so với n = 50': ('gnn_lp_n250', 'gnn_lp_n50'),
             'n = 50 so với lpdual (lặp lại §2.14)': ('gnn_lp_n50', 'lpdual')}
    for r in tests[1:]:
        a, b = (G[r[1]][k] for k in names[r[0]])
        d = np.round(b.mean(0) - a.mean(0), 9)
        w = ttest_ind(b.mean(1), a.mean(1), equal_var=False)
        for x, y in zip([*r[2:6], *r[6].split('/'), r[7]],
                        (d.mean(), *w.confidence_interval(), w.pvalue, (d > 0).sum(), (d < 0).sum(), W(d, 0 * d)), strict=True):
            chk(f'2.15 {r[0]} {r[1]}', x, y)

    def pair(i, label, size):  # gaps[lpdual or model, seed, instance]
        g = group_gaps(*data(i, label)[1:])
        m = g[f'gnn_lp_n{size}' if i > 3 else 'gnn_lp']
        return np.array([np.broadcast_to(g['lpdual'].mean(0), m.shape), m])

    for r in fifth[1:]:
        g = np.concatenate([pair(int(i), r[0], 250) for i in re.findall(r'\d', r[1])], axis=2)
        d = g[0] - g[1]
        s = d.mean(1)
        for x, y in zip([*r[2:6], r[6].strip('±'), r[7], *r[8].split('/')],
                        (d.shape[1], *g.mean((1, 2)), *two_way(d), (s > 0).sum(), (s < 0).sum()), strict=True):
            chk(f'2.15 fifth run {r[0]} {r[1]}', x, y)
    for r in old[1:]:
        g = pair(int(r[1]), r[0], 50)
        for x, y in zip([r[2], r[3].strip('±'), r[4]], two_way(g[0] - g[1]), strict=True):
            chk(f'2.15 n = 50, both random {r[0]} {r[1]}', x, y)


def check_2_16(tests, lp):
    """Post hoc sensitivity checks; `tests` are the 90 comparisons of section 2.12, `lp` the OR-Library LP values."""
    corrections, equivalence, reference = tables(section('### 2.16'))

    def verdicts(a, b):  # {correction: +1 GNN better, -1 worse, 0 not significant, per test}, mean differences
        p = np.array([W(x, y) for x, y in zip(a, b)])
        mean = np.array([x.mean() - y.mean() for x, y in zip(a, b)])
        sig = {'không': p < 0.05, 'Bonferroni': rejected(p, 'bonferroni'), 'Holm': rejected(p, 'holm'),
               'Benjamini–Hochberg': rejected(p, 'bh')}
        return {k: x * np.sign(mean) for k, x in sig.items()}, mean

    a, b = ([t[i] for t in tests] for i in (4, 5))
    ratio = [t[6] / np.array([lp[f'{t[2]}-{i:02d}'] for i in range(30)]) for t in tests]
    old, d = verdicts(a, b)
    new, d_lp = verdicts(*([with_lp(x, r) for x, r in zip(g, ratio)] for g in (a, b)))
    for r in corrections[1:]:
        for x, y in zip(r[2:], (sum(v[r[0]] == sign) for v in (old, new) for sign in (1, -1)), strict=True):
            chk(f'2.16 {r[0]}', x, y)
    seen_rows = [('90 phép so cùng cửa sổ (§2.12)', 90, sum(np.any([old[k] != new[k] for k in old], axis=0)), abs(d_lp - d).max())]

    pairs = budget_pairs()
    diffs = {(c, str(run), str(size)): [(x.mean(0) - y) for x, y in ((a, b), (with_lp(a, q), with_lp(b, q)))]
             for (run, c, size), (_, a, b, q) in pairs.items()}
    for c in ('n = 250, m = 10', 'n = 500, m = 10'):
        diffs[c, '3, 4, 5', '250'] = [np.hstack(x) for x in zip(*(diffs[c, i, '250'] for i in '345'))]
    assert {tuple(r[:3]) for r in equivalence[1:]} == set(diffs) and len(equivalence) == len(diffs) + 1
    for r in equivalence[1:]:
        for x, y in zip([r[3], *r[4].strip('[]').split('; '), r[5]], tost(diffs[tuple(r[:3])][0]), strict=True):
            chk(f'2.16 equivalence {r[:3]}', x, y)
    changed = sum(((budget_p(a, b) < level) != (budget_p(with_lp(a, q), with_lp(b, q)) < level)).sum()
                  for level, a, b, q in pairs.values())
    shift = max(abs(y.mean() - x.mean()) for x, y in diffs.values())
    seen_rows += [('ngân sách cố định (§2.13–2.15)', 3 * len(pairs), changed, shift),
                  ('kiểm định tương đương ở trên', len(diffs), sum((tost(x)[3] < 0.05) != (tost(y)[3] < 0.05) for x, y in diffs.values()), shift)]
    for r, (name, *values) in zip(reference[1:], seen_rows, strict=True):
        assert r[0] == name
        for x, y in zip(r[1:], values, strict=True):
            chk(f'2.16 reference {name}', x, y)


def fixed_budget(D, label, prefix):
    """gap[key, instance, step] and steps[key, instance, step, (window, seconds, value)]; lpdual is key 0,
    the steps are greedy, first window and end."""
    size, m = re.findall(r'\d+', label)
    rows = D[f'data/mkp/{prefix}_n{size}_m{m}']
    assert list(rows[0])[0] == 'lpdual'
    a = np.array([[[x[k][i] for i in (0, 1, -1)] for x in rows] for k in rows[0]])
    best = np.maximum(load(f'data/mkp/{prefix}_n{size}_m{m}')[1], a[:, :, 2, 2].max(0))
    return 100 * (1 - a[..., 2] / best[:, None]), a


def fixed_budget_row(tag, r, gap):
    d = np.round((gap[0] - gap[1:])[..., 2].mean(0), 9)
    half = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    for x, y in zip(r[2:5] + [r[5].strip('±'), r[6], *r[7].split('/')],
                    (gap[0, :, 2].mean(), gap[1:, :, 2].mean(), d.mean(), half, W(d, 0 * d), (d > 0).sum(), (d < 0).sum()), strict=True):
        chk(f'{tag} {r[0]}', x, y)


if __name__ == '__main__':
    best, lp = read_results(Path('data/orlib/mkcbres.txt'))
    check_2_to_2_7()
    check_2_8()
    check_2_9_and_2_10(best)
    check_2_11(best)
    tests = check_2_12(best)
    check_2_13()
    check_2_15()
    check_2_16(tests, lp)
    print(f'{n[0]} cells checked, {n[1]} mismatches')
    rows, errors = check_main_report()
    print(*[f'MISMATCH docs/bao_cao.md {e}' for e in errors], sep='\n', end='\n' if errors else '')
    print(f'{rows} main report rows checked, {len(errors)} mismatches')
    sys.exit(n[1] > 0 or bool(errors))
