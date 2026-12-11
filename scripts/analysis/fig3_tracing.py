"""Fig. 3 (Results III-G): where diagnoses form and where a LARQL edit acts.

Reads results/ddx2/trace/lens.jsonl from scripts/ddxplus/ddx_trace.py (PARTS=lens).
A: median rank, after each layer, of the condition name's first token (logit lens), with interquartile bands, for
   patients with the condition before and after the edit, and for patients without it after the edit.
B: activation of the inserted unit for each patient, by condition; bars are medians.
Also prints the statistics quoted in the text (layer-wise ranks, AUC of the unit's activation).
Usage: python scripts/analysis/fig3_tracing.py [results/ddx2/trace/lens.jsonl] [fig3_tracing.png]"""
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

SRC = sys.argv[1] if len(sys.argv) > 1 else 'results/ddx2/trace/lens.jsonl'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'fig3_tracing.png'
L = [json.loads(l) for l in open(SRC)]
kind = np.array([r['kind'] for r in L]); t, o = kind == 'target', kind == 'other'
rk_u = np.array([r['unedited']['rank'] for r in L]); rk_e = np.array([r['edited']['rank'] for r in L])
T = pd.DataFrame({'cond': [r['condition'] for r in L], 'kind': kind, 'act': [r['edited']['unit_activation'] for r in L]})

auc = lambda p, n: float(((p[:, None] > n[None]).mean() + 0.5 * (p[:, None] == n[None]).mean()))
print(f'{len(L)} cases; pooled AUC of unit activation, with vs without condition: '
      f'{auc(T[T.kind == "target"].act.values, T[T.kind == "other"].act.values):.2f}')
print('median rank by layer, unedited, with condition:', np.median(rk_u[t], 0).astype(int).tolist())
print('median rank by layer, edited, all patients:   ', np.median(rk_e, 0).astype(int).tolist())

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
                     'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
                     'legend.frameon': False})
BLUE, ORANGE, GREY = '#1f5fa8', '#d9822b', '#9a9a9a'
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.38))
lay = np.arange(rk_u.shape[1])
for m, c, lab, lw in [(rk_u[t], GREY, 'Unedited, with condition', 1.4), (rk_e[t], BLUE, 'Edited, with condition', 1.8),
                      (rk_e[o], ORANGE, 'Edited, without condition', 1.8)]:
    a.fill_between(lay, np.percentile(m, 25, 0), np.percentile(m, 75, 0), color=c, alpha=0.15, lw=0)
    a.plot(lay, np.median(m, 0), color=c, lw=lw, marker='o', ms=2.5, label=lab)
a.set_yscale('log'); a.set_ylim(4e5, 0.6)
a.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1e3, 1e4, 1e5]))
a.yaxis.set_major_formatter(FixedFormatter(['1', '10', '100', '1k', '10k', '100k'])); a.yaxis.set_minor_locator(FixedLocator([]))
a.axvline(24, color='0.3', lw=0.8, ls=':'); a.text(23.6, 2.5e5, 'edit layer', ha='right', va='center', fontsize=7, color='0.3')
a.set_xlabel('Layer'); a.set_ylabel("Rank of condition's first token"); a.legend(loc='upper left', handlelength=1.4)
a.set_xlim(-0.8, lay[-1] + 0.8)
order = T[T.kind == 'target'].groupby('cond').act.median().sort_values().index.tolist()
rng = np.random.default_rng(1)
for i, c in enumerate(order):
    for k, col, dx in [('target', BLUE, -0.18), ('other', ORANGE, 0.18)]:
        v = T[(T.cond == c) & (T.kind == k)].act.values
        b.scatter(np.full(len(v), i + dx) + rng.uniform(-0.06, 0.06, len(v)), v, s=10, color=col, alpha=0.75, lw=0)
        b.plot([i + dx - 0.12, i + dx + 0.12], [np.median(v)] * 2, color=col, lw=1.6)
b.set_xticks(range(len(order))); b.set_xticklabels(order, rotation=40, ha='right')
b.set_ylabel('Inserted unit activation'); b.set_ylim(-4, 112); b.set_xlim(-0.6, len(order) - 0.4)
b.scatter([], [], s=10, color=BLUE, label='With condition'); b.scatter([], [], s=10, color=ORANGE, label='Without condition')
b.legend(loc='upper left', handletextpad=0.2, ncol=2, columnspacing=0.8)
for ax, letter, dx in ((a, 'A', -0.18), (b, 'B', -0.2)):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
fig.savefig(OUT); print('wrote', OUT)
