"""Held-out evaluation summary (Results III-F, Table IV) and per-edit general capability.

Reads the test-split scores written by scripts/ddxplus/ddx_sweep2.py (reimplementation designs: selected, proto,
proto70) and by the same script with real LARQL patches (vlp_proto, vlp_proto70), plus the MMLU / perplexity
records from scripts/ddxplus/ddx_general.py. Means over the 16 conditions with 95% bootstrap CIs (2,000 resamples
over conditions, seed 0) and paired F1 differences against the real LARQL default patch.

Usage: python scripts/analysis/summarize_test.py [results/ddx2] [out_dir]
Writes <out_dir>/table4_test_summary.csv, table4_per_condition.csv and general_capability.csv."""
import glob, json, os, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else 'results/ddx2'
OUT = sys.argv[2] if len(sys.argv) > 2 else R
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def load(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(R, pattern))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def flat(rows, source):
    out = []
    for r in rows:
        sel = r.get('selected_design') or {}
        out.append(dict(source=source, condition=r['condition'], group=r['group'], variant=r['variant'],
                        selected=f"{sel.get('variant')} x{sel.get('mult')}" if r['variant'] == 'selected' and sel else None,
                        **{f'{w}_{m}': r[w][k] for w in ('pre', 'post')
                           for m, k in (('top1', 'recall1'), ('top5', 'recall5'), ('fp', 'fp_rate'), ('f1', 'f1'))},
                        net=r['net_correct']))
    return out


def boot(x, B=2000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


df = pd.DataFrame(flat(load('test_py_shard*.jsonl'), 'reimplementation') + flat(load('test_larql_shard*.jsonl'), 'larql'))
base = df[(df.source == 'larql') & (df.variant == 'vlp_proto')].set_index('condition')
designs = {('larql', 'vlp_proto'): 'LARQL default', ('larql', 'vlp_proto70'): 'Stricter trigger case',
           ('reimplementation', 'proto'): 'LARQL default (reimplementation)',
           ('reimplementation', 'proto70'): 'Stricter trigger case (reimplementation)',
           ('reimplementation', 'selected'): 'Selected per condition (reimplementation)'}
fmt = lambda t: f'{t[0]:.2f} ({t[1]:.2f}-{t[2]:.2f})'
rows = [dict(design='Unedited', **{m: fmt(boot(base['pre_' + m])) for m in ('top1', 'top5', 'fp', 'f1')}, net='0')]
per = {'group': base.group, 'pre_f1': base.pre_f1}
for (src, var), name in designs.items():
    d = df[(df.source == src) & (df.variant == var)].set_index('condition').loc[base.index]
    rows.append(dict(design=name, **{m: fmt(boot(d['post_' + m])) for m in ('top1', 'top5', 'fp', 'f1')},
                     net='%+.1f (%+.1f to %+.1f)' % boot(d['net'])))
    per[name] = d.post_f1
    if (src, var) != ('larql', 'vlp_proto'):
        diff = d.post_f1 - base.post_f1
        print(f'{name}: F1 minus LARQL default = %.3f (%.3f-%.3f); higher for {int((diff > .005).sum())}, lower for '
              f'{int((diff < -.005).sum())} of {len(diff)} conditions' % boot(diff))
    if var == 'selected':
        per['selected_design'] = d.selected
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(OUT, 'table4_test_summary.csv'), index=False)
pd.DataFrame(per).round(3).to_csv(os.path.join(OUT, 'table4_per_condition.csv'))

gen = pd.DataFrame(load('general_single_*.jsonl'))
if len(gen):
    gen['design'] = gen['design'].map(lambda d: f"{d['variant']} x{d['mult']}" if isinstance(d, dict) else d)
    gen[['condition', 'edit', 'design', 'mmlu', 'wikitext_ppl']].to_csv(os.path.join(OUT, 'general_capability.csv'), index=False)
    for e, d in gen.groupby('edit'):
        print(f'{e}: n={len(d)}, MMLU {d.mmlu.min():.3f}-{d.mmlu.max():.3f}, perplexity {d.wikitext_ppl.min():.1f}-'
              f'{d.wikitext_ppl.max():.1f}; edits with perplexity > 95: {int((d.wikitext_ppl > 95).sum())}')
