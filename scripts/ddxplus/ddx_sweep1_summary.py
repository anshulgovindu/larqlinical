"""Summarise Phase 1 shards: per configuration (averaged over conditions) and per condition at each lever setting.
Usage: python scripts/ddxplus/ddx_sweep1_summary.py 'results/ddx2/sweep1_shard*.jsonl' results/ddx2/sweep1_summary.md"""
import sys, glob, json, collections
import numpy as np

rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)]
out = []
P = lambda *a: out.append(' '.join(str(x) for x in a))
P(f'# Phase 1 sweep: {len(rows)} evaluations, {len({r["condition"] for r in rows})} conditions, dev pool, calibrated ranking\n')
P('## Averaged over conditions\n')
P('| lever | x | recall@1 pre->post | false-positive rate | F1 pre->post | net correct / pool | off-patient top-1 |')
P('|---|---|---|---|---|---|---|')
cfgs = sorted({(r['lever'], r['mult']) for r in rows}, key=lambda t: (t[0] != 'down', t[1]))
for lv, m in cfgs:
    rs = [r for r in rows if r['lever'] == lv and r['mult'] == m]
    g = lambda a, b: np.mean([r[a][b] for r in rs])
    P(f"| {lv} | {m} | {g('pre','recall1'):.2f} -> {g('post','recall1'):.2f} | {g('pre','fp_rate'):.2f} -> {g('post','fp_rate'):.2f} | "
      f"{g('pre','f1'):.2f} -> {g('post','f1'):.2f} | {np.mean([r['net_correct'] for r in rs]):+.1f} | {g('pre','off_top1'):.3f} -> {g('post','off_top1'):.3f} |")
for grp in ('pilot', 'best', 'middle'):
    P(f'\n## Per condition ({grp}): recall@1 / false-positive rate after edit, by output strength (down x) and detector (gate x)\n')
    conds = sorted({r['condition'] for r in rows if r.get('group') == grp})
    if not conds: continue
    P('| condition | pre recall / fp | ' + ' | '.join(f'{lv} x{m}' for lv, m in cfgs) + ' | balance p |')
    P('|---|---|' + '---|' * len(cfgs) + '---|')
    for c in conds:
        by = {(r['lever'], r['mult']): r for r in rows if r['condition'] == c}
        any_ = next(iter(by.values()))
        cells = [f"{by[k]['post']['recall1']:.2f} / {by[k]['post']['fp_rate']:.2f}" if k in by else '' for k in cfgs]
        P(f"| {c} | {any_['pre']['recall1']:.2f} / {any_['pre']['fp_rate']:.2f} | " + ' | '.join(cells) + f" | {any_['p_final']} |")
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
