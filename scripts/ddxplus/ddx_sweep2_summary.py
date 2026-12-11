"""Summarise Phase 2/3 shards: per variant x strength (averaged over conditions, and by condition group).
Usage: python scripts/ddxplus/ddx_sweep2_summary.py 'results/ddx2/sweep2_shard*.jsonl' results/ddx2/sweep2_summary.md"""
import sys, glob, json
import numpy as np

rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1])) for l in open(f)]
out = []; P = lambda s: out.append(s)
P(f'# Phase 2/3 sweep: {len(rows)} evaluations, {len({r["condition"] for r in rows})} conditions, dev pool, calibrated ranking\n')
cfgs = sorted({(r['variant'], r['mult']) for r in rows}, key=lambda t: (t[0], -t[1]))
for grp in (None, 'pilot', 'best', 'middle'):
    rs0 = [r for r in rows if grp is None or r.get('group') == grp]
    if not rs0: continue
    P(f"\n## {'All conditions' if grp is None else grp + ' conditions'}\n")
    P('| variant | down x | n | recall@1 pre->post | false-positive rate | F1 pre->post | net correct | off top-1 |')
    P('|---|---|---|---|---|---|---|---|')
    for v, m in cfgs:
        rs = [r for r in rs0 if r['variant'] == v and r['mult'] == m]
        if not rs: continue
        g = lambda a, b: np.mean([r[a][b] for r in rs])
        P(f"| {v} | {m} | {len(rs)} | {g('pre','recall1'):.2f} -> {g('post','recall1'):.2f} | {g('pre','fp_rate'):.2f} -> {g('post','fp_rate'):.2f} | "
          f"{g('pre','f1'):.2f} -> {g('post','f1'):.2f} | {np.mean([r['net_correct'] for r in rs]):+.1f} | {g('pre','off_top1'):.3f} -> {g('post','off_top1'):.3f} |")
P('\n## Per condition: F1 after edit (down x1)\n')
vs = sorted({r['variant'] for r in rows})
P('| condition | pre F1 | ' + ' | '.join(vs) + ' |'); P('|---|---|' + '---|' * len(vs))
for c in sorted({r['condition'] for r in rows}):
    by = {r['variant']: r for r in rows if r['condition'] == c and r['mult'] == 1}
    pre = next(iter(by.values()))['pre']['f1'] if by else 0
    P(f'| {c} | {pre:.2f} | ' + ' | '.join(f"{by[v]['post']['f1']:.2f}" if v in by else '' for v in vs) + ' |')
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
