"""The workflow's verify-and-retune step, made explicit: for each condition pick the edit design with the highest F1
on the DEVELOPMENT pool, or no edit if no design beats the unedited model there (verification gate).
Candidates: every larqlpy design in the Phase 1-3 and target-token sweeps (sweep1 'down' x m = proto at strength m;
gate scaling is identical to down scaling and is skipped; real-LARQL vlp_ rows are skipped).
Usage: python scripts/ddxplus/ddx_select_designs.py results/ddx2 results/ddx2/selected_designs.json"""
import sys, glob, json, collections
D_, OUT = sys.argv[1:3]
rows = []
for f in glob.glob(f'{D_}/sweep1_shard*.jsonl'):
    for r in map(json.loads, open(f)):
        if r.get('lever') == 'down': rows.append({**r, 'variant': 'proto', 'mult': float(r['mult'])})
for f in glob.glob(f'{D_}/sweep2*_shard*.jsonl'):
    for r in map(json.loads, open(f)):
        if r.get('split', 'dev') == 'dev' and not r['variant'].startswith('vlp_') and r['variant'] != 'selected': rows.append(r)
by = collections.defaultdict(list)
for r in rows: by[r['condition']].append(r)
sel = {}
for c, rs in sorted(by.items()):
    best = max(rs, key=lambda r: (round(r['post']['f1'], 6), r['net_correct'], -abs(r['mult'] - 1)))
    pre = rs[0]['pre']['f1']
    sel[c] = None if best['post']['f1'] <= pre else {'variant': best['variant'], 'mult': best['mult'], 'dev_f1': best['post']['f1'],
                                                    'dev_pre_f1': pre, 'dev_recall1': best['post']['recall1'], 'dev_fp': best['post']['fp_rate']}
    print(f"{c:42s} pre {pre:.2f} -> {sel[c] and (sel[c]['variant'], sel[c]['mult'], round(sel[c]['dev_f1'], 2))}")
json.dump(sel, open(OUT, 'w'), indent=1)
