"""Check larqlpy (Python COMPOSE install) against real LARQL patches from the DDX pilot.

For each pilot condition: rebuild the slot from the same trigger prompt (the pilot's stored prompt text) at the
slot LARQL chose, for both candidate capture taps, and compare gate/up/down with the .vlp (cosine, norm ratio).
Then score both versions on a small dev pool for a few conditions to confirm they behave the same.
Writes results/ddx2/larqlpy_validation.json and, if the best tap matches (median cos gate & up >= 0.99),
results/ddx2/larqlpy_ok containing that tap.
Usage: python scripts/ddxplus/ddx_validate_larqlpy.py <old_specs.json> <patch_dir> <dev_baseline.jsonl>"""
import os, sys, re, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_data as D, ddx_eval as E, ddx_editlib as X
import larqlpy as LP

SPECS, PDIR, BASE = sys.argv[1:4]
OUT = 'results/ddx2'; os.makedirs(OUT, exist_ok=True)
specs = json.load(open(SPECS))
safe = lambda c: re.sub(r'[^A-Za-z0-9]+', '_', c).strip('_')
conds = [c for c in specs if os.path.exists(f'{PDIR}/{safe(c)}.vlp')]
print('conditions with LARQL patches:', conds, flush=True)
model, tok = E.load_model()

rows, ours = [], {}
for c in conds:
    theirs = LP.load_vlp(f'{PDIR}/{safe(c)}.vlp')
    (L, f), = theirs.keys()
    tmpl = X.ddx_template(specs[c]['prompt'])
    for tap in ('mlp_in', 'resid'):
        r = LP.install(model, tok, tmpl, 'Patient', c, layer=L, feature=f, tap=tap)
        cmp = LP.compare(r['slots'], theirs)
        cmp.update(condition=c, tap=tap, p_final=r['p_final'], balance_steps=r['balance_steps'], retained=r['retained'])
        rows.append(cmp); ours[(c, tap)] = r['slots']
        print(f"{c:14s} {tap:6s} cos gate {cmp['cos_gate']:.4f} up {cmp['cos_up']:.4f} down {cmp['cos_down']:.4f} | "
              f"norm ratio gate {cmp['norm_ratio_gate']:.3f} down {cmp['norm_ratio_down']:.3f} | p {r['p_final']} steps {r['balance_steps']}", flush=True)

summ = {}
for tap in ('mlp_in', 'resid'):
    rs = [r for r in rows if r['tap'] == tap]
    summ[tap] = {k: float(np.median([r[k] for r in rs])) for k in ('cos_gate', 'cos_up', 'cos_down', 'norm_ratio_gate', 'norm_ratio_down')}
best = max(summ, key=lambda t: summ[t]['cos_gate'] + summ[t]['cos_up'])
ok = summ[best]['cos_gate'] >= 0.99 and summ[best]['cos_up'] >= 0.99
print('median by tap:', json.dumps(summ, indent=1), '\nbest tap:', best, 'OK' if ok else 'MISMATCH', flush=True)

# behaviour check: same pool metrics for LARQL's slot vs ours, on a few conditions
pool = X.Pool(BASE, 'dev', off_per=1)
sc = E.Scorer(model, tok, D.condition_names())
beh = []
for c in conds[:int(os.environ.get('N_BEHAVIOUR', 3))]:
    theirs = LP.load_vlp(f'{PDIR}/{safe(c)}.vlp')
    a = X.evaluate(model, sc, pool, c, theirs); b = X.evaluate(model, sc, pool, c, ours[(c, best)])
    beh.append({'condition': c, 'larql': {k: a['post'][k] for k in ('recall1', 'fp_rate', 'f1')},
                'larqlpy': {k: b['post'][k] for k in ('recall1', 'fp_rate', 'f1')}})
    print('behaviour', beh[-1], flush=True)
json.dump({'per_condition': rows, 'median_by_tap': summ, 'best_tap': best, 'ok': ok, 'behaviour': beh},
          open(f'{OUT}/larqlpy_validation.json', 'w'), indent=1)
if ok: open(f'{OUT}/larqlpy_ok', 'w').write(best)
