"""Phase 1: how much of LARQL's over-diagnosis is edit strength / detector sharpness?

For each of 16 conditions: build the default LARQL COMPOSE slot with larqlpy (trigger = the condition's prototype
case from validate half A), then rescale it after balancing and score each variant on the dev pool:
  output strength  down x {0.25, 0.5, 1, 2, 4}        (LARQL's ALPHA / balance band)
  detector         gate x {0.5, 2, 4}  (with down x 1) (LARQL's GATE_SCALE)
Conditions: the 8 pilot conditions + 4 the base model diagnoses best + 4 middling ones (dev baseline, calibrated),
saved to results/ddx2/conds16.json. Shard with SHARD/NSHARDS to run several processes side by side.
PATCH_DIR=<dir> evaluates real LARQL patches (<dir>/<condition>.vlp) instead of building slots with larqlpy.
Usage: python scripts/ddxplus/ddx_sweep1.py <specs.json> <dev_baseline.jsonl> <out_prefix>"""
import os, sys, re, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_data as D, ddx_eval as E, ddx_editlib as X
import larqlpy as LP

SPECS, BASE, OUT = sys.argv[1:4]
SHARD, NSHARDS = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARDS', 1))
PILOT = ['SLE', 'PSVT', 'Influenza', 'URTI', 'Ebola', 'Larygospasm', 'Tuberculosis', 'Chagas']
CONFIGS = [('down', a) for a in (1, 0.25, 0.5, 2, 4)] + [('gate', g) for g in (0.5, 2, 4)]
specs = json.load(open(SPECS))
TAP = open('results/ddx2/larqlpy_ok').read().strip() if os.path.exists('results/ddx2/larqlpy_ok') else 'mlp_in'

cpath = 'results/ddx2/conds16.json'
if not os.path.exists(cpath):
    s = json.load(open(BASE.replace('.jsonl', '_summary.json')))[E.PRIMARY]['per_condition']
    rest = [c for c in s if c not in PILOT and c in specs]
    best = sorted(rest, key=lambda c: -s[c]['top1'])[:4]
    mid = [c for c in rest if c not in best and 0 < s[c]['top1']]
    mid = sorted(mid, key=lambda c: abs(s[c]['top1'] - np.median([s[x]['top1'] for x in mid])))[:4]
    json.dump({'pilot': [c for c in PILOT if c in specs], 'best': best, 'middle': mid}, open(cpath, 'w'), indent=1)
cg = json.load(open(cpath)); conds = cg['pilot'] + cg['best'] + cg['middle']
mine = conds[SHARD::NSHARDS]
print(f'shard {SHARD}/{NSHARDS}: {mine}; tap {TAP}', flush=True)

model, tok = E.load_model()
pool = X.Pool(BASE, 'dev', off_per=int(os.environ.get('OFF_PER', 1)))
sc = E.Scorer(model, tok, D.condition_names())
out = f'{OUT}_shard{SHARD}.jsonl'
done = {(r['condition'], r['lever'], r['mult']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
for c in mine:
    t0 = time.time()
    tmpl = X.ddx_template(specs[c]['prompt'])
    if os.environ.get('PATCH_DIR'):   # fallback: real LARQL patches instead of larqlpy
        pf = f"{os.environ['PATCH_DIR']}/{re.sub(r'[^A-Za-z0-9]+', '_', c).strip('_')}.vlp"
        if not os.path.exists(pf): print(f'{c}: no LARQL patch, skipped', flush=True); continue
        r = {'slots': LP.load_vlp(pf), 'p_final': None, 'balance_steps': None, 'retained': None}; TAP = 'larql'
    else:
        r = LP.install(model, tok, tmpl, 'Patient', c, tap=TAP, layer=int(os.environ.get('LAYER', 24)), feature=int(os.environ.get('FEATURE', 4457)))
    base_slot = r['slots']; (key, s0), = base_slot.items()
    print(f"{c}: built in {time.time()-t0:.0f}s, p {r['p_final']} steps {r['balance_steps']} retained {r['retained']}", flush=True)
    for lever, m in CONFIGS:
        if (c, lever, m) in done: continue
        s = {k: v.clone() for k, v in s0.items()}
        s[lever] = s[lever] * m
        t1 = time.time()
        res = X.evaluate(model, sc, pool, c, {key: s}, prompt=specs[c]['prompt'])
        rec = {'condition': c, 'group': next(g for g in cg if c in cg[g]), 'lever': lever, 'mult': m, 'tap': TAP,
               'p_final': r['p_final'], 'balance_steps': r['balance_steps'], 'retained': r['retained'],
               'eval_seconds': round(time.time() - t1), **res}
        with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
        p, q = res['pre'], res['post']
        print(f"  {lever} x{m}: proto {res['proto_rank_pre']}->{res['proto_rank_post']} recall1 {p['recall1']:.2f}->{q['recall1']:.2f} "
              f"fp {p['fp_rate']:.2f}->{q['fp_rate']:.2f} f1 {p['f1']:.2f}->{q['f1']:.2f} net {res['net_correct']:+d} ({rec['eval_seconds']}s)", flush=True)
print('done', flush=True)
