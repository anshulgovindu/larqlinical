"""Phase 2 (what the detector keys on) and Phase 3 (install layer) for LARQL COMPOSE edits, via larqlpy.

Variants (all single-condition edits, scored on the dev pool, at output strength down x {1, 0.5}; layers x1 only):
  proto        LARQL default: trigger = prototype case (evidences in >=50% of the condition's patients)
  proto70      stricter prototype (>=70%)
  disc         prototype from the 8 evidences most specific to the condition
  centroid     key = mean FFN input over N_KEY real patients of the condition (validate half A)
  contrast     key = centroid minus the mean centroid of its 3 look-alike conditions
  lookalike    LARQL default + the look-alikes' prototype cases added as decoys (gate pushed away from them)
  multi3       3 slots: keys = centroids of 3 clusters of the condition's patients (k-means on keys)
  L20/L22/L25  LARQL default at another install layer (feature = least-used one at that layer)
  tok_distinct / tok_mean   output written to a distinctive token of the name / the mean of its tokens
  vlp_<name>   fallback: evaluate real LARQL patches from patches/ddx2_<name>/ (proto, proto70, disc, L25)
Look-alikes = the conditions that appear most (probability-weighted) in the condition's patients' differentials.
Usage: python scripts/ddxplus/ddx_sweep2.py <specs_dir> <dev_baseline.jsonl> <out_prefix>   (SHARD/NSHARDS, VARIANTS)"""
import os, sys, re, json, time, random, collections
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_data as D, ddx_eval as E, ddx_editlib as X, ddx_designs as DS
import larqlpy as LP

SDIR, BASE, OUT = sys.argv[1:4]
SHARD, NSHARDS = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARDS', 1))
N_KEY = int(os.environ.get('N_KEY', 20))
MULTS = [float(m) for m in os.environ.get('MULTS', '1,0.5').split(',')]
LAYER0, FEAT0 = int(os.environ.get('LAYER', 24)), int(os.environ.get('FEATURE', 4457))
VARIANTS = os.environ.get('VARIANTS', 'proto,proto70,disc,centroid,contrast,lookalike,multi3,L20,L22,L25').split(',')
TAP = open('results/ddx2/larqlpy_ok').read().strip() if os.path.exists('results/ddx2/larqlpy_ok') else 'mlp_in'
specs = DS.load_specs(SDIR)
cg = json.load(open('results/ddx2/conds16.json')); conds = cg['pilot'] + cg['best'] + cg['middle']
mine = conds[SHARD::NSHARDS]
SPLIT = os.environ.get('SPLIT', 'dev')
SELECT = json.load(open(os.environ['SELECT_FILE'])) if os.environ.get('SELECT_FILE') else None
print(f'shard {SHARD}/{NSHARDS}: {mine}; variants {VARIANTS}; tap {TAP}; split {SPLIT}', flush=True)

model, tok = E.load_model()
pool = X.Pool(BASE, SPLIT, off_per=int(os.environ.get('OFF_PER', 1)))
sc = E.Scorer(model, tok, D.condition_names())
DS.init(model, tok, specs, TAP, LAYER0, FEAT0, N_KEY)
build = DS.build

out = f'{OUT}_shard{SHARD}.jsonl'
done = {(r['condition'], r['variant'], r['mult']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
for c in mine:
    for v in VARIANTS:
        if v == 'selected':   # the workflow's per-condition choice from the dev split (None = verification gate: no edit)
            if (c, 'selected', 1.0) in done: continue
            ch = SELECT.get(c)
            t0 = time.time()
            if ch is None: slots, trig, r = {}, specs['v2'][c]['prompt'], {}
            else: slots, trig, r = DS.slots(ch['variant'], ch['mult'], c)
            res = X.evaluate(model, sc, pool, c, slots, prompt=trig)
            rec = {'condition': c, 'group': next(g for g in cg if c in cg[g]), 'variant': 'selected', 'mult': 1.0,
                   'selected_design': ch, 'split': SPLIT, 'slots': [list(k) for k in slots], 'eval_seconds': round(time.time() - t0), **res}
            with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
            print(f"{c} selected {ch}: recall1 {res['pre']['recall1']:.2f}->{res['post']['recall1']:.2f} fp {res['pre']['fp_rate']:.2f}->{res['post']['fp_rate']:.2f} f1 {res['pre']['f1']:.2f}->{res['post']['f1']:.2f}", flush=True)
            continue
        if all((c, v, m) in done for m in (MULTS if not v.removeprefix('vlp_').startswith('L') else [1.0])): continue
        t0 = time.time()
        try: r, trig = build(v, c)
        except Exception as e:
            print(f'{c} {v}: build failed {type(e).__name__}: {e}', flush=True); continue
        bt = time.time() - t0
        for m in (MULTS if not v.removeprefix('vlp_').startswith('L') else [1.0]):   # layers: default strength only
            if (c, v, m) in done: continue
            slots = {k: {**s, 'down': s['down'] * m} for k, s in r['slots'].items()}
            t1 = time.time()
            res = X.evaluate(model, sc, pool, c, slots, prompt=trig)
            rec = {'condition': c, 'group': next(g for g in cg if c in cg[g]), 'variant': v, 'mult': m, 'tap': TAP, 'split': SPLIT,
                   'slots': [list(k) for k in slots], 'p_final': r.get('p_final'), 'balance_steps': r.get('balance_steps'),
                   'retained': r.get('retained'), 'lookalikes': r.get('lookalikes'), 'target_tokens': r.get('target_tokens'), 'build_seconds': round(bt),
                   'eval_seconds': round(time.time() - t1), **res}
            with open(out, 'a') as f: f.write(json.dumps(rec) + '\n')
            p, q = res['pre'], res['post']
            print(f"{c} {v} down x{m}: proto {res['proto_rank_pre']}->{res['proto_rank_post']} recall1 {p['recall1']:.2f}->{q['recall1']:.2f} "
                  f"fp {p['fp_rate']:.2f}->{q['fp_rate']:.2f} f1 {p['f1']:.2f}->{q['f1']:.2f} net {res['net_correct']:+d}", flush=True)
print('done', flush=True)
