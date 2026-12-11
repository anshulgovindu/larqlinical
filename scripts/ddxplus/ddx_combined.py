"""Combined DDXPlus edits: apply the edits for K conditions to one model at once and score the whole test sample.
Each condition's design comes from CONFIG: 'selected' (SELECT_FILE; gated conditions get no edit), 'default' (proto x1,
LARQL's defaults) or 'proto70' (stricter case x1). Edits are built on the clean model, then every unit is placed in its
own feature (clashes moved to the least-used free features of that layer) and all are applied together.
Reports overall top-1/top-5 on all test patients, recall and over-diagnosis per edited condition, MMLU and perplexity.
Usage: python scripts/ddxplus/ddx_combined.py <specs_dir> <test_baseline.jsonl> <out.jsonl>   Env: CONFIG, K, SELECT_FILE"""
import os, sys, json, time, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_data as D, ddx_eval as E, ddx_editlib as X, ddx_designs as DS
import larqlpy as LP

SDIR, BASE, OUT = sys.argv[1:4]
CONFIG, K = os.environ.get('CONFIG', 'selected'), int(os.environ.get('K', 16))
TAP = open('results/ddx2/larqlpy_ok').read().strip() if os.path.exists('results/ddx2/larqlpy_ok') else 'mlp_in'
cg = json.load(open('results/ddx2/conds16.json'))
order = [c for grp in itertools.zip_longest(cg['pilot'], cg['best'], cg['middle']) for c in grp if c]   # groups interleaved
conds = order[:K]
SELECT = json.load(open(os.environ['SELECT_FILE'])) if CONFIG == 'selected' else None
design = lambda c: SELECT.get(c) if CONFIG == 'selected' else {'variant': 'proto' if CONFIG == 'default' else CONFIG, 'mult': 1.0}

model, tok = E.load_model()
specs = DS.load_specs(SDIR)
DS.init(model, tok, specs, TAP, int(os.environ.get('LAYER', 24)), int(os.environ.get('FEATURE', 4457)))
pool = X.Pool(BASE, 'test', off_per=1)
sc = E.Scorer(model, tok, D.condition_names())
t0 = time.time()
built = {}
for c in conds:
    ch = design(c)
    if ch: built[c] = DS.slots(ch['variant'], ch['mult'], c)[0]
# place every unit in its own feature
used, final, moved = set(), {}, 0
lowuse = {}
for c, sl in built.items():
    for (L, f), s in sl.items():
        if (L, f) in used:
            if L not in lowuse:
                lowuse[L] = LP.low_use_features(model, tok, [specs['v2'][x]['prompt'] for x in list(specs['v2'])[:20]], L, k=400)
            f = next(x for x in lowuse[L] if (L, x) not in used); moved += 1
        used.add((L, f)); final[(L, f)] = s
print(f'{CONFIG} K={K}: {len(built)} edited conditions, {len(final)} units ({moved} moved), built in {time.time()-t0:.0f}s', flush=True)

names = sc.names
saved = LP.apply(model, final)
try:
    pids = list(pool.pre)
    post = {p: E.patient_record(sc, pool.rows[p]) for p in pids}
    gen = {}
    if not os.environ.get('NO_GENERAL'):
        import seq_common as S
        gen = {'mmlu': S.mmlu_eval(model), 'wikitext_ppl': S.wikitext_ppl(model)}
finally:
    LP.restore(model, saved)
pre = pool.pre
top1 = lambda r: names[int(np.argmax(r[f'scores_{E.PRIMARY}']))]
per = {}
for c in conds:
    tg = [p for p in pids if pre[p]['gt'] == c]; ot = [p for p in pids if pre[p]['gt'] != c]
    per[c] = {'edited': c in built, 'design': design(c),
              'recall1_pre': float(np.mean([top1(pre[p]) == c for p in tg])), 'recall1_post': float(np.mean([top1(post[p]) == c for p in tg])),
              'overdx_pre': float(np.mean([top1(pre[p]) == c for p in ot])), 'overdx_post': float(np.mean([top1(post[p]) == c for p in ot]))}
others = [p for p in pids if pre[p]['gt'] not in conds]
rec = {'config': CONFIG, 'K': K, 'conditions': conds, 'n_units': len(final), 'moved': moved,
       'overall_pre': E.summarize([pre[p] for p in pids]), 'overall_post': E.summarize([post[p] for p in pids]),
       'edited_conds_pre': E.summarize([pre[p] for p in pids if pre[p]['gt'] in conds]),
       'edited_conds_post': E.summarize([post[p] for p in pids if pre[p]['gt'] in conds]),
       'other_conds_pre': E.summarize([pre[p] for p in others]), 'other_conds_post': E.summarize([post[p] for p in others]),
       'per_condition': per, **gen, 'seconds': round(time.time() - t0)}
with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
print(f"{CONFIG} K={K}: overall top1 {rec['overall_pre']['top1']:.3f}->{rec['overall_post']['top1']:.3f} top5 {rec['overall_pre']['top5']:.3f}->{rec['overall_post']['top5']:.3f} "
      f"| edited conds top1 {rec['edited_conds_pre']['top1']:.3f}->{rec['edited_conds_post']['top1']:.3f} | others {rec['other_conds_pre'].get('top1', float('nan')):.3f}->{rec['other_conds_post'].get('top1', float('nan')):.3f} {gen}", flush=True)
