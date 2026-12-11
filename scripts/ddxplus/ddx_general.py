"""General capability of single DDXPlus edits: MMLU (285 questions) and Wikitext perplexity with each condition's
real-LARQL default patch (patches/ddx2_proto) and with its selected design applied alone. Unedited: 0.421 / 85.4.
Usage: python scripts/ddxplus/ddx_general.py <specs_dir> <out.jsonl>   Env: SELECT_FILE, SHARD, NSHARDS"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_eval as E, ddx_designs as DS
import larqlpy as LP
import seq_common as S

SDIR, OUT = sys.argv[1:3]
SHARD, NSHARDS = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARDS', 1))
TAP = open('results/ddx2/larqlpy_ok').read().strip() if os.path.exists('results/ddx2/larqlpy_ok') else 'mlp_in'
cg = json.load(open('results/ddx2/conds16.json')); conds = (cg['pilot'] + cg['best'] + cg['middle'])[SHARD::NSHARDS]
SELECT = json.load(open(os.environ['SELECT_FILE']))
model, tok = E.load_model()
DS.init(model, tok, DS.load_specs(SDIR), TAP)
for c in conds:
    for name, ch in (('larql_default', {'variant': 'vlp_proto', 'mult': 1.0}), ('selected', SELECT.get(c))):
        if ch is None: continue
        t0 = time.time()
        try: sl = DS.slots(ch['variant'], ch['mult'], c)[0]
        except Exception as e: print(c, name, 'build failed', e, flush=True); continue
        saved = LP.apply(model, sl)
        try: m, p = S.mmlu_eval(model), S.wikitext_ppl(model)
        finally: LP.restore(model, saved)
        rec = {'condition': c, 'edit': name, 'design': ch, 'mmlu': m, 'wikitext_ppl': p, 'seconds': round(time.time() - t0)}
        with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
        print(f'{c} {name}: MMLU {m:.3f} PPL {p:.1f}', flush=True)
