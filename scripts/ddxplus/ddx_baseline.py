"""Unedited-model diagnosis accuracy on a stratified DDXPlus test sample.
Env: N_PER (patients per condition, default 20), SPLIT ('test' default, or 'dev' = validate half B), DDX_MODEL. Resumable.
Usage: python scripts/ddxplus/ddx_baseline.py results/ddx/baseline_n20.jsonl"""
import os, sys, json, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import numpy as np
import ddx_data as D, ddx_eval as E

OUT = sys.argv[1]
N_PER = int(os.environ.get('N_PER', 20))
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)

test = D.eval_split(os.environ.get('SPLIT', 'test'))
sample = D.stratified(test, N_PER)
model, tok = E.load_model()
sc = E.Scorer(model, tok, D.condition_names())
print(f'{len(sample)} patients, {len(sc.names)} conditions; candidate lengths {min(map(len, sc.cand))}-{max(map(len, sc.cand))} tokens', flush=True)
sc.check_cache(D.patient_prompt(sample.iloc[0]))

done = {json.loads(l)['pid'] for l in open(OUT)} if os.path.exists(OUT) else set()
t0 = time.time(); k = 0
with open(OUT, 'a') as f:
    for _, row in sample.iterrows():
        if int(row['pid']) in done: continue
        f.write(json.dumps(E.patient_record(sc, row)) + '\n'); k += 1
        if k % 50 == 0: print(f'{k} patients, {(time.time()-t0)/k:.2f}s each', flush=True)

recs = list({r['pid']: r for r in map(json.loads, open(OUT))}.values())
names = sc.names
summ = {'null_prior_sum': dict(zip(names, map(float, sc.null())))}
for k in E.KINDS:
    by = collections.defaultdict(list)
    for r in recs: by[r['gt']].append(r)
    top = collections.Counter(names[int(np.argmax(r[f'scores_{k}']))] for r in recs)
    summ[k] = {'overall': E.summarize(recs, k), 'per_condition': {c: E.summarize(v, k) for c, v in sorted(by.items())},
               'top1_prediction_counts': dict(top.most_common())}
    print(f"{k:5s}", {a: round(b, 3) for a, b in summ[k]['overall'].items()}, '| most predicted:', top.most_common(3), flush=True)
json.dump(summ, open(OUT.replace('.jsonl', '_summary.json'), 'w'), indent=1)
print('chance top-1 = %.3f, top-5 = %.3f' % (1 / len(names), 5 / len(names)))
