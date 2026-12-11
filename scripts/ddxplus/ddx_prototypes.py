"""Edit specs: one 'prototype case' per DDXPlus condition, built from the VALIDATE split (never the test patients).
Prototype = median age, modal sex, modal chief complaint, and every evidence present in >= THRESH of that
condition's validate patients (categorical evidences keep their modal value). It is rendered exactly like a
test vignette, so the edit prompt has the evaluation format but a different (typical) patient.
Usage: python scripts/ddxplus/ddx_prototypes.py data/ddxplus/edit_specs.json   Env: THRESH (default 0.5),
PROTO_SRC = 'validate' (all validate patients, the pilot) or 'proto' (validate half A; dev half B is kept for tuning)"""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_data as D

OUT = sys.argv[1] if len(sys.argv) > 1 else f'{D.DATA}/edit_specs.json'
THRESH = float(os.environ.get('THRESH', 0.5))
MODE = os.environ.get('MODE', 'freq')   # 'freq': evidences in >= THRESH of the condition's patients
                                        # 'disc': the TOPK evidences (freq >= 0.3) most specific to the condition:
                                        #         freq in condition minus its highest freq in any other condition
TOPK = int(os.environ.get('TOPK', 8))
val = D.validate_halves()[0] if os.environ.get('PROTO_SRC', 'proto') == 'proto' else D.load_split('validate')
E = D.evidences()
specs = {}
FREQ = {}
for c in D.condition_names():
    g = val[val['PATHOLOGY'] == c]
    if len(g): FREQ[c] = {t: n / len(g) for t, n in collections.Counter(t for evs in g['EVIDENCES'] for t in set(evs)).items()}
for c in D.condition_names():
    g = val[val['PATHOLOGY'] == c]
    if not len(g): continue
    cnt = collections.Counter(t for evs in g['EVIDENCES'] for t in set(evs))
    if MODE == 'disc':
        spec = {t: f - max(FREQ[o].get(t, 0) for o in FREQ if o != c) for t, f in FREQ[c].items() if f >= 0.3}
        keep = sorted(spec, key=lambda t: -spec[t])[:TOPK]
    else:
        keep = [t for t, n in cnt.items() if n / len(g) >= THRESH]
    # categorical evidences: keep only the modal value
    best = {}
    for t in keep:
        n, v = D._split_ev(t)
        if v is not None and E.get(n, {}).get('data_type') == 'C':
            if n not in best or cnt[t] > cnt[best[n]]: best[n] = t
    keep = [t for t in keep if D._split_ev(t)[1] is None or E.get(D._split_ev(t)[0], {}).get('data_type') != 'C' or best.get(D._split_ev(t)[0]) == t]
    initial = g['INITIAL_EVIDENCE'].mode()[0]
    if initial not in keep: keep.append(initial)
    order = list(E)  # dataset-file order, as in render()
    keep.sort(key=lambda t: (order.index(D._split_ev(t)[0]) if D._split_ev(t)[0] in E else 1e9, t))
    age, sex = int(np.median(g['AGE'])), g['SEX'].mode()[0]
    vign = D.render(age, sex, keep, initial)
    specs[c] = {'condition': c, 'n_validate': int(len(g)), 'age': age, 'sex': sex, 'initial': initial,
                'evidences': keep, 'vignette': vign, 'prompt': D.prompt_of(vign)}
json.dump(specs, open(OUT, 'w'), indent=1)
lens = [len(s['evidences']) for s in specs.values()]
print(f'{len(specs)} prototypes -> {OUT}; evidences per prototype {min(lens)}-{max(lens)} (median {int(np.median(lens))})')
ex = next(iter(specs.values())); print('--- example:', ex['condition']); print(ex['prompt'])
