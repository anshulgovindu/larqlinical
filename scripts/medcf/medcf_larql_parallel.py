"""LARQL on MedCF at scale: phase 1 runs single-fact COMPOSE inserts as parallel LARQL processes
(each insert is independent; one insert is ~single-threaded), phase 2 exports each patch exactly into
HF weights in memory and evaluates (same metrics as medcf_memit.py), restoring weights after.
Env: N_PER (facts per template), WORKERS. Usage: python scripts/medcf/medcf_larql_parallel.py <out.jsonl> [vindex]"""
import sys, os, re, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import numpy as np, torch
from transformers import AutoModelForCausalLM
import medcf_common as C

OUT = sys.argv[1]
VINDEX = sys.argv[2] if len(sys.argv) > 2 else 'gemma3-1b.vindex'
WORKERS = int(os.environ.get('WORKERS', 12))
TRIGGER = os.environ.get('TRIGGER', 'canon')   # 'canon' = LARQL template, 'qa' = MedCF question (needs patched LARQL)
LAYER = os.environ.get('LAYER')               # None = LARQL default layer
PDIR = f"patches/medcf_n{C.N_PER}" + ('' if TRIGGER == 'canon' else f'_{TRIGGER}') + (f'_L{LAYER}' if LAYER else ''); os.makedirs(PDIR, exist_ok=True)
LARQL = './larql/target/release/larql'

def insert(i):
    x = C.items[i]; rel = C.REL[x['prompt'].replace(x['subject'], '{S}')]
    patch = f'{PDIR}/{i:03d}.vlp'; meta = patch + '.json'
    if os.path.exists(meta): return json.load(open(meta))
    if os.environ.get('EVAL_ONLY'): return {'i': i, 'patch': patch, 'seconds': None, 'layer': None, 'ok': False, 'err': 'skipped (EVAL_ONLY)'}
    if os.environ.get('SKIP_MISSING'): return None
    q = (f'USE "{VINDEX}"; BEGIN PATCH "{patch}"; INSERT INTO EDGES (entity, relation, target) '
         f'VALUES ("{x["subject"]}", "{rel}", "{x["target_new"]}")' + (f' AT LAYER {LAYER}' if LAYER else '') + ' MODE COMPOSE; SAVE PATCH;')
    env = dict(os.environ)
    if TRIGGER == 'qa':
        env['LARQL_PROMPT_TEMPLATE'] = C.qa(x['prompt'].replace(x['subject'], '{S}'))
    t0 = time.time(); res = subprocess.run([LARQL, 'lql', q], capture_output=True, text=True, env=env)
    ins = re.search(r'Inserted: .* at L(\d+)', res.stdout)
    m = {'i': i, 'patch': patch, 'seconds': round(time.time() - t0), 'layer': int(ins.group(1)) if ins else None,
         'ok': os.path.exists(patch), 'err': '' if os.path.exists(patch) else (res.stdout + res.stderr)[-400:]}
    json.dump(m, open(meta, 'w')); print(f"insert {i}: L{m['layer']} {m['seconds']}s ok={m['ok']}", flush=True)
    return m

t0 = time.time()
with ThreadPoolExecutor(WORKERS) as ex: metas = [m for m in ex.map(insert, range(len(C.items))) if m]
print(f'phase 1: {len(metas)} inserts in {time.time()-t0:.0f}s wall with {WORKERS} workers', flush=True)

def load_slots(patch):
    import base64
    dec = lambda b: torch.from_numpy(np.frombuffer(base64.b64decode(b), dtype='<f4').copy())
    slots = {}
    for o in json.load(open(patch))['operations']:
        if o['op'] in ('insert', 'update'):
            s = slots.setdefault((o['layer'], o['feature']), {})
            for k in ('gate', 'up', 'down'):
                if o.get(f'{k}_vector_b64'): s[k] = dec(o[f'{k}_vector_b64'])
    return slots

model = AutoModelForCausalLM.from_pretrained('gemma-3-1b-it', dtype=torch.float32).eval()
done = {json.loads(l)['case'] for l in open(OUT)} if os.path.exists(OUT) else set()
for m in metas:
    x = C.items[m['i']]; case = f"{x['subject']}|{x['prompt']}"
    if case in done: continue
    rel = C.REL[x['prompt'].replace(x['subject'], '{S}')]
    rec = {'case': case, 'i': m['i'], 'relation': rel, 'subject': x['subject'], 'target_new': x['target_new'],
           'insert_seconds': m['seconds'], 'layer': m['layer'], 'trigger': TRIGGER, 'requested_layer': LAYER}
    if not m['ok']:
        rec['error'] = m['err']
    else:
        pre = C.evaluate(model, x, rel)
        saved = {}
        with torch.no_grad():
            for (L, f), s in load_slots(m['patch']).items():
                mlp = model.model.layers[L].mlp
                saved[(L, f)] = (mlp.gate_proj.weight[f].clone(), mlp.up_proj.weight[f].clone(), mlp.down_proj.weight[:, f].clone())
                mlp.gate_proj.weight[f] = s['gate']; mlp.up_proj.weight[f] = s['up']; mlp.down_proj.weight[:, f] = s['down']
        post = C.evaluate(model, x, rel)
        with torch.no_grad():
            for (L, f), (g, u, d) in saved.items():
                mlp = model.model.layers[L].mlp
                mlp.gate_proj.weight[f] = g; mlp.up_proj.weight[f] = u; mlp.down_proj.weight[:, f] = d
        rec['loc_agree'] = {k: float(np.mean(np.array(pre[f'loc_{k}_argmax']) == np.array(post[f'loc_{k}_argmax']))) for k in C.LOC}
        for k in C.LOC: pre.pop(f'loc_{k}_argmax'); post.pop(f'loc_{k}_argmax')
        rec['pre'], rec['post'] = pre, post
    with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
print('done', flush=True)
