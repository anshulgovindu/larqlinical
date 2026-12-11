"""Real LARQL COMPOSE inserts for DDX conditions (one independent single-fact patch per condition), run as
parallel LARQL processes. Trigger = the condition's case prompt from <specs.json> (LARQL_PROMPT_TEMPLATE with the
leading 'Patient' as the entity slot), target = the condition name. Skips patches that already exist.
Usage: python scripts/ddxplus/ddx_larql_insert.py <specs.json> <patch_dir>   Env: WORKERS (8), LAYER (LARQL default if unset),
CONDS (comma list; default results/ddx2/conds16.json), VINDEX, LARQL_BIN"""
import os, sys, re, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor

SPECS, PDIR = sys.argv[1:3]
LAYER = os.environ.get('LAYER')
VINDEX = os.environ.get('VINDEX', 'gemma3-1b.vindex')
LARQL = os.environ.get('LARQL_BIN', './larql/target/release/larql')
specs = json.load(open(SPECS))
if os.environ.get('CONDS'): conds = [c.strip() for c in os.environ['CONDS'].split(',')]
else:
    cg = json.load(open('results/ddx2/conds16.json')); conds = cg['pilot'] + cg['best'] + cg['middle']
os.makedirs(PDIR, exist_ok=True)
safe = lambda c: re.sub(r'[^A-Za-z0-9]+', '_', c).strip('_')

def insert(c):
    patch = f'{PDIR}/{safe(c)}.vlp'; meta = patch + '.json'
    if os.path.exists(meta): return json.load(open(meta))
    prompt = specs[c]['prompt']; assert prompt.startswith('Patient')
    q = (f'USE "{VINDEX}"; BEGIN PATCH "{patch}"; INSERT INTO EDGES (entity, relation, target) '
         f'VALUES ("Patient", "diagnosis", "{c.replace(chr(34), "")}")' + (f' AT LAYER {LAYER}' if LAYER else '') + ' MODE COMPOSE; SAVE PATCH;')
    env = dict(os.environ, LARQL_PROMPT_TEMPLATE='{S}' + prompt[len('Patient'):])
    t0 = time.time(); res = subprocess.run([LARQL, 'lql', q], capture_output=True, text=True, env=env)
    ins = re.search(r'Inserted: .* at L(\d+)', res.stdout)
    m = {'condition': c, 'patch': patch, 'seconds': round(time.time() - t0), 'layer': int(ins.group(1)) if ins else None,
         'ok': os.path.exists(patch), 'err': '' if os.path.exists(patch) else (res.stdout + res.stderr)[-600:]}
    json.dump(m, open(meta, 'w')); print(f"insert {c}: L{m['layer']} {m['seconds']}s ok={m['ok']}", flush=True)
    return m

t0 = time.time()
with ThreadPoolExecutor(int(os.environ.get('WORKERS', 8))) as ex: ms = list(ex.map(insert, conds))
print(f'{sum(m["ok"] for m in ms)}/{len(ms)} inserts ok in {time.time()-t0:.0f}s wall -> {PDIR}', flush=True)
