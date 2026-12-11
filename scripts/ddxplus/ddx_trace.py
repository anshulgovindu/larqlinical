"""Where diagnoses form and fail, before and after a LARQL edit (Results III-G).

For each condition (CONDS) take 2 test patients WITH the condition and 2 WITHOUT it (first in pool order), and trace
each case prompt with the unedited model and with the condition's real-LARQL patch (patches/ddx2_proto) applied.

Part 1, LARQL TRACE (raw output saved under <out_dir>/larql/):
  v2 vindex : TRACE "<case>" FOR "<first token of the condition>" DECOMPOSE   (per-layer rank/prob, attention vs FFN)
  v3 vindex : TRACE "<case>"   (VINDEX3 only supports the plain form), first condition only
Part 2, the same cases in PyTorch (always; <out_dir>/lens.jsonl), per layer:
  - log-prob and rank of the condition's first token when the residual stream is read out through the final norm
    and unembedding (logit lens);
  - direct contribution of that layer's attention and FFN outputs to the token's logit;
  - activation of the inserted unit (edited model), i.e. how strongly the edit fires on this case.
Usage: python scripts/ddxplus/ddx_trace.py <specs_dir> <test_baseline.jsonl> <out_dir>   Env: CONDS, TIMEOUT"""
import os, sys, re, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_data as D, ddx_eval as E, ddx_editlib as X
import larqlpy as LP

SDIR, BASE, OUT = sys.argv[1:4]
CONDS = [c.strip() for c in os.environ.get('CONDS', 'Ebola,Tuberculosis,PSVT,Cluster headache').split(',')]
LARQL = os.environ.get('LARQL_BIN', './larql/target/release/larql')
TIMEOUT = int(os.environ.get('TIMEOUT', 900))
PARTS = set(os.environ.get('PARTS', 'lens,v2,v3').split(','))
N_PER = int(os.environ.get('N_PER', 2))            # cases per kind (target/other) per condition for the logit lens
TRACE_PER = int(os.environ.get('TRACE_PER', N_PER))  # cases per kind for LARQL TRACE
DEADLINE = time.time() + float(os.environ.get('DEADLINE', 1e9))  # skip LARQL TRACE jobs not started by then
os.makedirs(f'{OUT}/larql', exist_ok=True)
safe = lambda c: re.sub(r'[^A-Za-z0-9]+', '_', c).strip('_')
q = lambda s: '"' + s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n') + '"'

model, tok = E.load_model()
pool = X.Pool(BASE, 'test', off_per=1)
cases = []
for c in CONDS:
    patch = f'patches/ddx2_proto/{safe(c)}.vlp'
    if not os.path.exists(patch): print('no patch for', c, flush=True); continue
    tgt, off = pool.members(c)
    for kind, pids in (('target', tgt[:N_PER]), ('other', off[:N_PER])):
        for j, p in enumerate(pids): cases.append({'condition': c, 'kind': kind, 'pid': p, 'patch': patch, 'gt': pool.pre[p]['gt'], 'trace': j < TRACE_PER})
print(f'{len(cases)} cases', flush=True)

# ---------- Part 2: logit lens + direct contributions in PyTorch ----------
U = model.lm_head.weight.detach().float() if hasattr(model, 'lm_head') else model.model.embed_tokens.weight.detach().float()
fn = model.model.norm
nL = len(model.model.layers)

@torch.no_grad()
def lens(prompt, t_id, unit=None):
    resid, attn, mlp, act = {}, {}, {}, {}
    hs = []
    for l, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_hook(lambda m, i, o, l=l: resid.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].float().clone())))
        hs.append(layer.post_attention_layernorm.register_forward_hook(lambda m, i, o, l=l: attn.__setitem__(l, o[0, -1].float().clone())))
        hs.append(layer.post_feedforward_layernorm.register_forward_hook(lambda m, i, o, l=l: mlp.__setitem__(l, o[0, -1].float().clone())))
    if unit:
        L, f = unit
        hs.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(lambda m, i: act.__setitem__('a', float(i[0][0, -1, f]))))
    try: model(tok(prompt, return_tensors='pt').input_ids)
    finally:
        for h in hs: h.remove()
    final = resid[nL - 1]
    scale = (1 + fn.weight.float()) / final.pow(2).mean().add(fn.eps).sqrt()   # Gemma final RMSNorm, frozen at the last layer
    out = {'logprob': [], 'rank': [], 'attn_dla': [], 'ffn_dla': []}
    for l in range(nL):
        lp = torch.log_softmax(U @ fn(resid[l][None])[0].float(), -1)
        out['logprob'].append(round(float(lp[t_id]), 3)); out['rank'].append(int((lp > lp[t_id]).sum()) + 1)
        out['attn_dla'].append(round(float((attn[l] * scale) @ U[t_id]), 3)); out['ffn_dla'].append(round(float((mlp[l] * scale) @ U[t_id]), 3))
    if unit: out['unit_activation'] = round(act['a'], 4)
    return out

if 'lens' in PARTS:
  with open(f'{OUT}/lens.jsonl', 'w') as fout:
      for cs in cases:
          prompt = D.patient_prompt(pool.rows[cs['pid']])
          t_id = tok(' ' + cs['condition'], add_special_tokens=False).input_ids[0]
          slots = LP.load_vlp(cs['patch']); (unit, _), = slots.items()
          rec = {**cs, 'target_token': tok.decode([t_id]), 'unedited': lens(prompt, t_id, unit)}
          saved = LP.apply(model, slots)
          try: rec['edited'] = lens(prompt, t_id, unit)
          finally: LP.restore(model, saved)
          fout.write(json.dumps(rec) + '\n')
          u, e = rec['unedited'], rec['edited']
          print(f"{cs['condition']} {cs['kind']} pid {cs['pid']}: final rank {u['rank'][-1]}->{e['rank'][-1]} | unit act {u.get('unit_activation')}->{e.get('unit_activation')} "
                f"| edit layer FFN contribution {u['ffn_dla'][unit[0]]}->{e['ffn_dla'][unit[0]]}", flush=True)
# ---------- Part 1: LARQL TRACE ----------
def run_lql(args):
    name, stmt = args
    path = f'{OUT}/larql/{name}.txt'
    if os.path.exists(path): return name, 'cached'
    if time.time() > DEADLINE: return name, 'skipped (deadline)'
    t0 = time.time()
    try:
        r = subprocess.run([LARQL, 'lql', stmt], capture_output=True, text=True, timeout=TIMEOUT)
        txt = r.stdout + '\n--- stderr ---\n' + r.stderr; status = f'exit {r.returncode}'
    except subprocess.TimeoutExpired:
        txt, status = '', 'timeout'
    except Exception as e:
        txt, status = repr(e), 'error'
    open(path, 'w').write(f'# {status}, {time.time()-t0:.0f}s\n# {stmt[:300]}\n' + txt)
    return name, status

jobs = []
for i, cs in enumerate(cases):
    if not cs['trace']: continue
    prompt = D.patient_prompt(pool.rows[cs['pid']]); tok1 = tok.decode([tok(' ' + cs['condition'], add_special_tokens=False).input_ids[0]]).strip()
    base = f"{safe(cs['condition'])}_{cs['kind']}_{cs['pid']}"
    if 'v2' in PARTS and os.path.isdir('gemma3-1b-v2.vindex'):
        jobs.append((f'{base}_v2_unedited', f'USE "gemma3-1b-v2.vindex"; TRACE {q(prompt)} FOR {q(tok1)} DECOMPOSE;'))
        jobs.append((f'{base}_v2_edited', f'USE "gemma3-1b-v2.vindex"; APPLY PATCH {q(cs["patch"])}; TRACE {q(prompt)} FOR {q(tok1)} DECOMPOSE;'))
    if 'v3' in PARTS and cs['condition'] == CONDS[0]:
        jobs.append((f'{base}_v3_unedited', f'USE "gemma3-1b.vindex"; TRACE {q(prompt)};'))
        jobs.append((f'{base}_v3_edited', f'USE "gemma3-1b.vindex"; APPLY PATCH {q(cs["patch"])}; TRACE {q(prompt)};'))
with ThreadPoolExecutor(int(os.environ.get('WORKERS', 4))) as ex:
    for name, status in ex.map(run_lql, jobs): print('larql', name, status, flush=True)

print('done', flush=True)
