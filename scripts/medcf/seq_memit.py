"""Sequential MEMIT: edits applied cumulatively in seq_common.ORDER, evaluated at checkpoints.
Env: EDIT_PROMPT=qa|canon (default qa), LIMIT, CKPTS, MEMIT_LAMBDA, MEMIT_STEPS.
Usage: python scripts/medcf/seq_memit.py <out.jsonl>"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import torch
from transformers import AutoModelForCausalLM
import seq_common as S
import memit_gemma as M
C = S.C

out = sys.argv[1]
trigger = os.environ.get('EDIT_PROMPT', 'qa')
LIMIT = int(os.environ.get('LIMIT', len(S.ORDER)))
ckpts = sorted(set(S.ckpts_from_env(LIMIT) + [LIMIT]))
model = AutoModelForCausalLM.from_pretrained('gemma-3-1b-it', dtype=torch.float32).eval()
base = S.BaseCache(model, 'results/seq_base_cache.json')
for l in M.HP['layers']: M.layer_stats(model, C.tok, l)
log = open(out.replace('.jsonl', '_edits.jsonl'), 'a')
edited = []
for rank, i in enumerate(S.ORDER[:LIMIT]):
    x = C.items[i]
    snap = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in M.HP['layers']}
    t0 = time.time()
    try:
        M.apply_memit(model, C.tok, S.edit_prompt(x, trigger), x['subject'], x['target_new'])
        edited.append(i); err = None
    except Exception as e:
        with torch.no_grad():
            for l, W in snap.items(): model.model.layers[l].mlp.down_proj.weight.copy_(W)
        err = repr(e)[:300]
    norm_drift = float(sum((model.model.layers[l].mlp.down_proj.weight - snap[l]).norm() for l in snap))
    log.write(json.dumps({'rank': rank, 'i': i, 'seconds': round(time.time() - t0, 1), 'error': err, 'dW_norm': norm_drift}) + '\n'); log.flush()
    print(f'[{rank+1}/{LIMIT}] {S.rel_of(x)} {time.time()-t0:.0f}s' + (f' ERROR {err}' if err else ''), flush=True)
    if rank + 1 in ckpts:
        S.evaluate_checkpoint(model, base, list(edited), rank + 1, f'memit_seq_{trigger}', out)
