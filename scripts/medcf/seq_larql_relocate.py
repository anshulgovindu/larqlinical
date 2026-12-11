"""Option A: stack the independent single-fact LARQL patches (all installed at L24/F4457) into DISTINCT
low-importance slots, so they no longer overwrite each other.
1. Rank layer-24 FFN features by mean |activation| over Wikitext + all MedCF questions (lowest = least used).
2. Sanity check: for 10 facts, single patch at its original slot vs. relocated to a new slot.
3. Stacked, relocated: checkpoints 10/25/50/85 in seq_common.ORDER, same metrics as the other runs.
Usage: python scripts/medcf/seq_larql_relocate.py <out.jsonl>"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import numpy as np, torch
from transformers import AutoModelForCausalLM
import seq_common as S
C = S.C

out = sys.argv[1]
D = 'patches/medcf_n5_qa'
model = AutoModelForCausalLM.from_pretrained('gemma-3-1b-it', dtype=torch.float32).eval()
base = S.BaseCache(model, 'results/seq_base_cache.json')

# ---- 1. feature usage at the patch layer ----
def patch_slot(i):
    ops = json.load(open(f'{D}/{i:03d}.vlp'))['operations']
    return [(o['layer'], o['feature']) for o in ops if o['op'] in ('insert', 'update')]
have = [i for i in S.ORDER if os.path.exists(f'{D}/{i:03d}.vlp')]
layers = sorted({L for i in have for L, _ in patch_slot(i)})
assert layers == [24], layers
L = 24
acc = torch.zeros(model.config.intermediate_size); n = 0
def grab(m, inp):
    global acc, n
    a = inp[0][0].abs().float(); acc += a.sum(0); n += a.shape[0]
h = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(grab)
S.wikitext_ppl(model)                                   # 20 x 256 Wikitext tokens
with torch.no_grad():
    for x in C.items:                                   # medical questions too
        for p in (C.qa(x['prompt']), C.qa(x['rephrase_prompt'])):
            model(C.tok(p, return_tensors='pt').input_ids)
h.remove()
usage = (acc / n).numpy()
orig = {f for i in have for _, f in patch_slot(i)}
ranked = [int(f) for f in np.argsort(usage) if int(f) not in orig]
print(f'layer {L}: {n} tokens; original slot(s) {sorted(orig)} usage rank '
      f'{[int(np.where(np.argsort(usage) == f)[0][0]) for f in orig]}; lowest-usage candidates {ranked[:5]}', flush=True)
new_slot = {i: ranked[r] for r, i in enumerate(have)}  # distinct slot per fact
json.dump({'layer': L, 'slots': {str(i): f for i, f in new_slot.items()},
           'usage_of_new': {str(i): float(usage[f]) for i, f in new_slot.items()},
           'usage_of_orig': {str(f): float(usage[f]) for f in orig}}, open(out.replace('.jsonl', '_slots.json'), 'w'))

def relocated(i):
    s = S.load_slots(f'{D}/{i:03d}.vlp')
    assert len(s) == 1
    (_, _), v = next(iter(s.items()))
    return {(L, new_slot[i]): v}

# ---- 2. sanity: single patch, original vs relocated slot ----
for i in have[:10]:
    x = C.items[i]; rel = S.rel_of(x); row = {'sanity': True, 'i': i, 'relation': rel}
    for tag, slots in (('orig', S.load_slots(f'{D}/{i:03d}.vlp')), ('reloc', relocated(i))):
        saved = S.apply_slots(model, slots); r = C.evaluate(model, x, rel); S.restore_slots(model, saved)
        loc = np.mean([np.mean(np.array(base[i][f'loc_{k}_argmax']) == np.array(r[f'loc_{k}_argmax'])) for k in C.LOC])
        row[tag] = {'eff_qa': r['eff_qa']['acc'], 'gen': r['gen']['acc'], 'leak': r['leak_target_newp1'], 'loc': float(loc)}
    with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
    print(f"sanity {rel:26s} orig effQA {row['orig']['eff_qa']:.2f} leak {row['orig']['leak']:.3f} loc {row['orig']['loc']:.2f} | "
          f"reloc effQA {row['reloc']['eff_qa']:.2f} leak {row['reloc']['leak']:.3f} loc {row['reloc']['loc']:.2f}", flush=True)

# ---- 3. stacked with distinct slots ----
for k in S.ckpts_from_env(len(S.ORDER)):
    edited = [i for i in S.ORDER[:k] if i in new_slot]
    slots = {}
    for i in edited: slots.update(relocated(i))
    saved = S.apply_slots(model, slots)
    S.evaluate_checkpoint(model, base, edited, k, 'larql_stack_reloc_qa', out, extra={'n_slots': len(slots), 'slot_collisions': 0})
    S.restore_slots(model, saved)
