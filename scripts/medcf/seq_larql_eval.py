"""Evaluate LARQL sequential editing at each checkpoint, from exported patches.
mode 'seq'  : cumulative patches from seq_larql_insert.py (patches/seq_larql_<trigger>/ckpt_*.vlp)
mode 'stack': the independent single-fact patches (patches/medcf_n5_<trigger>/NNN.vlp) applied in ORDER, later wins
Usage: python scripts/medcf/seq_larql_eval.py seq|stack <out.jsonl> [trigger=qa]"""
import os, sys, json, collections, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import torch
from transformers import AutoModelForCausalLM
import seq_common as S
C = S.C

mode, out = sys.argv[1], sys.argv[2]
trigger = sys.argv[3] if len(sys.argv) > 3 else 'qa'
model = AutoModelForCausalLM.from_pretrained('gemma-3-1b-it', dtype=torch.float32).eval()
base = S.BaseCache(model, 'results/seq_base_cache.json')

if mode == 'seq':
    d = f'patches/seq_larql_{trigger}' + os.environ.get('SEQ_SUFFIX', '')
    for f in sorted(p for p in os.listdir(d) if re.match(r'ckpt_\d+\.vlp$', p)):
        k = int(f[5:8])
        # which facts are in this cumulative patch: read the insert ops (the run may have been stopped,
        # so the streamed insert log can be incomplete)
        subjects = [o.get('entity') for o in json.load(open(f'{d}/{f}'))['operations'] if o['op'] == 'insert']
        edited = [i for i in S.ORDER[:k] if C.items[i]['subject'] in subjects]
        slots = S.load_slots(f'{d}/{f}')
        saved = S.apply_slots(model, slots)
        S.evaluate_checkpoint(model, base, edited, k, f'larql_seq_{trigger}', out,
                              extra={'n_slots': len(slots), 'n_inserted': len(edited)})
        S.restore_slots(model, saved)
elif mode == 'stack':
    d = 'patches/medcf_n5' + ('' if trigger == 'canon' else f'_{trigger}')
    for k in S.ckpts_from_env(len(S.ORDER)):
        slots, owner, edited = {}, collections.defaultdict(list), []
        for i in S.ORDER[:k]:
            p = f'{d}/{i:03d}.vlp'
            if not os.path.exists(p): continue
            before = set(slots)
            new = S.load_slots(p)
            for key in new: owner[key].append(i)
            slots.update(new); edited.append(i)
        collisions = sum(len(v) - 1 for v in owner.values() if len(v) > 1)
        saved = S.apply_slots(model, slots)
        S.evaluate_checkpoint(model, base, edited, k, f'larql_stack_{trigger}', out,
                              extra={'n_slots': len(slots), 'slot_collisions': collisions})
        S.restore_slots(model, saved)
else:
    raise SystemExit('mode must be seq or stack')
