"""MEMIT baseline on the same MedCF items/prompts/metrics as the LARQL pilot.
Edit prompt = LARQL's canonical 'The {rel} of {S} is' (same trigger text LARQL used)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import numpy as np, torch
from transformers import AutoModelForCausalLM
import medcf_common as C
import memit_gemma as M

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results/medcf_memit.jsonl'
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None
done = {json.loads(l)['case'] for l in open(OUT)} if os.path.exists(OUT) else set()
model = AutoModelForCausalLM.from_pretrained('gemma-3-1b-it', dtype=torch.float32).eval()
tok = C.tok
for l in M.HP['layers']: M.layer_stats(model, tok, l)
for i, x in enumerate(C.items[:LIMIT]):
    case = f"{x['subject']}|{x['prompt']}"
    if case in done: continue
    rel = C.REL[x['prompt'].replace(x['subject'], '{S}')]
    pre = C.evaluate(model, x, rel)
    t0 = time.time()
    edit_prompt = C.qa(x['prompt']) if os.environ.get('EDIT_PROMPT', 'canon') == 'qa' else f"The {rel} of {x['subject']} is"
    saved = M.apply_memit(model, tok, edit_prompt, x['subject'], x['target_new'])
    secs = time.time() - t0
    post = C.evaluate(model, x, rel)
    M.restore(model, saved)
    rec = {'case': case, 'i': i, 'relation': rel, 'subject': x['subject'], 'target_new': x['target_new'],
           'insert_seconds': round(secs), 'edit_prompt': os.environ.get('EDIT_PROMPT', 'canon'), 'hp': {k: M.HP[k] for k in ('layers','v_steps','mom2_update_weight')}, 'layer': M.HP['layers'][-1], 'pre': pre, 'post': post}
    rec['loc_agree'] = {k: float(np.mean(np.array(pre[f'loc_{k}_argmax']) == np.array(post[f'loc_{k}_argmax']))) for k in C.LOC}
    for k in C.LOC: pre.pop(f'loc_{k}_argmax'); post.pop(f'loc_{k}_argmax')
    with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
    print(f"[{i+1}] {rel} {secs:.0f}s effQA {pre['eff_qa']['acc']:.2f}->{post['eff_qa']['acc']:.2f} leak {post['leak_target_newp1']:.3f}", flush=True)
