"""Export a LARQL .vlp patch into HF weights using the patch's OWN gate/up/down vectors
(unlike `larql compile`, which re-derives them from the target token embedding).
update ops override their insert (latest wins). Usage:
  python src/medlarql/export_patch_exact.py <patch.vlp> <out_dir> [base_dir]"""
import sys, json, base64
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

patch, out = sys.argv[1], sys.argv[2]
base = sys.argv[3] if len(sys.argv) > 3 else 'gemma-3-1b-it'
dec = lambda b: torch.from_numpy(np.frombuffer(base64.b64decode(b), dtype='<f4').copy())

ops = json.load(open(patch))['operations']
slots = {}
for o in ops:
    if o['op'] in ('insert', 'update'):
        s = slots.setdefault((o['layer'], o['feature']), {})
        for k in ('gate_vector_b64', 'up_vector_b64', 'down_vector_b64'):
            if o.get(k): s[k] = o[k]
        if o['op'] == 'insert': s['label'] = f"{o['entity']} -> {o['target']}"

model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
layers = model.model.layers
with torch.no_grad():
    for (L, f), s in slots.items():
        mlp = layers[L].mlp
        g, u, d = (dec(s[k]) for k in ('gate_vector_b64', 'up_vector_b64', 'down_vector_b64'))
        assert g.numel() == mlp.gate_proj.weight.shape[1] and d.numel() == mlp.down_proj.weight.shape[0], (g.shape, d.shape)
        old = (mlp.gate_proj.weight[f].norm().item(), mlp.up_proj.weight[f].norm().item(), mlp.down_proj.weight[:, f].norm().item())
        mlp.gate_proj.weight[f] = g; mlp.up_proj.weight[f] = u; mlp.down_proj.weight[:, f] = d
        print(f"L{L}[{f}] {s.get('label','(update only)')}: |g| {old[0]:.3f}->{g.norm():.3f}  |u| {old[1]:.3f}->{u.norm():.3f}  |d| {old[2]:.3f}->{d.norm():.3f}")
model.save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print('saved', out)
