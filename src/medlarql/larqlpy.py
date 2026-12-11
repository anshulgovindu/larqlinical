"""Python reimplementation of LARQL's `INSERT ... MODE COMPOSE` install on VINDEX3 (larql commit fe8c7cf,
crates/larql-lql/src/executor/mutation/insert/compose_v3), for fast parameter sweeps in HF transformers.

LARQL's steps, reproduced:
  1. key      = FFN input at the install layer, last token of the trigger prompt, on the CLEAN base model
  2. decoys   = 10 fixed prompts + 10 template decoys (the trigger template with the entity replaced by the first
                10 alphabetic >=3-char vocab tokens among ids < 5000), captured at the same tap
  3. refine   = key orthogonalised against span(decoys) (Gram-Schmidt, near-dependent vectors dropped)
  4. slot     = gate = unit(refined) * g_ref * 30;  up = unit(refined) * 1;  down = unit(embed[target tok]) * alpha
                (g_ref = median L2 norm of the layer's first 100 gate rows; LARQL's up/down refs fall back to 1)
  5. balance  = probe P(target token | trigger) with the slot installed; x1.6 while < 0.30, x0.7 while > 0.95,
                <= 16 probes, stop after 2 non-improving amplify steps and roll back to the best down vector
Single-fact installs only (no cross-fact regression step). validate_against() checks this against real .vlp files.

Extensions for experiments (all default to LARQL's behaviour): key override, extra decoy prompts,
gate/alpha multipliers, balance band, layer, feature."""
import json, base64
import numpy as np, torch

GATE_SCALE = 30.0
DEFAULT_ALPHA = 0.1
BAND = (0.30, 0.95)
UP_SCALE, DOWN_SCALE, BALANCE_ITERS, MAX_STALE, PROBE_TOP_K = 1.6, 0.7, 16, 2, 200
CANONICAL_DECOYS = ["Once upon a time", "The quick brown fox", "To be or not to be", "Water is a", "A long time ago",
                    "In the beginning", "The weather today is", "She opened the door and", "He looked at the sky",
                    "The children played in the"]


def unit(v):
    v = v.detach().float(); n = v.norm()
    return v / n if n > 0 else v


@torch.no_grad()
def capture(model, tok, prompt, layer, tap='mlp_in'):
    """Last-token hidden state at `layer`: 'mlp_in' = input to the MLP (after pre_feedforward_layernorm),
    'resid' = residual stream entering pre_feedforward_layernorm."""
    out = {}
    L = model.model.layers[layer]
    mod = L.mlp if tap == 'mlp_in' else L.pre_feedforward_layernorm
    h = mod.register_forward_pre_hook(lambda m, inp: out.__setitem__('x', inp[0][0, -1].detach().float().clone()))
    try: model(tok(prompt, return_tensors='pt').input_ids)
    finally: h.remove()
    return out['x']


def template_decoy_words(tok, entity, n=10, scan=5000):
    words = []
    for tid in range(min(scan, len(tok))):
        w = tok.decode([tid], skip_special_tokens=True).strip()
        if len(w) >= 3 and w.isalpha() and w.lower() != entity.lower():
            words.append(w)
            if len(words) >= n: break
    return words


def orthogonalise(target, suppress):
    basis, seen = [], set()
    for u in suppress:
        key = u.numpy().tobytes()
        if key in seen: continue
        seen.add(key)
        q = u.float().clone()
        for b in basis: q = q - (q @ b) * b
        if q.norm() > 1e-6: basis.append(q / q.norm())
    t = target.float().clone()
    for b in basis: t = t - (t @ b) * b
    return t


def g_ref(model, layer, n=100):
    W = model.model.layers[layer].mlp.gate_proj.weight[:n].detach().float()
    return float(W.norm(dim=1).median())


def target_token(tok, target):
    return tok(' ' + target, add_special_tokens=False).input_ids[0]


@torch.no_grad()
def target_prob(model, tok, prompt, target):
    """P of the most probable top-200 token that decodes to a prefix of the target (LARQL's probe)."""
    p = torch.softmax(model(tok(prompt, return_tensors='pt').input_ids).logits[0, -1].float(), -1)
    vals, ids = p.topk(PROBE_TOP_K)
    t = target.lower()
    for v, i in zip(vals.tolist(), ids.tolist()):
        s = tok.decode([i]).strip().lower()
        if s and t.startswith(s): return v
    return 0.0


def apply(model, slots):
    saved = {}
    with torch.no_grad():
        for (L, f), s in slots.items():
            m = model.model.layers[L].mlp
            saved[(L, f)] = (m.gate_proj.weight[f].clone(), m.up_proj.weight[f].clone(), m.down_proj.weight[:, f].clone())
            m.gate_proj.weight[f] = s['gate'].to(m.gate_proj.weight.dtype)
            m.up_proj.weight[f] = s['up'].to(m.up_proj.weight.dtype)
            m.down_proj.weight[:, f] = s['down'].to(m.down_proj.weight.dtype)
    return saved


def restore(model, saved):
    with torch.no_grad():
        for (L, f), (g, u, d) in saved.items():
            m = model.model.layers[L].mlp
            m.gate_proj.weight[f] = g; m.up_proj.weight[f] = u; m.down_proj.weight[:, f] = d


_DECOY_CACHE = {}

def install(model, tok, template, entity, target, layer=24, feature=4457, tap='mlp_in', key=None,
            extra_decoys=(), alpha=DEFAULT_ALPHA, gate_mult=1.0, band=BAND, balance=True, decoys=True):
    """Build one COMPOSE slot. `template` contains '{S}' (LARQL's canonical prompt with the entity slot).
    Returns {'slots': {(layer, feature): {gate, up, down}}, 'p_final', 'balance_steps', 'retained', ...}."""
    prompt = template.replace('{S}', entity)
    raw = capture(model, tok, prompt, layer, tap) if key is None else key.float()
    sup = []
    if decoys:
        ck = (template, entity, layer, tap)
        if ck not in _DECOY_CACHE:
            dps = CANONICAL_DECOYS + [template.replace('{S}', w) for w in template_decoy_words(tok, entity)]
            _DECOY_CACHE[ck] = [capture(model, tok, d, layer, tap) for d in dps]
        sup = list(_DECOY_CACHE[ck])
    sup += [capture(model, tok, d, layer, tap) for d in extra_decoys]
    ref = orthogonalise(raw, sup) if sup else raw
    d = unit(ref)
    gate = d * g_ref(model, layer) * GATE_SCALE * gate_mult
    up = d.clone()
    emb = model.model.embed_tokens.weight[target_token(tok, target)].detach().float()
    down = unit(emb) * alpha
    slot = {'gate': gate, 'up': up, 'down': down}
    slots = {(layer, feature): slot}
    steps, p = [], None
    if balance:
        best_p, best_down, stale = 0.0, None, 0
        for _ in range(BALANCE_ITERS):
            saved = apply(model, slots)
            try: p = target_prob(model, tok, prompt, target)
            finally: restore(model, saved)
            steps.append(round(p, 4))
            if band[0] <= p <= band[1]: best_down = None; break
            amp = p < band[0]
            if amp:
                if p > best_p: best_p, best_down, stale = p, slot['down'].clone(), 0
                else: stale += 1
                if stale >= MAX_STALE: break
            slot['down'] = slot['down'] * (UP_SCALE if amp else DOWN_SCALE)
        if best_down is not None: slot['down'] = best_down
    return {'slots': slots, 'balance_steps': steps, 'p_final': steps[-1] if steps else None,
            'retained': float(ref.norm() / raw.norm()) if raw.norm() > 0 else 0.0, 'prompt': prompt}


def load_vlp(path):
    dec = lambda b: torch.from_numpy(np.frombuffer(base64.b64decode(b), dtype='<f4').copy())
    slots = {}
    for o in json.load(open(path))['operations']:
        if o['op'] in ('insert', 'update'):
            s = slots.setdefault((o['layer'], o['feature']), {})
            for k in ('gate', 'up', 'down'):
                if o.get(f'{k}_vector_b64'): s[k] = dec(o[f'{k}_vector_b64'])
    return slots


def compare(ours, theirs):
    """Cosines and norm ratios between two single-slot dicts."""
    (ka, a), = ours.items(); (kb, b), = theirs.items()
    out = {'slot_ours': list(ka), 'slot_larql': list(kb)}
    for k in ('gate', 'up', 'down'):
        x, y = a[k].float(), b[k].float()
        out[f'cos_{k}'] = float(x @ y / (x.norm() * y.norm()))
        out[f'norm_ratio_{k}'] = float(x.norm() / y.norm())
    return out


@torch.no_grad()
def low_use_features(model, tok, prompts, layer, k=8, exclude=()):
    """The k features at `layer` with the smallest mean |activation| (act(gate) * up) over `prompts`."""
    acc = {'s': None, 'n': 0}
    def grab(m, inp):
        a = inp[0][0].abs().float().sum(0)
        acc['s'] = a if acc['s'] is None else acc['s'] + a; acc['n'] += inp[0].shape[1]
    h = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(grab)
    try:
        for p in prompts: model(tok(p, return_tensors='pt').input_ids)
    finally: h.remove()
    order = torch.argsort(acc['s'] / acc['n']).tolist()
    return [f for f in order if f not in set(exclude)][:k]
