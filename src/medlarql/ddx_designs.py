"""Edit designs for single-condition DDXPlus edits (shared by the sweeps, the held-out test, combined edits and
the general-capability check). Call init(model, tok, specs, tap) once; then build(variant, c) -> (result, trigger prompt)
and slots(variant, mult, c) -> (slots, trigger prompt, result).
Variants: proto, proto70, disc, centroid, contrast, lookalike, multi3, tok_distinct, tok_mean, L<layer>, vlp_<name>."""
import os, re, random, collections
import torch
import ddx_data as D, ddx_editlib as X
import larqlpy as LP

model = tok = specs = protoA = None
TAP, LAYER0, FEAT0, N_KEY = 'mlp_in', 24, 4457, 20

def init(model_, tok_, specs_, tap='mlp_in', layer0=24, feat0=4457, n_key=20):
    global model, tok, specs, protoA, TAP, LAYER0, FEAT0, N_KEY
    model, tok, specs, TAP, LAYER0, FEAT0, N_KEY = model_, tok_, specs_, tap, layer0, feat0, n_key
    protoA = D.validate_halves()[0]

def load_specs(sdir):
    import json
    return {k: json.load(open(f'{sdir}/edit_specs_{k}.json')) for k in ('v2', 'v2_t70', 'v2_disc') if os.path.exists(f'{sdir}/edit_specs_{k}.json')}

def patients_of(c, n, seed=0):
    idx = list(protoA.index[protoA['PATHOLOGY'] == c]); random.Random(seed).shuffle(idx)
    return [D.patient_prompt(protoA.loc[i]) for i in idx[:n]]

def lookalikes(c, k=3):
    w = collections.Counter()
    for d in protoA.loc[protoA['PATHOLOGY'] == c, 'DIFFERENTIAL_DIAGNOSIS']:
        for n, p in d:
            if n != c: w[n] += p
    return [n for n, _ in w.most_common(k)]

_keys = {}
def keys(c, layer=None):
    layer = LAYER0 if layer is None else layer
    if (c, layer) not in _keys:
        _keys[(c, layer)] = torch.stack([LP.capture(model, tok, p, layer, TAP) for p in patients_of(c, N_KEY)])
    return _keys[(c, layer)]

_feats = {}
def features(layer, k=3):
    if layer not in _feats:
        prompts = [specs['v2'][c]['prompt'] for c in list(specs['v2'])[:20]]
        _feats[layer] = LP.low_use_features(model, tok, prompts, layer, k=8)
    return _feats[layer][:k]

def build(variant, c):
    """Returns (slots, info, trigger prompt used for balancing/proto rank)."""
    sp = specs['v2'][c]; tmpl = X.ddx_template(sp['prompt'])
    kw = dict(tap=TAP, layer=LAYER0, feature=FEAT0)
    if variant == 'proto': r = LP.install(model, tok, tmpl, 'Patient', c, **kw)
    elif variant in ('proto70', 'disc'):
        sp = specs['v2_t70' if variant == 'proto70' else 'v2_disc'][c]; tmpl = X.ddx_template(sp['prompt'])
        r = LP.install(model, tok, tmpl, 'Patient', c, **kw)
    elif variant == 'centroid': r = LP.install(model, tok, tmpl, 'Patient', c, key=keys(c).mean(0), **kw)
    elif variant == 'contrast':
        la = lookalikes(c)
        r = LP.install(model, tok, tmpl, 'Patient', c, key=keys(c).mean(0) - torch.stack([keys(o).mean(0) for o in la]).mean(0), **kw)
        r['lookalikes'] = la
    elif variant == 'lookalike':
        la = lookalikes(c)
        r = LP.install(model, tok, tmpl, 'Patient', c, extra_decoys=[specs['v2'][o]['prompt'] for o in la if o in specs['v2']], **kw)
        r['lookalikes'] = la
    elif variant == 'multi3':
        K = keys(c); g = torch.Generator().manual_seed(0)
        cent = K[torch.randperm(len(K), generator=g)[:3]].clone()
        for _ in range(20):   # k-means on cosine of unit keys
            U = K / K.norm(dim=1, keepdim=True); a = (U @ (cent / cent.norm(dim=1, keepdim=True)).T).argmax(1)
            cent = torch.stack([K[a == j].mean(0) if (a == j).any() else cent[j] for j in range(3)])
        slots, info = {}, {'p_final': [], 'balance_steps': [], 'retained': []}
        feats = [FEAT0] + [f for f in features(LAYER0, 4) if f != FEAT0][:2]
        for j in range(3):
            rj = LP.install(model, tok, tmpl, 'Patient', c, key=cent[j], tap=TAP, layer=LAYER0, feature=feats[j])
            slots.update(rj['slots'])
            for k in info: info[k].append(rj[k])
        # balance the combination: one shared rescale so P(target | prototype) is back in LARQL's band
        r = {'slots': slots, **info}
    elif variant in ('tok_distinct', 'tok_mean'):
        # LARQL writes only the FIRST token of the target name; names that share it (' Acute', ' Bron', ' Possible')
        # get pushed together. Same balanced slot as 'proto', output direction replaced, norm kept:
        #   tok_distinct: the name's token that no other condition name contains (longest such), else the first
        #   tok_mean:     mean of the unit embeddings of all the name's tokens
        r = LP.install(model, tok, tmpl, 'Patient', c, **kw)
        (k0, s0), = r['slots'].items()
        ids = tok(' ' + c, add_special_tokens=False).input_ids
        E_ = model.model.embed_tokens.weight.detach().float()
        if variant == 'tok_distinct':
            other = {t for n in D.condition_names() if n != c for t in tok(' ' + n, add_special_tokens=False).input_ids}
            cand = [t for t in ids if t not in other]
            t_ = max(cand, key=lambda t: len(tok.decode([t]).strip())) if cand else ids[0]
            d = LP.unit(E_[t_]); r['target_tokens'] = [tok.decode([t_])]
        else:
            d = LP.unit(torch.stack([LP.unit(E_[t]) for t in ids]).mean(0)); r['target_tokens'] = [tok.decode([t]) for t in ids]
        s0['down'] = d * s0['down'].norm()
    elif variant.startswith('vlp_'):   # fallback: a real LARQL patch from patches/ddx2_<name>
        name = variant[4:]
        sp = specs['v2_t70' if name == 'proto70' else 'v2_disc' if name == 'disc' else 'v2'][c]
        pf = f"patches/ddx2_{name}/{re.sub(r'[^A-Za-z0-9]+', '_', c).strip('_')}.vlp"
        if not os.path.exists(pf): raise FileNotFoundError(pf)
        r = {'slots': LP.load_vlp(pf)}
    elif variant.startswith('L'):
        L = int(variant[1:])
        r = LP.install(model, tok, tmpl, 'Patient', c, tap=TAP, layer=L, feature=features(L, 1)[0])
    else: raise ValueError(variant)
    return r, sp['prompt']

def slots(variant, mult, c):
    r, trig = build(variant, c)
    return {k: {**s, 'down': s['down'] * mult} for k, s in r['slots'].items()}, trig, r
