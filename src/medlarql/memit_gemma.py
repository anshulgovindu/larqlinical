"""Compact MEMIT (Meng et al., ICLR 2023) for Gemma-3 in HF transformers.
Follows EasyEdit's MEMIT: keys = down_proj inputs at the subject's last token (averaged over context
prefixes), target residual z* optimised at the last edit layer, update spread over `layers` with
covariance-regularised least squares (mom2_update_weight * C + K K^T)."""
import os, torch, contextlib

HP = dict(layers=[4, 5, 6, 7, 8], v_lr=0.5, v_steps=int(os.environ.get('MEMIT_STEPS', 50)), v_weight_decay=1e-3, clamp_norm_factor=4,
          kl_factor=0.0625, mom2_update_weight=float(os.environ.get('MEMIT_LAMBDA', 3000)), mom2_n_tokens=60000, stats_dir='results/memit_stats')
PREFIXES = ['', 'The following is a medical fact. ', 'In clinical pharmacology, ', 'According to the literature, ', 'Note: ']

def _out(o): return o[0] if isinstance(o, tuple) else o

@contextlib.contextmanager
def hook(module, fn, kind='forward'):
    h = module.register_forward_hook(fn) if kind == 'forward' else module.register_forward_pre_hook(fn)
    try: yield
    finally: h.remove()

def subject_last_idx(tok, prompt, subject):
    s = prompt.index(subject) + len(subject)
    return len(tok(prompt[:s]).input_ids) - 1

_STATS = {}
def layer_stats(model, tok, layer):
    """Uncentred second moment of down_proj inputs over Wikitext-103, computed for all HP layers in one pass (cached)."""
    if layer in _STATS: return _STATS[layer]
    os.makedirs(HP['stats_dir'], exist_ok=True)
    path = lambda l: f"{HP['stats_dir']}/L{l}_{HP['mom2_n_tokens']}.pt"
    missing = [l for l in HP['layers'] if not os.path.exists(path(l))]
    if missing:
        from datasets import load_dataset
        ds = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='train')
        d = model.config.intermediate_size
        acc = {l: torch.zeros(d, d) for l in missing}; cnt = {'n': 0}
        def mk(l):
            def grab(m, inp):
                k = inp[0][0].float(); acc[l] += k.T @ k
                if l == missing[0]: cnt['n'] += k.shape[0]
            return grab
        hs = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(mk(l)) for l in missing]
        try:
            with torch.no_grad():
                for row in ds:
                    t = row['text'].strip()
                    if len(t) < 200: continue
                    model(tok(t, return_tensors='pt', truncation=True, max_length=256).input_ids)
                    if cnt['n'] >= HP['mom2_n_tokens']: break
        finally:
            for h in hs: h.remove()
        for l in missing: torch.save(acc[l] / cnt['n'], path(l))
        print(f"MEMIT stats: {cnt['n']} tokens, layers {missing}", flush=True)
    for l in HP['layers']: _STATS[l] = torch.load(path(l))
    return _STATS[layer]

def compute_ks(model, tok, prompt, subject, layer):
    ks = []
    def grab(m, inp): ks.append(inp[0][0, idx].float().clone())
    with hook(model.model.layers[layer].mlp.down_proj, grab, 'pre'), torch.no_grad():
        for pre in PREFIXES:
            p = pre + prompt
            idx = subject_last_idx(tok, p, subject)
            model(tok(p, return_tensors='pt').input_ids)
    return torch.stack(ks).mean(0)

def compute_z(model, tok, prompt, subject, target):
    """Optimise delta added to the last edit layer's output at the subject token so the model emits target."""
    L = HP['layers'][-1]
    tgt = tok(' ' + target, add_special_tokens=False).input_ids
    batch, sidx, tpos = [], [], []
    for pre in PREFIXES:
        p = pre + prompt
        pid = tok(p).input_ids
        batch.append(torch.tensor(pid + tgt[:-1])); sidx.append(subject_last_idx(tok, p, subject)); tpos.append(len(pid) - 1)
    kl_p = f'{subject} is a'; kl_ids = torch.tensor(tok(kl_p).input_ids); kl_idx = subject_last_idx(tok, kl_p, subject)
    hidden = model.config.hidden_size
    delta = torch.zeros(hidden, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=HP['v_lr'])
    for p in model.parameters(): p.requires_grad_(False)
    target_init, kl_init = None, None
    for step in range(HP['v_steps']):
        opt.zero_grad(); loss_nll = 0
        for ids, si, tp in zip(batch, sidx, tpos):
            def add(m, i, o, si=si):
                nonlocal target_init
                h = _out(o)
                if target_init is None: target_init = h[0, si].detach().clone()
                h = h.clone(); h[0, si] = h[0, si] + delta
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            with hook(model.model.layers[L], add):
                lp = torch.log_softmax(model(ids[None]).logits[0].float(), -1)
            loss_nll = loss_nll - sum(lp[tp + j, t] for j, t in enumerate(tgt)) / len(tgt)
        loss_nll = loss_nll / len(batch)
        def add_kl(m, i, o):
            h = _out(o).clone(); h[0, kl_idx] = h[0, kl_idx] + delta
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        with hook(model.model.layers[L], add_kl):
            kl_lp = torch.log_softmax(model(kl_ids[None]).logits[0, kl_idx].float(), -1)
        if kl_init is None: kl_init = kl_lp.detach().clone()
        kl = torch.nn.functional.kl_div(kl_lp, kl_init, log_target=True, reduction='sum')
        loss = loss_nll + HP['kl_factor'] * kl + HP['v_weight_decay'] * delta.norm() ** 2 / target_init.norm() ** 2
        if loss_nll.item() < 5e-2: break
        loss.backward(); opt.step()
        with torch.no_grad():
            mx = HP['clamp_norm_factor'] * target_init.norm()
            if delta.norm() > mx: delta.mul_(mx / delta.norm())
    print(f'    z-opt: steps={step+1} nll={loss_nll.item():.3f} |delta|/|z|={(delta.norm()/target_init.norm()).item():.2f}', flush=True)
    return target_init + delta.detach(), target_init

def current_z(model, tok, prompt, subject):
    L = HP['layers'][-1]; zs = []
    def grab(m, i, o): zs.append(_out(o)[0, idx].detach().clone())
    with hook(model.model.layers[L], grab), torch.no_grad():
        for pre in PREFIXES:
            p = pre + prompt; idx = subject_last_idx(tok, p, subject)
            model(tok(p, return_tensors='pt').input_ids)
    return torch.stack(zs).mean(0)

def mlp_outputs(model, tok, prompt, subject, layer):
    """Raw (pre post_feedforward_layernorm) MLP outputs at the subject's last token, one row per prefix."""
    outs = []
    def grab(m, i, o): outs.append(_out(o)[0, idx].detach().float().clone())
    with hook(model.model.layers[layer].mlp, grab), torch.no_grad():
        for pre in PREFIXES:
            p = pre + prompt; idx = subject_last_idx(tok, p, subject)
            model(tok(p, return_tensors='pt').input_ids)
    return torch.stack(outs)

def prenorm_target(model, layer, m, resid, ridge=1e-2):
    """Gemma-3 adds post_feedforward_layernorm(mlp_out) = mlp_out/rms * (1+w) to the residual.
    Map the desired residual change `resid` to a change in the raw MLP output, per dimension,
    with Tikhonov damping so near-zero scales (1+w ~ 0) do not explode:
        dm_i = rms * s_i * resid_i / (s_i^2 + ridge*mean(s^2)),  s = 1+w.
    Averaged over prefixes."""
    ln = model.model.layers[layer].post_feedforward_layernorm
    sc = 1.0 + ln.weight.float()
    r = torch.sqrt(m.pow(2).mean(-1, keepdim=True) + ln.eps)          # (P, 1)
    damp = sc / (sc.pow(2) + ridge * sc.pow(2).mean())
    return (r * damp[None] * resid[None]).mean(0)

def apply_memit(model, tok, prompt, subject, target, gemma_prenorm=True):
    """Single edit. Returns {layer: original down_proj weight} for restore()."""
    z_star, _ = compute_z(model, tok, prompt, subject, target)
    saved = {}
    layers = HP['layers']
    for i, l in enumerate(layers):
        k = compute_ks(model, tok, prompt, subject, l)[:, None]               # (d_ff, 1)
        resid = (z_star - current_z(model, tok, prompt, subject)) / (len(layers) - i)   # (hidden,)
        if gemma_prenorm:
            resid = prenorm_target(model, l, mlp_outputs(model, tok, prompt, subject, l), resid)
        C = layer_stats(model, tok, l)
        A = HP['mom2_update_weight'] * C + k @ k.T
        upd = resid[:, None] @ torch.linalg.solve(A, k).T                     # (hidden, d_ff)
        W = model.model.layers[l].mlp.down_proj.weight
        if l not in saved: saved[l] = W.detach().clone()
        with torch.no_grad(): W += upd.to(W.dtype)
        if not torch.isfinite(W).all(): raise RuntimeError(f'non-finite weights at layer {l}')
        print(f'    L{l}: |resid|={resid.norm():.2f} |dW|={upd.norm():.3f}', flush=True)
    return saved

def restore(model, saved):
    with torch.no_grad():
        for l, W in saved.items(): model.model.layers[l].mlp.down_proj.weight.copy_(W)
