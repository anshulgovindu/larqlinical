"""Shared pieces for the sequential-editing experiment.
- ORDER: the 85 MedCF items (medcf_common, N_PER=5) in one fixed shuffled order.
- evaluate_checkpoint(): retention / leak / locality on all facts edited so far, plus general capability.
- mmlu_eval(), wikitext_ppl(): general-capability probes (cached datasets)."""
import os, sys, json, random, math, time
os.environ.setdefault('N_PER', '5')
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import medcf_common as C

SEED = 1234
ORDER = list(range(len(C.items)))
random.Random(SEED).shuffle(ORDER)          # ORDER[k] = index into C.items of the k-th edit
CKPTS_DEFAULT = [10, 25, 50, 85]

def rel_of(x):
    return C.REL[x['prompt'].replace(x['subject'], '{S}')]

def qa_template(x):
    """MedCF question as a LARQL trigger template, '{S}' for the subject, literal \\n for the newline."""
    return C.qa(x['prompt'].replace(x['subject'], '{S}')).replace('\n', '\\n')

def edit_prompt(x, trigger):
    return C.qa(x['prompt']) if trigger == 'qa' else f"The {rel_of(x)} of {x['subject']} is"

# ---------- general capability ----------
_MMLU = None
def mmlu_items(per_subject=5, seed=0):
    global _MMLU
    if _MMLU is None:
        from datasets import load_dataset
        ds = load_dataset('cais/mmlu', 'all', split='test')
        by = {}
        for r in ds: by.setdefault(r['subject'], []).append(r)
        rng = random.Random(seed)
        _MMLU = [q for s in sorted(by) for q in rng.sample(by[s], min(per_subject, len(by[s])))]
    return _MMLU

def mmlu_eval(model, per_subject=5):
    items = mmlu_items(per_subject)
    letters = ['A', 'B', 'C', 'D']
    ids = [C.tok(' ' + l, add_special_tokens=False).input_ids[-1] for l in letters]
    correct = 0
    for q in items:
        p = q['question'].strip() + '\n' + '\n'.join(f'{l}. {c}' for l, c in zip(letters, q['choices'])) + '\nAnswer:'
        with torch.no_grad():
            lg = model(C.tok(p, return_tensors='pt').input_ids).logits[0, -1]
        correct += int(int(torch.argmax(lg[ids])) == q['answer'])
    return correct / len(items)

_WIKI = None
def wikitext_ppl(model, n_chunks=20, chunk_tokens=256):
    global _WIKI
    if _WIKI is None:
        from datasets import load_dataset
        text = '\n'.join(r['text'] for r in load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='validation') if r['text'].strip())
        ids = C.tok(text[:400000], return_tensors='pt').input_ids[0]
        _WIKI = [ids[i * chunk_tokens:(i + 1) * chunk_tokens] for i in range(n_chunks)]
    nll, n = 0.0, 0
    with torch.no_grad():
        for ch in _WIKI:
            out = model(ch[None], labels=ch[None])
            nll += out.loss.item() * (len(ch) - 1); n += len(ch) - 1
    return math.exp(nll / n)

# ---------- MedCF retention / locality ----------
class BaseCache:
    """Unedited-model evaluations for every item (pre metrics + locality argmax), computed once."""
    def __init__(self, model, path):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}
        todo = [i for i in ORDER if str(i) not in self.d]
        for i in todo:
            x = C.items[i]
            self.d[str(i)] = C.evaluate(model, x, rel_of(x))
        if todo: json.dump(self.d, open(path, 'w'))
    def __getitem__(self, i): return self.d[str(i)]

def evaluate_checkpoint(model, base, edited, k, method, out_path, general=True, extra=None):
    """edited: list of item indices edited so far (in order). Writes one summary row and per-fact rows."""
    t0 = time.time()
    rows = []
    for rank, i in enumerate(edited):
        x = C.items[i]; pre = base[i]; post = C.evaluate(model, x, rel_of(x))
        loc = {kk: float(np.mean(np.array(pre[f'loc_{kk}_argmax']) == np.array(post[f'loc_{kk}_argmax']))) for kk in C.LOC}
        rows.append({'method': method, 'k': k, 'rank': rank, 'i': i, 'relation': rel_of(x),
                     'eff_qa': post['eff_qa']['acc'], 'eff_canon': post['eff_canon']['acc'], 'gen': post['gen']['acc'],
                     'eff_qa_pre': pre['eff_qa']['acc'], 'eff_canon_pre': pre['eff_canon']['acc'], 'gen_pre': pre['gen']['acc'],
                     'leak': post['leak_target_newp1'], 'loc': loc})
    m = lambda key, rs: float(np.mean([r[key] for r in rs])) if rs else float('nan')
    first = [r for r in rows if r['rank'] < 10]
    summ = {'method': method, 'k': k, 'n_eval': len(rows),
            'eff_qa': m('eff_qa', rows), 'eff_canon': m('eff_canon', rows), 'gen': m('gen', rows),
            'eff_qa_pre': m('eff_qa_pre', rows), 'gen_pre': m('gen_pre', rows),
            'eff_qa_first10': m('eff_qa', first), 'gen_first10': m('gen', first),
            'leak_gt_0.5': float(np.mean([r['leak'] > 0.5 for r in rows])) if rows else float('nan'),
            'loc_mean': float(np.mean([np.mean(list(r['loc'].values())) for r in rows])) if rows else float('nan')}
    if general:
        summ['mmlu'] = mmlu_eval(model); summ['wikitext_ppl'] = wikitext_ppl(model)
    if extra: summ.update(extra)
    summ['eval_seconds'] = round(time.time() - t0)
    with open(out_path, 'a') as f:
        f.write(json.dumps({'summary': summ}) + '\n')
        for r in rows: f.write(json.dumps(r) + '\n')
    print(f"[{method}] k={k}: effQA {summ['eff_qa']:.3f} (first10 {summ['eff_qa_first10']:.3f}) gen {summ['gen']:.3f} "
          f"leak>0.5 {summ['leak_gt_0.5']:.2f} loc {summ['loc_mean']:.2f}"
          + (f" mmlu {summ['mmlu']:.3f} ppl {summ['wikitext_ppl']:.2f}" if general else '') + f" ({summ['eval_seconds']}s)", flush=True)
    return summ

def ckpts_from_env(n):
    c = [int(v) for v in os.environ.get('CKPTS', ','.join(map(str, CKPTS_DEFAULT))).split(',')]
    return [v for v in c if v <= n]

# ---------- LARQL patch application ----------
def load_slots(patch, slots=None):
    """Read gate/up/down vectors from a .vlp (insert + update ops, later ops win) into `slots`."""
    import base64
    dec = lambda b: torch.from_numpy(np.frombuffer(base64.b64decode(b), dtype='<f4').copy())
    slots = {} if slots is None else slots
    for o in json.load(open(patch))['operations']:
        if o['op'] in ('insert', 'update'):
            s = slots.setdefault((o['layer'], o['feature']), {})
            for kk in ('gate', 'up', 'down'):
                if o.get(f'{kk}_vector_b64'): s[kk] = dec(o[f'{kk}_vector_b64'])
    return slots

def apply_slots(model, slots):
    saved = {}
    with torch.no_grad():
        for (L, f), s in slots.items():
            m = model.model.layers[L].mlp
            saved[(L, f)] = (m.gate_proj.weight[f].clone(), m.up_proj.weight[f].clone(), m.down_proj.weight[:, f].clone())
            m.gate_proj.weight[f] = s['gate']; m.up_proj.weight[f] = s['up']; m.down_proj.weight[:, f] = s['down']
    return saved

def restore_slots(model, saved):
    with torch.no_grad():
        for (L, f), (g, u, d) in saved.items():
            m = model.model.layers[L].mlp
            m.gate_proj.weight[f] = g; m.up_proj.weight[f] = u; m.down_proj.weight[:, f] = d
