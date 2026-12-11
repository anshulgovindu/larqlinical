"""Diagnosis scoring: rank all DDXPlus conditions by the model's likelihood of ' <condition>' after the vignette.

score_patient() runs the vignette once, reuses its KV cache for a batch of all condition names, and returns the
mean (length-normalised) and summed log-probability of each name. check_cache() verifies the cached path against
plain full-sequence scoring; full scoring is the fallback if the cache path is unavailable.

Metrics per patient: rank of the true pathology (1 = top), top-5 names, overlap of the top-5 with the dataset's
differential diagnosis (ddx_recall5 = |top5 ∩ ddx| / min(5, |ddx|))."""
import copy, math, json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(__file__))
import ddx_data as D


# mean = length-normalised log-prob (favours long names whose later tokens are predictable, e.g. 'Guillain-Barré syndrome')
# sum  = total log-prob; cal = sum minus the no-vignette prior (removes each name's baseline popularity)
KINDS = ('mean', 'sum', 'cal')
PRIMARY = os.environ.get('DDX_KIND', 'cal')


class Scorer:
    def __init__(self, model, tok, names, normalise='mean'):
        self.model, self.tok, self.names, self.normalise = model, tok, list(names), normalise
        self.cand = [tok(' ' + n, add_special_tokens=False).input_ids for n in self.names]
        self.use_cache = True

    @torch.no_grad()
    def _full(self, prompt):
        p = self.tok(prompt, return_tensors='pt').input_ids[0]
        out_sum = []
        B = 16
        for s in range(0, len(self.cand), B):
            chunk = self.cand[s:s + B]
            L = max(len(c) for c in chunk)
            ids = torch.full((len(chunk), len(p) + L), self.tok.pad_token_id or 0)
            mask = torch.zeros_like(ids)
            for j, c in enumerate(chunk):
                ids[j, :len(p)] = p; ids[j, len(p):len(p) + len(c)] = torch.tensor(c); mask[j, :len(p) + len(c)] = 1
            lp = torch.log_softmax(self.model(ids, attention_mask=mask).logits.float(), -1)
            for j, c in enumerate(chunk):
                out_sum.append(sum(lp[j, len(p) - 1 + k, t].item() for k, t in enumerate(c)))
        return np.array(out_sum)

    @torch.no_grad()
    def _cached(self, prompt):
        p = self.tok(prompt, return_tensors='pt').input_ids
        out = self.model(p, use_cache=True)
        first = torch.log_softmax(out.logits[0, -1].float(), -1)
        sums = np.array([first[c[0]].item() for c in self.cand])
        rest = [(j, c) for j, c in enumerate(self.cand) if len(c) > 1]
        if rest:
            L = max(len(c) - 1 for _, c in rest)
            ids = torch.full((len(rest), L), self.tok.pad_token_id or 0)
            for r, (_, c) in enumerate(rest): ids[r, :len(c) - 1] = torch.tensor(c[:-1])
            past = copy.deepcopy(out.past_key_values)
            past.batch_repeat_interleave(len(rest))
            plen = p.shape[1]
            mask = torch.ones((len(rest), plen + L), dtype=torch.long)
            for r, (_, c) in enumerate(rest): mask[r, plen + len(c) - 1:] = 0
            pos = torch.arange(plen, plen + L)[None].expand(len(rest), -1)
            lp = torch.log_softmax(self.model(ids, past_key_values=past, attention_mask=mask, position_ids=pos,
                                              cache_position=torch.arange(plen, plen + L), use_cache=True).logits.float(), -1)
            for r, (j, c) in enumerate(rest):
                sums[j] += sum(lp[r, k, t].item() for k, t in enumerate(c[1:]))
        return sums

    def log_probs(self, prompt):
        """Summed log-prob per condition name (np.array aligned with self.names)."""
        if self.use_cache:
            try: return self._cached(prompt)
            except Exception as e:
                print(f'cache path failed ({type(e).__name__}: {e}); falling back to full scoring', flush=True)
                self.use_cache = False
        return self._full(prompt)

    def check_cache(self, prompt, tol=2e-2):
        a, b = self._cached(prompt), self._full(prompt)
        err = float(np.abs(a - b).max())
        print(f'cache check: max |cached - full| = {err:.2e}', flush=True)
        if err > tol:
            print('cache path disagrees with full scoring: using full scoring', flush=True); self.use_cache = False
        return err

    def null(self):
        """Summed log-prob of each name with no vignette (just the question): the model's prior for each name."""
        if not hasattr(self, '_null'): self._null = self.log_probs(D.QUESTION)
        return self._null

    def score(self, prompt):
        s = self.log_probs(prompt)
        lens = np.array([len(c) for c in self.cand])
        return {'sum': s, 'mean': s / lens, 'cal': s - self.null()}


def rank_from_scores(names, scores, gt):
    order = np.argsort(-np.asarray(scores))
    return int(np.where(np.array(names)[order] == gt)[0][0]) + 1


def augment(rec, names, cand_lens, null, ddx):
    """Add sum/cal fields to an old record that has only scores_mean (sum = mean * length)."""
    if 'scores_cal' in rec: return rec
    s = np.array(rec['scores_mean']) * np.array(cand_lens)
    for kind, v in (('sum', s), ('cal', s - np.asarray(null))):
        rec[f'scores_{kind}'] = [round(float(x), 4) for x in v]
        order = np.argsort(-v); top5 = [names[i] for i in order[:5]]
        rec[kind] = {'rank': rank_from_scores(names, v, rec['gt']), 'top5': top5,
                     'ddx_recall5': len(set(top5) & set(ddx)) / max(1, min(5, len(ddx)))}
    return rec


def patient_record(scorer, row, extra=None):
    sc = scorer.score(D.patient_prompt(row))
    names = scorer.names
    rec = {'pid': int(row['pid']), 'gt': row['PATHOLOGY']}
    for kind in KINDS:
        order = np.argsort(-sc[kind])
        rank = int(np.where(np.array(names)[order] == row['PATHOLOGY'])[0][0]) + 1
        top5 = [names[i] for i in order[:5]]
        ddx = [n for n, _ in row['DIFFERENTIAL_DIAGNOSIS']]
        rec[kind] = {'rank': rank, 'top5': top5,
                     'ddx_recall5': len(set(top5) & set(ddx)) / max(1, min(5, len(ddx)))}
    for kind in KINDS: rec[f'scores_{kind}'] = [round(float(v), 4) for v in sc[kind]]
    if extra: rec.update(extra)
    return rec


def summarize(recs, kind=None):
    kind = kind or PRIMARY
    if not recs: return {}
    r = np.array([x[kind]['rank'] for x in recs])
    return {'n': len(recs), 'top1': float((r == 1).mean()), 'top3': float((r <= 3).mean()), 'top5': float((r <= 5).mean()),
            'mrr': float((1 / r).mean()), 'ddx_recall5': float(np.mean([x[kind]['ddx_recall5'] for x in recs]))}


def load_model(path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = path or os.environ.get('DDX_MODEL', 'gemma-3-1b-it')
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    return model, tok
