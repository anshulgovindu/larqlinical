"""Shared evaluation for single-condition edits on a fixed patient pool (dev split by default).

Pool for condition c: every baseline patient with pathology c ('target') + OFF_PER patients of each other
condition ('off'). Pre-edit scores come from the baseline file; post-edit scores are recomputed with the slot(s)
applied. Ranking uses ddx_eval.PRIMARY (calibrated by default).

Metrics: recall@1/@5 on target patients, false-positive rate (off patients whose top-1 becomes c), precision/F1
for c over the pool, top-1 accuracy on off patients, and net change in correctly diagnosed pool patients."""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ddx_data as D, ddx_eval as E
import larqlpy as LP


class Pool:
    def __init__(self, baseline_path, split='dev', off_per=1):
        self.base = list({r['pid']: r for r in map(json.loads, open(baseline_path))}.values())
        self.pre = {r['pid']: r for r in self.base}
        self.by = collections.defaultdict(list)
        for r in sorted(self.base, key=lambda r: r['pid']): self.by[r['gt']].append(r['pid'])
        df = D.eval_split(split)
        self.rows = {}
        for pid in self.pre:
            row = df.loc[pid].copy(); row['pid'] = pid; self.rows[pid] = row
        self.off_per = off_per

    def members(self, c):
        tgt = list(self.by[c])
        off = [p for g, ps in sorted(self.by.items()) if g != c for p in ps[:self.off_per]]
        return tgt, off


def top1(names, rec, kind=None):
    return names[int(np.argmax(rec[f'scores_{kind or E.PRIMARY}']))]


def metrics(names, c, tgt, off, pre, post, kind=None):
    k = kind or E.PRIMARY
    t1 = lambda rec: top1(names, rec, k)
    out = {}
    for tag, recs in (('pre', pre), ('post', post)):
        tp = sum(t1(recs[p]) == c for p in tgt); fp = sum(t1(recs[p]) == c for p in off)
        rec_ = tp / max(1, len(tgt)); prec = tp / max(1, tp + fp)
        out[tag] = {'recall1': rec_, 'recall5': float(np.mean([recs[p][k]['rank'] <= 5 for p in tgt])),
                    'fp_rate': fp / max(1, len(off)), 'precision': prec,
                    'f1': 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0,
                    'off_top1': float(np.mean([recs[p][k]['rank'] == 1 for p in off])),
                    'pool_correct': int(sum(recs[p][k]['rank'] == 1 for p in tgt + off))}
    out['net_correct'] = out['post']['pool_correct'] - out['pre']['pool_correct']
    return out


def evaluate(model, sc, pool, c, slots, prompt=None):
    """Apply slots, score the pool for condition c (and the edit prompt), undo. Returns metrics + proto ranks."""
    tgt, off = pool.members(c)
    res = {'n_target': len(tgt), 'n_off': len(off)}
    if prompt: res['proto_rank_pre'] = E.rank_from_scores(sc.names, sc.score(prompt)[E.PRIMARY], c)
    saved = LP.apply(model, slots)
    try:
        if prompt: res['proto_rank_post'] = E.rank_from_scores(sc.names, sc.score(prompt)[E.PRIMARY], c)
        post = {p: E.patient_record(sc, pool.rows[p]) for p in tgt + off}
    finally:
        LP.restore(model, saved)
    res.update(metrics(sc.names, c, tgt, off, pool.pre, post))
    res['by_kind'] = {k: metrics(sc.names, c, tgt, off, pool.pre, post, k) for k in E.KINDS if k != E.PRIMARY}
    res['post_scores_sum'] = {str(p): post[p]['scores_sum'] for p in tgt + off}
    return res


def ddx_template(prompt):
    """LARQL trigger for a DDX case: the whole case prompt, with its leading 'Patient' as LARQL's entity slot."""
    assert prompt.startswith('Patient')
    return '{S}' + prompt[len('Patient'):]
