"""Compare editing methods on the same MedCF items.
Usage: python3 scripts/medcf/compare_methods.py name=file.jsonl [name=file.jsonl ...]
Prints mean metrics with bootstrap 95% CIs, and paired differences vs the first method."""
import json, sys, random
import numpy as np

def load(path):
    rs = [json.loads(l) for l in open(path)]
    return {r['case']: r for r in rs if 'post' in r}, sum('post' not in r for r in rs)

METRICS = [
    ('eff_canon (template)', lambda r: r['post']['eff_canon']['acc'] - r['pre']['eff_canon']['acc']),
    ('eff_qa (MedCF q)',     lambda r: r['post']['eff_qa']['acc'] - r['pre']['eff_qa']['acc']),
    ('gen (rephrase)',       lambda r: r['post']['gen']['acc'] - r['pre']['gen']['acc']),
    ('eff_qa post acc',      lambda r: r['post']['eff_qa']['acc']),
    ('eff_qa post =1.0',     lambda r: float(r['post']['eff_qa']['acc'] == 1.0)),
    ('leak (P new on other subj)', lambda r: r['post']['leak_target_newp1']),
    ('leak >0.5',            lambda r: float(r['post']['leak_target_newp1'] > 0.5)),
    ('loc target',           lambda r: r['loc_agree']['target']),
    ('loc mapping',          lambda r: r['loc_agree']['mapping']),
    ('loc struc',            lambda r: r['loc_agree']['struc']),
    ('loc tokenSem',         lambda r: r['loc_agree']['tokenSem']),
    ('edit seconds',         lambda r: r['insert_seconds']),
]

def ci(xs, n=2000, seed=0):
    rng = np.random.default_rng(seed); xs = np.asarray(xs, float)
    bs = [rng.choice(xs, len(xs)).mean() for _ in range(n)]
    return xs.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

runs = []
for arg in sys.argv[1:]:
    name, path = arg.split('=', 1)
    d, nerr = load(path); runs.append((name, d, nerr))
common = set.intersection(*[set(d) for _, d, _ in runs])
print(f"common cases: {len(common)}   " + "  ".join(f"{n}: {len(d)} ok, {e} errors" for n, d, e in runs))
cases = sorted(common)
hdr = f"{'metric':28s}" + "".join(f"{n:>24s}" for n, _, _ in runs)
print(hdr)
for mname, f in METRICS:
    row = f"{mname:28s}"
    for n, d, _ in runs:
        m, lo, hi = ci([f(d[c]) for c in cases])
        row += f"{m:9.3f} [{lo:6.3f},{hi:6.3f}]" if mname != 'edit seconds' else f"{m:24.0f}"
    print(row)
if len(runs) > 1:
    print(f"\npaired differences vs {runs[0][0]} (mean [95% CI]):")
    base = runs[0][1]
    for n, d, _ in runs[1:]:
        for mname, f in METRICS[:3] + METRICS[5:11]:
            m, lo, hi = ci([f(d[c]) - f(base[c]) for c in cases])
            flag = '*' if lo > 0 or hi < 0 else ''
            print(f"  {n:16s} {mname:28s} {m:+.3f} [{lo:+.3f},{hi:+.3f}] {flag}")

# per relation (first metric family), eff_qa gain and leak
print("\nper relation: eff_qa gain / leak>0.5 rate")
rels = sorted({runs[0][1][c]['relation'] for c in cases})
print(f"{'relation':26s}" + "".join(f"{n:>20s}" for n, _, _ in runs))
for rel in rels:
    cs = [c for c in cases if runs[0][1][c]['relation'] == rel]
    row = f"{rel:26s}"
    for n, d, _ in runs:
        g = np.mean([METRICS[1][1](d[c]) for c in cs]); lk = np.mean([METRICS[6][1](d[c]) for c in cs])
        row += f"{g:+10.2f} /{lk:6.2f}  "
    print(row)
