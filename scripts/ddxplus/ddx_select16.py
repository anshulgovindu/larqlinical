"""Pick the 16 tuning conditions: the 8 pilot ones + the 4 best-diagnosed and 4 middling ones on the dev baseline
(calibrated). Same rule as ddx_sweep1.py. Usage: python scripts/ddxplus/ddx_select16.py <specs.json> <dev_baseline.jsonl>"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import ddx_eval as E
SPECS, BASE = sys.argv[1:3]
PILOT = ['SLE', 'PSVT', 'Influenza', 'URTI', 'Ebola', 'Larygospasm', 'Tuberculosis', 'Chagas']
cpath = 'results/ddx2/conds16.json'
if not os.path.exists(cpath):
    specs = json.load(open(SPECS))
    s = json.load(open(BASE.replace('.jsonl', '_summary.json')))[E.PRIMARY]['per_condition']
    rest = [c for c in s if c not in PILOT and c in specs]
    best = sorted(rest, key=lambda c: -s[c]['top1'])[:4]
    mid = [c for c in rest if c not in best and 0 < s[c]['top1']]
    mid = sorted(mid, key=lambda c: abs(s[c]['top1'] - np.median([s[x]['top1'] for x in mid])))[:4]
    json.dump({'pilot': [c for c in PILOT if c in specs], 'best': best, 'middle': mid}, open(cpath, 'w'), indent=1)
print(open(cpath).read())
