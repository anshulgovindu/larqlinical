import json, sys, numpy as np
recs = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in recs if 'post' in r]
print(f"{len(recs)} cases, {len(ok)} ok, {len(recs)-len(ok)} errors")
print(f"{'relation':26s} {'L':>3s} {'sec':>5s} {'effQA':>11s} {'canon':>11s} {'gen':>11s} {'leak':>13s} {'loc':>5s}")
for r in recs:
    if 'post' not in r: print(f"{r['relation']:26s} ERROR {r.get('error','')[-120:]}"); continue
    a, b = r['pre'], r['post']
    print(f"{r['relation']:26s} {r['layer']:>3} {r['insert_seconds']:>5} "
          f"{a['eff_qa']['acc']:.2f}->{b['eff_qa']['acc']:.2f} {a['eff_canon']['acc']:.2f}->{b['eff_canon']['acc']:.2f} "
          f"{a['gen']['acc']:.2f}->{b['gen']['acc']:.2f} {a['leak_target_newp1']:.3f}->{b['leak_target_newp1']:.3f} "
          f"{np.mean(list(r['loc_agree'].values())):.2f}")
if ok:
    m = lambda f: np.mean([f(r) for r in ok])
    print('\nMEAN  effQA %.2f->%.2f  canon %.2f->%.2f  gen %.2f->%.2f  leak %.3f->%.3f' % (
        m(lambda r: r['pre']['eff_qa']['acc']), m(lambda r: r['post']['eff_qa']['acc']),
        m(lambda r: r['pre']['eff_canon']['acc']), m(lambda r: r['post']['eff_canon']['acc']),
        m(lambda r: r['pre']['gen']['acc']), m(lambda r: r['post']['gen']['acc']),
        m(lambda r: r['pre']['leak_target_newp1']), m(lambda r: r['post']['leak_target_newp1'])))
    for k in ['target', 'mapping', 'struc', 'tokenSem']:
        print(f'  locality {k:9s} agreement {m(lambda r: r["loc_agree"][k]):.2f}')
    print('  mean insert time %.0f s' % m(lambda r: r['insert_seconds']))
