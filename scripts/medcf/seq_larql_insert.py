"""Sequential LARQL COMPOSE inserts in ONE session (each insert sees the earlier ones), saving a
cumulative patch at every checkpoint. Streams LARQL output with timestamps to measure per-insert time.
Env: TRIGGER=qa|canon (default qa), LIMIT=n facts (pilot), CKPTS=10,25,50,85, VINDEX.
Resume: if checkpoint patches exist, the latest is re-applied and inserting continues after it
(note: LARQL's in-session cross-fact registry is not restored by APPLY PATCH)."""
import os, sys, re, json, time, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
import seq_common as S
C = S.C

TRIGGER = os.environ.get('TRIGGER', 'qa')
LIMIT = int(os.environ.get('LIMIT', len(S.ORDER)))
VINDEX = os.environ.get('VINDEX', 'gemma3-1b.vindex')
LARQL = './larql/target/release/larql'
ORDER = S.ORDER[:LIMIT]
CKPTS = sorted(set(S.ckpts_from_env(LIMIT) + [LIMIT]))
OUT = f"patches/seq_larql_{TRIGGER}" + ('' if LIMIT == len(S.ORDER) else f'_lim{LIMIT}')
os.makedirs(OUT, exist_ok=True)
LOG = f'{OUT}/insert_log.jsonl'

done = [k for k in CKPTS if os.path.exists(f'{OUT}/ckpt_{k:03d}.vlp')]
start = max(done) if done else 0
stmts = [f'USE "{VINDEX}"']
if start:
    stmts.append(f'APPLY PATCH "{OUT}/ckpt_{start:03d}.vlp"')
    print(f'resuming after checkpoint {start}', flush=True)
k_prev = start
for k in CKPTS:
    if k <= start: continue
    stmts.append(f'BEGIN PATCH "{OUT}/ckpt_{k:03d}.vlp"')
    for rank in range(k_prev, k):
        x = C.items[ORDER[rank]]
        rel = S.qa_template(x) if TRIGGER == 'qa' else S.rel_of(x)
        stmts.append(f'INSERT INTO EDGES (entity, relation, target) VALUES ("{x["subject"]}", "{rel}", "{x["target_new"]}") MODE COMPOSE')
    stmts.append('SAVE PATCH')
    k_prev = k
query = '; '.join(stmts) + ';'
env = dict(os.environ, LARQL_RELATION_IS_TEMPLATE='1' if TRIGGER == 'qa' else '0')
env.pop('LARQL_PROMPT_TEMPLATE', None)

print(f'{len(ORDER)} facts, checkpoints {CKPTS}, trigger={TRIGGER}', flush=True)
t_start = last = time.time(); n = start; pending = None
proc = subprocess.Popen([LARQL, 'lql', query], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
with open(LOG, 'a') as log:
    for line in proc.stdout:
        now = time.time()
        if line.startswith(('Supported:', 'Syntax:', 'Execution:')): continue
        if line.startswith('Inserted:'):
            pending = line.strip()
        if pending is not None:
            m = re.search(r' at L(\d+)(?:/F(\d+))?', line)
            if m:
                subj = pending[len('Inserted: '):].split(' —[')[0]
                rec = {'rank': n, 'i': ORDER[n], 'subject': subj, 'layer': int(m.group(1)),
                       'feature': int(m.group(2)) if m.group(2) else None, 'seconds': round(now - last, 1),
                       'elapsed': round(now - t_start)}
                log.write(json.dumps(rec) + '\n'); log.flush()
                print(f"[{n+1}/{len(ORDER)}] {subj[:30]:30s} L{rec['layer']}/F{rec['feature']} {rec['seconds']:.0f}s (elapsed {rec['elapsed']}s)", flush=True)
                n += 1; last = now; pending = None
                continue
        if re.search(r'error|Error|refused|Saved:', line):
            print(line.rstrip(), flush=True)
            if 'rror' in line or 'refused' in line:
                log.write(json.dumps({'rank': n, 'i': ORDER[n] if n < len(ORDER) else None, 'error': line.strip()[:400]}) + '\n'); log.flush()
proc.wait()
print(f'exit {proc.returncode}; {n - start} inserts in {time.time() - t_start:.0f}s', flush=True)
