"""DDXPlus (Fansi Tchango et al., NeurIPS 2022), English release, as text vignettes.

Data lives in data/ddxplus/ (release_evidences.json, release_conditions.json, test/validate CSVs).
`python src/medlarql/ddx_data.py download` fetches it from the Hugging Face mirror aai530-group6/ddxplus.

Vignette = the patient's positive evidences rendered from the dataset's own English questions/answers:
    Patient: 45-year-old male.
    Chief complaint: <initial evidence question>
    Symptoms:
    - <question> <answer>
    History and risk factors:
    - <question> <answer>
    Question: What is the most likely diagnosis?
    Answer:
The model is scored on " <condition name>" continuations over all 49 conditions (ddx_eval.py)."""
import os, sys, json, ast, glob, random, collections, zipfile, io
import pandas as pd

DATA = os.environ.get('DDX_DATA', 'data/ddxplus')
QUESTION = 'Question: What is the most likely diagnosis?\nAnswer:'


def download():
    from huggingface_hub import HfApi, hf_hub_download
    os.makedirs(DATA, exist_ok=True)
    repo = 'aai530-group6/ddxplus'
    files = HfApi().list_repo_files(repo, repo_type='dataset')
    print('repo files:', files)
    want = [f for f in files if f.endswith('.json') and 'release_' in f] + \
           [f for f in files if ('test' in f or 'validate' in f) and f.split('.')[-1] in ('csv', 'zip', 'parquet')]
    for f in want:
        p = hf_hub_download(repo, f, repo_type='dataset', local_dir=DATA)
        print('got', f, os.path.getsize(p))


# ---------------- loading ----------------
_EV = _COND = None

def evidences():
    global _EV
    if _EV is None:
        _EV = json.load(open(_find('release_evidences.json')))
    return _EV

def conditions():
    """{english name: record}. Patient PATHOLOGY values are mapped through name_of()."""
    global _COND
    if _COND is None:
        raw = json.load(open(_find('release_conditions.json')))
        _COND = {}
        for k, c in raw.items():
            _COND[c.get('cond-name-eng') or c.get('condition_name') or k] = c
    return _COND

def name_of(pathology):
    """Map any spelling of a condition (key, condition_name, French or English) to its English name."""
    if not hasattr(name_of, 'lut'):
        lut = {}
        raw = json.load(open(_find('release_conditions.json')))
        for k, c in raw.items():
            en = c.get('cond-name-eng') or c.get('condition_name') or k
            for v in (k, c.get('condition_name'), c.get('cond-name-fr'), c.get('cond-name-eng')):
                if v: lut[v] = en
        name_of.lut = lut
    return name_of.lut.get(pathology, pathology)

def condition_names():
    return sorted(conditions())

def _find(name):
    hits = glob.glob(f'{DATA}/**/{name}', recursive=True)
    if not hits: raise FileNotFoundError(f'{name} not found under {DATA}; run `python src/medlarql/ddx_data.py download`')
    return hits[0]

def load_split(split):
    """split in {'test', 'validate'}; returns a DataFrame with parsed EVIDENCES / DIFFERENTIAL_DIAGNOSIS."""
    cache = f'{DATA}/{split}.pkl'
    if os.path.exists(cache): return pd.read_pickle(cache)
    cands = [f for f in glob.glob(f'{DATA}/**/*', recursive=True) if split in os.path.basename(f) and f.split('.')[-1] in ('csv', 'zip', 'parquet')]
    if not cands: raise FileNotFoundError(f'no {split} file under {DATA}')
    f = sorted(cands)[0]
    if f.endswith('.parquet'): df = pd.read_parquet(f)
    elif f.endswith('.zip'):
        with zipfile.ZipFile(f) as z:
            inner = [n for n in z.namelist() if n.endswith('.csv')][0]
            df = pd.read_csv(io.BytesIO(z.read(inner)))
    else: df = pd.read_csv(f)
    df['EVIDENCES'] = df['EVIDENCES'].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else list(s))
    df['DIFFERENTIAL_DIAGNOSIS'] = df['DIFFERENTIAL_DIAGNOSIS'].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else list(s))
    df['PATHOLOGY'] = df['PATHOLOGY'].map(name_of)
    df['DIFFERENTIAL_DIAGNOSIS'] = df['DIFFERENTIAL_DIAGNOSIS'].apply(lambda d: [[name_of(n), float(p)] for n, p in d])
    df.to_pickle(cache)
    return df


# ---------------- rendering ----------------
def _split_ev(tok):
    return tok.split('_@_') if '_@_' in tok else (tok, None)

def _clean(s):
    return ' '.join(str(s).replace('"', "'").split())

_YN = {'N': 'No', 'Y': 'Yes'}

def _value_text(ev, v):
    vm = ev.get('value_meaning') or {}
    if v in vm:
        m = vm[v]
        t = _clean(m.get('en') or m.get('fr') or v) if isinstance(m, dict) else _clean(m)
    else:
        t = _clean(v)
    return _YN.get(t, t)          # DDXPlus codes 'no travel' etc. as a bare 'N'

def question(name):
    ev = evidences()[name]
    return _clean(ev.get('question_en') or ev.get('question_fr') or name)

def render(age, sex, evidence_tokens, initial):
    """Text vignette (without the question). Deterministic: evidences in dataset-file order."""
    E = evidences()
    vals = collections.OrderedDict()
    for tok in evidence_tokens:
        n, v = _split_ev(tok)
        if n not in E: continue
        vals.setdefault(n, [])
        if v is not None: vals[n].append(v)
    sym, ant = [], []
    for n, vs in vals.items():
        if n == initial and not vs: continue
        ev = E[n]
        ans = 'Yes' if not vs else ', '.join(_value_text(ev, v) for v in vs)
        line = f'- {question(n)} {ans}'
        (ant if ev.get('is_antecedent') else sym).append(line)
    sexw = {'M': 'male', 'F': 'female'}.get(str(sex), str(sex))
    parts = [f'Patient: {int(age)}-year-old {sexw}.', f'Chief complaint: {question(initial)}' if initial in E else '']
    if sym: parts += ['Symptoms:'] + sym
    if ant: parts += ['History and risk factors:'] + ant
    return '\n'.join(p for p in parts if p)

def prompt_of(vignette):
    return f'{vignette}\n{QUESTION}'

def patient_prompt(row):
    return prompt_of(render(row['AGE'], row['SEX'], row['EVIDENCES'], row['INITIAL_EVIDENCE']))


# ---------------- splits ----------------
def validate_halves(seed=7):
    """Split the validate patients in two fixed halves: 'proto' (prototype edit cases are built from it) and
    'dev' (all tuning is scored on it). The test split is only used for final numbers."""
    v = load_split('validate')
    perm = random.Random(seed).sample(list(v.index), len(v))
    h = len(perm) // 2
    return v.loc[sorted(perm[:h])], v.loc[sorted(perm[h:])]

def eval_split(name):
    """'test' or 'dev' (validate half B) as a DataFrame indexed by patient id."""
    if name == 'test': return load_split('test')
    if name == 'dev': return validate_halves()[1]
    raise ValueError(name)


# ---------------- sampling ----------------
def stratified(df, n_per, seed=0, conds=None):
    """n_per patients per condition (fewer if a condition is rarer), deterministic. Adds column 'pid' = original row index."""
    rng = random.Random(seed)
    out = []
    for c in (conds or condition_names()):
        idx = list(df.index[df['PATHOLOGY'] == c])
        rng.shuffle(idx)
        out += idx[:n_per]
    s = df.loc[out].copy(); s['pid'] = s.index
    return s


if __name__ == '__main__':
    if sys.argv[1:] == ['download']:
        download()
        for sp in ('test', 'validate'):
            d = load_split(sp); print(sp, len(d), 'patients', d['PATHOLOGY'].nunique(), 'conditions')
        print('conditions:', len(condition_names()))
        t = load_split('test'); r = t.iloc[0]
        print('--- example ---'); print(patient_prompt(r), ' ->', r['PATHOLOGY'])
