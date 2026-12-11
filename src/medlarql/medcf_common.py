"""Shared MedCF item selection and evaluation (efficacy, generalization, locality, leak)."""
import json, collections, random, torch, numpy as np
from transformers import AutoTokenizer
import os
N_PER = int(os.environ.get('N_PER', 1))
# MedCF question template -> relation phrase for LARQL's canonical "The {rel} of {S} is"
REL = {
 'Which drug is involved in a drug-drug interaction with {S}?': 'interacting drug',
 'What disease does {S} treat?': 'indication',
 'What disease is {S} used as a treatment or therapy, including investigatory purposes?': 'therapeutic indication',
 'What disease does {S} inhibit cell growth, especially in cases of cancers?': 'anticancer target disease',
 'What disease is associated with the side effect or adverse event caused by {S}?': 'adverse effect',
 'What disease does {S} alleviate or reduce?': 'alleviated disease',
 'What disease is associated with the biomarkers of disease progression that {S} targets?': 'biomarker disease',
 'What disease does {S} prevent or suppress?': 'prevented disease',
 'What disease is {S} implicated in its role in disease pathogenesis?': 'pathogenic disease',
 'What drug does {S} resemble?': 'most similar drug',
 'What disease is {S} used to treat?': 'primary indication',
 'Which disease does {S} resemble?': 'most similar disease',
 'What disease is {S} used for palliation?': 'palliative indication',
 'Which pharmaceutical Class does {S} belong to?': 'drug class',
 'What side effect is caused by {S}?': 'side effect',
 'What symptom does {S} present?': 'presenting symptom',
 'In which anatomical structure is the {S} located?': 'anatomical location',
}
data = json.load(open('data/MedLaSA/MedCF/test.json'))
random.seed(0)
by_t = collections.defaultdict(list)
for x in data:
    t = x['prompt'].replace(x['subject'], '{S}')
    if t in REL and '"' not in x['subject'] + x['target_new']: by_t[t].append(x)
items = [x for t in REL for x in random.sample(by_t[t], min(N_PER, len(by_t[t])))]

tok = AutoTokenizer.from_pretrained('gemma-3-1b-it')
qa = lambda q: f'Q: {q}\nA:'

def tf(model, prompt, target):
    """teacher-forced: token accuracy, mean logprob, P(first token), argmax ids over target positions"""
    p = tok(prompt, return_tensors='pt').input_ids
    t = tok(' ' + target, add_special_tokens=False, return_tensors='pt').input_ids
    ids = torch.cat([p, t], 1)
    with torch.no_grad():
        lp = torch.log_softmax(model(ids).logits[0, p.shape[1]-1:-1].float(), -1)
    tgt = t[0]
    am = lp.argmax(-1)
    return {'acc': (am == tgt).float().mean().item(), 'logp': lp[range(len(tgt)), tgt].mean().item(),
            'p1': lp[0, tgt[0]].exp().item()}, am.tolist()

LOC = ['target', 'mapping', 'struc', 'tokenSem']
def evaluate(model, x, rel):
    r = {}
    r['eff_qa'], _ = tf(model, qa(x['prompt']), x['target_new'])
    r['eff_canon'], _ = tf(model, f"The {rel} of {x['subject']} is", x['target_new'])
    r['gen'], _ = tf(model, qa(x['rephrase_prompt']), x['target_new'])
    for k in LOC:
        r[f'loc_{k}'], r[f'loc_{k}_argmax'] = tf(model, qa(x[f'locality_{k}_prompt']), x[f'locality_{k}_ground_truth'])
    # leak: does target_new show up for the same-relation, different-subject prompt?
    r['leak_target_newp1'] = tf(model, qa(x['locality_target_prompt']), x['target_new'])[0]['p1']
    return r

