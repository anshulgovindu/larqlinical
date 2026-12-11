"""k=0 reference: unedited model's general capability + base cache. Usage: python scripts/medcf/seq_baseline.py <out.jsonl>"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'medlarql'))
from transformers import AutoModelForCausalLM
import seq_common as S
model = AutoModelForCausalLM.from_pretrained('gemma-3-1b-it', dtype=torch.float32).eval()
base = S.BaseCache(model, 'results/seq_base_cache.json')
S.evaluate_checkpoint(model, base, [], 0, 'base', sys.argv[1])
