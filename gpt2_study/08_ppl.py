"""WikiText-2 test 上の PPL。重なる窓のうち、新しく予測する位置だけを採点する。"""
import argparse
import json
import math
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoTokenizer, GPT2LMHeadModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("experiment", choices=["base", "cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi"])
parser.add_argument("--epoch", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--cache", type=Path, default=Path("cache/gpt2_study"))
args = parser.parse_args()

wiki = args.root / "data/wiki.json"
if wiki.exists():
    ids = json.loads(wiki.read_text())
else:
    path = args.cache / "wiki2-test-0.parquet"
    if not path.exists():
        args.cache.mkdir(parents=True, exist_ok=True)
        source = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main"
        urlretrieve(f"{source}/wikitext-2-raw-v1/test-00000-of-00001.parquet", path)
    text = "\n\n".join(pq.read_table(path)["text"].to_pylist())
    tok = AutoTokenizer.from_pretrained(args.root / "base/tokenizer")
    ids = tok.encode(text, add_special_tokens=False, verbose=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
base = args.root / "base/model"
checkpoint = args.root / "models" / args.experiment / f"seed_{args.seed}/checkpoints/epoch_{args.epoch}"
weights = checkpoint if args.experiment.startswith("cpt") else base
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if args.experiment.startswith("lora"):
    model = PeftModel.from_pretrained(model, checkpoint)
model.to(device).eval()

context, stride = 1024, 512
nll = 0.0
first = 1  # 窓の中で最初に採点するトークンの、全文中のインデックス
with torch.inference_mode():
    for start in range(0, len(ids), stride):
        end = min(start + context, len(ids))
        x = torch.tensor([ids[start:end]], device=device)
        logits = model(x, use_cache=False).logits[0]
        offset = first - start
        nll += F.cross_entropy(logits[offset - 1:-1], x[0, offset:], reduction="sum").item()
        first = end
        if end == len(ids):
            break

targets = len(ids) - 1
result = dict(nll=nll, targets=targets, ppl=math.exp(nll / targets))
out = args.root / "steps" / f"seed_{args.seed}/epoch_{args.epoch}" / args.experiment
out.mkdir(parents=True, exist_ok=True)
(out / "ppl.json").write_text(json.dumps(result, indent=2))
print(args.experiment, result)
