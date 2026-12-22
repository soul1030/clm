"""全条件を同じ WebNLG dev の Multi 文で測り、開発用8問の出力と並べる。"""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel
from transformers import GPT2LMHeadModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("experiment", choices=["base", "cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi"])
parser.add_argument("--epoch", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

out = args.root / "steps" / f"seed_{args.seed}/epoch_{args.epoch}" / args.experiment
answers = [json.loads(line) for line in (out / "dev.jsonl").read_text().splitlines()]
device = "cuda" if torch.cuda.is_available() else "cpu"
base = args.root / "base/model"
checkpoint = args.root / "models" / args.experiment / f"seed_{args.seed}/checkpoints/epoch_{args.epoch}"
weights = checkpoint if args.experiment.startswith("cpt") else base
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if args.experiment.startswith("lora"):
    model = PeftModel.from_pretrained(model, checkpoint)
model.to(device).eval()

# モデル内部の causal LM loss は先頭を除く全予測位置で平均される。
nll = targets = 0
with torch.inference_mode(), (args.root / "data/dev.jsonl").open(encoding="utf8") as f:
    for count, line in enumerate(f, 1):
        ids = json.loads(line)["ids"]["multi"]
        x = torch.tensor([ids], device=device)
        loss = model(x, labels=x, use_cache=False).loss
        nll += loss.item() * (len(ids) - 1)
        targets += len(ids) - 1


def repetition(ids):
    pairs = list(zip(ids, ids[1:]))
    return 1 - len(set(pairs)) / len(pairs) if pairs else 0.0


summary = dict(entries=count, webnlg_dev_multi_nll=nll / targets)
for mode in ["direct", "raw"]:
    rows = [r for r in answers if r["mode"] == mode]
    summary[mode] = dict(
        length_tokens=mean(len(r["token_ids"]) for r in rows),
        repeat_tokens=mean(repetition(r["token_ids"]) for r in rows),
        empty_rate=mean(not r["text"].strip() for r in rows),
        limit_rate=mean(r["finish"] == "limit" for r in rows),
        eos_rate=mean(r["finish"] == "eos" for r in rows),
    )
print(summary)
(out / "dev_summary.json").write_text(json.dumps(summary, indent=2))
