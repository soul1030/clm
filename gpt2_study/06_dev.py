"""全条件を同じ WebNLG dev の Multi 文で測り、開発用8問の出力と並べる。"""
import json
from statistics import mean

import torch
from peft import PeftModel
from transformers import GPT2LMHeadModel

from config_experiment import CHECKPOINT, CONDITION, RESULT_DIR, ROOT

answers = [json.loads(line) for line in (RESULT_DIR / "dev.jsonl").read_text().splitlines()]
device = "cuda" if torch.cuda.is_available() else "cpu"
weights = CHECKPOINT if CONDITION.startswith("cpt") else ROOT / "base/model"
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if CONDITION.startswith("lora"):
    model = PeftModel.from_pretrained(model, CHECKPOINT)
model.to(device).eval()

# モデル内部の causal LM loss は先頭を除く全予測位置で平均される。
nll = targets = 0
with torch.inference_mode(), (ROOT / "data/dev.jsonl").open(encoding="utf8") as f:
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
(RESULT_DIR / "dev_summary.json").write_text(json.dumps(summary, indent=2))
