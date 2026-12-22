"""WikiText-2 test 上の PPL。重なる窓のうち、新しく予測する位置だけを採点する。"""
import json
import math
from urllib.request import urlretrieve

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoTokenizer, GPT2LMHeadModel

from config_common import CACHE_DIR, CONTEXT_LENGTH, PPL_STRIDE, WIKI_SOURCE
from config_experiment import CHECKPOINT, CONDITION, RESULT_DIR, ROOT

wiki = ROOT / "data/wiki.json"
if wiki.exists():
    ids = json.loads(wiki.read_text())
else:
    path = CACHE_DIR / "wiki2-test-0.parquet"
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{WIKI_SOURCE}/wikitext-2-raw-v1/test-00000-of-00001.parquet", path)
    text = "\n\n".join(pq.read_table(path)["text"].to_pylist())
    tok = AutoTokenizer.from_pretrained(ROOT / "base/tokenizer")
    ids = tok.encode(text, add_special_tokens=False, verbose=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
weights = CHECKPOINT if CONDITION.startswith("cpt") else ROOT / "base/model"
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if CONDITION.startswith("lora"):
    model = PeftModel.from_pretrained(model, CHECKPOINT)
model.to(device).eval()

nll = 0.0
first = 1  # 窓の中で最初に採点するトークンの、全文中のインデックス
with torch.inference_mode():
    for start in range(0, len(ids), PPL_STRIDE):
        end = min(start + CONTEXT_LENGTH, len(ids))
        x = torch.tensor([ids[start:end]], device=device)
        logits = model(x, use_cache=False).logits[0]
        offset = first - start
        nll += F.cross_entropy(logits[offset - 1:-1], x[0, offset:], reduction="sum").item()
        first = end
        if end == len(ids):
            break

targets = len(ids) - 1
result = dict(nll=nll, targets=targets, ppl=math.exp(nll / targets))
RESULT_DIR.mkdir(parents=True, exist_ok=True)
(RESULT_DIR / "ppl.json").write_text(json.dumps(result, indent=2))
print(CONDITION, result)
