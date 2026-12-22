"""1モデル、1種類の入力から各ブロックの隠れ状態と最終位置の Attention を取り出す。"""
import json
import re

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer, GPT2LMHeadModel

from config_experiment import CHECKPOINT, CONDITION, PROBE, RESULT_DIR, ROOT

assert PROBE in ("qa_prompt", "gold_prefix", "rdf_probe")
tok = AutoTokenizer.from_pretrained(ROOT / "base/tokenizer")
device = "cuda" if torch.cuda.is_available() else "cpu"
weights = CHECKPOINT if CONDITION.startswith("cpt") else ROOT / "base/model"
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if CONDITION.startswith("lora"):
    model = PeftModel.from_pretrained(model, CHECKPOINT)
model.to(device).eval()
out = RESULT_DIR / PROBE
out.mkdir(parents=True, exist_ok=True)
rdf = PROBE == "rdf_probe"
source = ROOT / ("data/dev.jsonl" if rdf else "steps/test_prompts.jsonl")


def encode(row):
    # 文字位置を決めてから全文を一度に符号化する。空白も分割に影響する。
    if rdf:
        text = row["text"]["rdf_multi"].rsplit(" <text> ", 1)[0] + " <text>"
    else:
        text = row["direct"]
        end = len(text) - len("\nAnswer:")
        start = end - len(row["question"])
        if PROBE == "gold_prefix":
            text += " " + row["reference"][:max(1, len(row["reference"]) // 2)]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    # RDF は <text> の最終 ID（single ではタグ全体）から自分自身への Attention を除く。
    keys = list(range(len(ids) - 1 if rdf else len(ids)))
    tags, facts, question = [], [], []
    if rdf:
        spans = [m.span() for m in re.finditer(r"</?(triples|text)>", text)]
        start, end = len("<triples> "), text.rindex(" </triples>")
    for i in keys:
        a, b = enc["offset_mapping"][i]
        if rdf and any(a < stop and b > begin for begin, stop in spans):
            tags.append(i)
        elif a < end and b > start:
            if rdf:
                facts.append(i)
            else:
                question.append(i)
    return dict(id=row["entry_id"] if rdf else row["question_id"], text=text, ids=ids,
                domain=row.get("domain", "dev"), keys=keys, tags=tags, facts=facts, question=question)


# ブロックの出力を直接取得。最終層も最後の LayerNorm を通す前の値に揃える。
def capture(block, inputs, output):
    states = output[0][0]  # [トークン数, 隠れ次元]
    last.append(states[-1].float().cpu())
    if row["question"]:
        means.append(states[row["question"]].float().mean(0).cpu())


for block in model.transformer.h:
    block.register_forward_hook(capture)

rows = [encode(json.loads(line)) for line in source.read_text().splitlines()]
hidden, question_means = [], []
with torch.inference_mode():
    for i, row in enumerate(rows):
        last, means = [], []
        x = torch.tensor([row["ids"]], device=device)
        result = model(x, output_attentions=True, use_cache=False)
        hidden.append(torch.stack(last).numpy())
        if means:
            question_means.append(torch.stack(means).numpy())
        # [層, ヘッド, key]。入力ごとに長さが異なるので1問1ファイル。
        attn = torch.stack([a[0, :, -1, row["keys"]] for a in result.attentions])
        attn = attn / attn.sum(-1, keepdim=True)
        np.save(out / f"{i}.npy", attn.cpu().numpy())

np.savez(out / "hidden.npz", hidden=hidden, question_mean=question_means)
(out / "inputs.json").write_text(json.dumps(rows, ensure_ascii=False))
print(out, "隠れ状態 [入力, 層, 次元]", np.shape(hidden))
print(rows[0]["text"], "最終トークン", repr(tok.decode(rows[0]["ids"][-1:])))
