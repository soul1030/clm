"""1モデルの回答を生成する。プロンプト、回答、終了理由を1行ずつ残す。"""
import json

import torch
from peft import PeftModel
from transformers import AutoTokenizer, GPT2LMHeadModel

from config_experiment import (
    CHECKPOINT, CONDITION, DIRECT_MAX_TOKENS, DIRECT_TEMPERATURE, RAW_MAX_TOKENS,
    RAW_TEMPERATURE, RESULT_DIR, ROOT, SEED, SPLIT, TOP_K, TOP_P,
)

assert SPLIT in ("dev", "test")
tok = AutoTokenizer.from_pretrained(ROOT / "base/tokenizer")
device = "cuda" if torch.cuda.is_available() else "cpu"
weights = CHECKPOINT if CONDITION.startswith("cpt") else ROOT / "base/model"
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if CONDITION.startswith("lora"):
    model = PeftModel.from_pretrained(model, CHECKPOINT)
model.to(device).eval()

prompts = ROOT / "steps" / f"{SPLIT}_prompts.jsonl"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
path = RESULT_DIR / f"{SPLIT}.jsonl"
modes = [("direct", DIRECT_MAX_TOKENS, DIRECT_TEMPERATURE), ("raw", RAW_MAX_TOKENS, RAW_TEMPERATURE)]
with prompts.open(encoding="utf8") as source, path.open("w", encoding="utf8") as f, torch.inference_mode():
    for line in source:
        q = json.loads(line)
        for mode, limit, temperature in modes:
            seed = SEED + 2 * q["index"] + int(mode == "direct")
            torch.manual_seed(seed)
            x = tok.encode(q[mode], add_special_tokens=False, return_tensors="pt").to(device)
            y = model.generate(
                x, attention_mask=torch.ones_like(x), do_sample=True, max_new_tokens=limit,
                temperature=temperature, top_k=TOP_K, top_p=TOP_P,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
            )
            # 生成部分だけを取り出し、末尾の EOS は長さに含めない。
            new = y[0, x.size(1):].tolist()
            finish = "eos" if new[-1] == tok.eos_token_id else "limit"
            if finish == "eos":
                new.pop()
            row = dict(question_id=q["question_id"], question=q["question"],
                       subject=q.get("subject"), domain=q.get("domain"), reference=q.get("reference"),
                       experiment=CONDITION, mode=mode, prompt=q[mode], seed=seed,
                       text=tok.decode(new, clean_up_tokenization_spaces=False), token_ids=new, finish=finish)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            if SPLIT == "dev" or q["index"] % 50 == 0:
                print(row["question_id"], mode, repr(row["text"]), finish, flush=True)
print(path)
