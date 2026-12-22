"""1モデルの回答を生成する。プロンプト、回答、終了理由を1行ずつ残す。"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, GPT2LMHeadModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("experiment", choices=["base", "cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi"])
parser.add_argument("--epoch", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("split", choices=["dev", "test"])
args = parser.parse_args()

tok = AutoTokenizer.from_pretrained(args.root / "base/tokenizer")
device = "cuda" if torch.cuda.is_available() else "cpu"
base = args.root / "base/model"
checkpoint = args.root / "models" / args.experiment / f"seed_{args.seed}/checkpoints/epoch_{args.epoch}"
weights = checkpoint if args.experiment.startswith("cpt") else base
model = GPT2LMHeadModel.from_pretrained(weights, attn_implementation="eager")
if args.experiment.startswith("lora"):
    model = PeftModel.from_pretrained(model, checkpoint)
model.to(device).eval()

prompts = args.root / "steps" / f"{args.split}_prompts.jsonl"
out = args.root / "steps" / f"seed_{args.seed}/epoch_{args.epoch}" / args.experiment
out.mkdir(parents=True, exist_ok=True)
path = out / f"{args.split}.jsonl"
with prompts.open(encoding="utf8") as source, path.open("w", encoding="utf8") as f, torch.inference_mode():
    for line in source:
        q = json.loads(line)
        for mode, limit, temperature in [("direct", 15, 0.2), ("raw", 30, 0.8)]:
            seed = args.seed + 2 * q["index"] + int(mode == "direct")
            torch.manual_seed(seed)
            x = tok.encode(q[mode], add_special_tokens=False, return_tensors="pt").to(device)
            y = model.generate(
                x, attention_mask=torch.ones_like(x), do_sample=True, max_new_tokens=limit,
                temperature=temperature, top_k=50, top_p=0.9,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
            )
            # 生成部分だけを取り出し、末尾の EOS は長さに含めない。
            new = y[0, x.size(1):].tolist()
            finish = "eos" if new[-1] == tok.eos_token_id else "limit"
            if finish == "eos":
                new.pop()
            row = dict(question_id=q["question_id"], question=q["question"],
                       subject=q.get("subject"), domain=q.get("domain"), reference=q.get("reference"),
                       experiment=args.experiment, mode=mode, prompt=q[mode], seed=seed,
                       text=tok.decode(new, clean_up_tokenization_spaces=False), token_ids=new, finish=finish)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            if args.split == "dev" or q["index"] % 50 == 0:
                print(row["question_id"], mode, repr(row["text"]), finish, flush=True)
print(path)
