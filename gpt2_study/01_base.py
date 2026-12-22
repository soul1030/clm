"""事前学習済み GPT-2 と語彙を保存し、タグが何個の ID になるか見る。"""
import argparse
from pathlib import Path

from transformers import AutoTokenizer, GPT2LMHeadModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--model", default="openai-community/gpt2")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = GPT2LMHeadModel.from_pretrained(args.model)
(args.root / "base").mkdir(parents=True)
tokenizer.save_pretrained(args.root / "base/tokenizer")
model.save_pretrained(args.root / "base/model")

print("パラメータ数", model.num_parameters(), "語彙数", len(tokenizer))
for tag in ["<triples>", " </triples>", " <text>", " </text>", tokenizer.eos_token]:
    ids = tokenizer.encode(tag, add_special_tokens=False)
    print(repr(tag), ids, [tokenizer.decode([i]) for i in ids])
