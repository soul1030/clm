"""GPT-2 と語彙を保存する。RDF タグを1個ずつの ID にするか、元の分割を使う。"""
import argparse
from pathlib import Path

import torch
from transformers import AddedToken, AutoTokenizer, GPT2LMHeadModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--model", default="openai-community/gpt2")
parser.add_argument("--rdf-tags", choices=["single", "split"], default="single",
                    help="single はタグごとに1 ID（既定）、split は元の GPT-2 の分割")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = GPT2LMHeadModel.from_pretrained(args.model)

# 02 の学習文での表記。タグ直前の空白は吸収し、直後の英文の空白は残す。
examples = ["<triples>", " </triples>", " <text>", " </text>"]
if args.rdf_tags == "single":
    parts = {s.strip(): tokenizer.encode(s, add_special_tokens=False) for s in examples}
    tags = [AddedToken(tag, lstrip=True, normalized=False, special=True) for tag in parts]
    tokenizer.add_special_tokens({"additional_special_tokens": tags}, replace_additional_special_tokens=False)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    # 元の各タグを構成していた埋め込みの平均で初期化。GPT-2 は出力層と重みを共有する。
    ids = tokenizer.convert_tokens_to_ids(list(parts))
    model.config.rdf_tag_ids = ids  # 03 の LoRA でこの4行だけを追加学習する。
    weight = model.get_input_embeddings().weight
    with torch.no_grad():
        for token_id, pieces in zip(ids, parts.values()):
            weight[token_id].copy_(weight[pieces].mean(0))

(args.root / "base").mkdir(parents=True)
tokenizer.save_pretrained(args.root / "base/tokenizer")
model.save_pretrained(args.root / "base/model")

print("パラメータ数", model.num_parameters(), "語彙数", len(tokenizer))
for tag in [*examples, tokenizer.eos_token]:
    ids = tokenizer.encode(tag, add_special_tokens=False)
    print(repr(tag), ids, [tokenizer.decode([i]) for i in ids])
