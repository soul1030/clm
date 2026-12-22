"""GPT-2 と語彙を保存する。RDF タグを1個ずつの ID にするか、元の分割を使う。"""

import torch
from transformers import AddedToken, AutoTokenizer, GPT2LMHeadModel

from config_common import BASE_MODEL
from config_experiment import RDF_TAGS, ROOT

assert RDF_TAGS in ("single", "split")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)

# 02 の学習文での表記。タグ直前の空白は吸収し、直後の英文の空白は残す。
examples = ["<triples>", " </triples>", " <text>", " </text>"]
if RDF_TAGS == "single":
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

(ROOT / "base").mkdir(parents=True)
tokenizer.save_pretrained(ROOT / "base/tokenizer")
model.save_pretrained(ROOT / "base/model")

print("パラメータ数", model.num_parameters(), "語彙数", len(tokenizer))
for tag in [*examples, tokenizer.eos_token]:
    ids = tokenizer.encode(tag, add_special_tokens=False)
    print(repr(tag), ids, [tokenizer.decode([i]) for i in ids])
