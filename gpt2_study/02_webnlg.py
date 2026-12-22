"""WebNLG の同じエントリから Multi と RDF Multi を作り、両方の ID を保存する。"""
import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq
from transformers import AutoTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--cache", type=Path, default=Path("cache/gpt2_study"))
args = parser.parse_args()

tok = AutoTokenizer.from_pretrained(args.root / "base/tokenizer")
data = args.root / "data"
data.mkdir(exist_ok=True)
args.cache.mkdir(parents=True, exist_ok=True)
categories = {"airport", "city", "building", "monument"}
source = "https://huggingface.co/datasets/webnlg-challenge/web_nlg/resolve/refs%2Fconvert%2Fparquet"
train_graphs = set()

for split in ["train", "dev"]:
    path = args.cache / f"web-{split}.parquet"
    if not path.exists():
        urlretrieve(f"{source}/webnlg_challenge_2017/{split}/0000.parquet", path)

    rows = []
    for i, entry in enumerate(pq.read_table(path).to_pylist()):
        if entry["category"].strip().lower() not in categories:
            continue
        triples = []
        for group in entry["modified_triple_sets"]["mtriple_set"]:
            for line in group:
                triple = [part.strip() for part in line.split("|")]
                if len(triple) == 3 and all(triple):
                    triples.append(triple)
        texts = [s.strip() for s in entry["lex"]["text"] if s and s.strip()]
        if not triples or not texts:
            continue

        # 比較用の正規化で、train にあるグラフだけを dev から除く。
        clean = [[s.strip('"').replace("_", " ") for s in t] for t in triples]
        key = tuple(sorted(tuple(" ".join(s.split()).casefold() for s in t) for t in clean))
        if split == "train":
            train_graphs.add(key)
        elif key in train_graphs:
            continue

        # ここを変えると、同じ知識をどんな文字列で学ばせるか試せる。
        graph = " ; ".join(" | ".join(t) for t in clean)
        multi = " ".join(texts)
        rdf_multi = f"<triples> {graph} </triples> <text> {multi} </text>"
        text = {"multi": multi, "rdf_multi": rdf_multi}
        ids = {}
        for name, value in text.items():
            ids[name] = tok.encode(value, add_special_tokens=False) + [tok.eos_token_id]
        if max(len(seq) for seq in ids.values()) > 1024:
            continue
        rows.append(dict(entry_id=f"{split}-{i}", triples=triples, references=texts,
                         text=text, ids=ids))

    with (data / f"{split}.jsonl").open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)

    print(split, len(rows), "件")
    for name in ["multi", "rdf_multi"]:
        targets = sum(len(row["ids"][name]) - 1 for row in rows)
        print(name, targets, "予測位置。先頭の例", tok.decode(rows[0]["ids"][name]))
