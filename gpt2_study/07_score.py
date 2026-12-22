"""保存済みの test.jsonl を採点する。再生成せずに長さペナルティを変えられる。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import bert_score
from bert_score import BERTScorer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path, help="1条件の test.jsonl があるフォルダ")
parser.add_argument("--tau", type=int, default=3)
parser.add_argument("--gamma", type=float, default=0.05)
args = parser.parse_args()


def repetition(tokens):
    pairs = list(zip(tokens, tokens[1:]))
    return 1 - len(set(pairs)) / len(pairs) if pairs else 0.0


answers = [json.loads(line) for line in (args.folder / "test.jsonl").read_text().splitlines()]
# 空回答の BERTScore は補正前後とも 0。空回答率にも残す。
nonempty = [r for r in answers if r["text"].strip()]
baseline = Path(bert_score.__file__).parent / "rescale_baseline/en/roberta-large.tsv"
with baseline.open() as f:
    b = next(float(r["F"]) for r in csv.DictReader(f) if int(r["LAYER"]) == 17)
if nonempty:
    scorer = BERTScorer(model_type="roberta-large", num_layers=17, lang="en")
    _, _, f1 = scorer.score([r["text"] for r in nonempty],
                            [r["reference"] for r in nonempty], batch_size=8)
    for row, value in zip(nonempty, f1.tolist()):
        row["f1"] = value

# 1問1行。Direct と Raw の指標を横に並べる。
scores = {}
for r in answers:
    qid, mode = r["question_id"], r["mode"]
    score = scores.setdefault(qid, dict(question_id=qid, subject=r["subject"], domain=r["domain"]))
    ids, words = r["token_ids"], r["text"].lower().split()
    f1 = r.get("f1", 0.0)
    score[f"{mode}_bert_f1"] = f1
    score[f"{mode}_bert_f1_rescaled"] = (f1 - b) / (1 - b) if words else 0.0
    score[f"{mode}_length_tokens"] = len(ids)
    score[f"{mode}_length_words"] = len(words)
    score[f"{mode}_repeat_tokens"] = repetition(ids)
    score[f"{mode}_repeat_words"] = repetition(words)
    score[f"{mode}_empty_rate"] = int(not words)
    score[f"{mode}_eos_rate"] = int(r["finish"] == "eos")
    score[f"{mode}_limit_rate"] = int(r["finish"] == "limit")
    if mode == "direct":
        score["direct_qa"] = f1 * math.exp(-args.gamma * max(0, len(ids) - args.tau))

with (args.folder / "scores.jsonl").open("w") as f:
    for row in scores.values():
        print(json.dumps(row), file=f)
print("設問数", len(scores), "Direct QA", mean(r["direct_qa"] for r in scores.values()))
