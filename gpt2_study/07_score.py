"""保存済みの test.jsonl を採点する。再生成せずに長さペナルティを変えられる。"""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import bert_score
from bert_score import BERTScorer

from config_common import BERT_BATCH_SIZE, BERT_LAYER, BERT_MODEL
from config_experiment import GAMMA, RESULT_DIR, TAU


def repetition(tokens):
    pairs = list(zip(tokens, tokens[1:]))
    return 1 - len(set(pairs)) / len(pairs) if pairs else 0.0


answers = [json.loads(line) for line in (RESULT_DIR / "test.jsonl").read_text().splitlines()]
# 空回答の BERTScore は補正前後とも 0。空回答率にも残す。
nonempty = [r for r in answers if r["text"].strip()]
baseline = Path(bert_score.__file__).parent / "rescale_baseline/en" / f"{BERT_MODEL}.tsv"
with baseline.open() as f:
    b = next(float(r["F"]) for r in csv.DictReader(f) if int(r["LAYER"]) == BERT_LAYER)
if nonempty:
    scorer = BERTScorer(model_type=BERT_MODEL, num_layers=BERT_LAYER, lang="en")
    _, _, f1 = scorer.score([r["text"] for r in nonempty],
                            [r["reference"] for r in nonempty], batch_size=BERT_BATCH_SIZE)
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
        score["direct_qa"] = f1 * math.exp(-GAMMA * max(0, len(ids) - TAU))

with (RESULT_DIR / "scores.jsonl").open("w") as f:
    for row in scores.values():
        print(json.dumps(row), file=f)
print("設問数", len(scores), "Direct QA", mean(r["direct_qa"] for r in scores.values()))
