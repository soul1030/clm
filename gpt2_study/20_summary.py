"""07 の採点結果から、条件・ドメイン別に Direct と Raw の平均を表示する。"""
import json
import sys
from pathlib import Path
from statistics import mean

from config_common import CONDITIONS
from config_experiment import EPOCH_DIR

SCORE_DIR = EPOCH_DIR        # 別の保存先を使う例は "/glm/results"
SCORE_FILE = "scores.jsonl"  # 各条件のフォルダ内にあるファイル名

# 表の列名と 07 で保存したキー。D は Direct、R は Raw。
METRICS = {
    "D.BERT": "direct_bert_f1_rescaled",
    "D.QA": "direct_qa",
    "D.rep": "direct_repeat_tokens",
    "D.EOS": "direct_eos_rate",
    "R.BERT": "raw_bert_f1_rescaled",
    "R.rep": "raw_repeat_tokens",
    "R.EOS": "raw_eos_rate",
}

missing = []
print(f"{'condition':<15} {'domain':<6} {'n':>4}", *(f"{label:>7}" for label in METRICS))
for condition in CONDITIONS:
    path = Path(SCORE_DIR) / condition / SCORE_FILE
    scores = []
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            scores = [json.loads(line) for line in f if line.strip()]
    if not scores:
        missing.append(condition)
        continue

    # in と out で設問数が異なるので、all は全設問を直接平均する。
    for domain in ("all", "in", "out"):
        rows = scores if domain == "all" else [r for r in scores if r.get("domain") == domain]
        if not rows:
            continue
        values = [mean(row[key] for row in rows) for key in METRICS.values()]
        print(f"{condition:<15} {domain:<6} {len(rows):4}", *(f"{v:7.4f}" for v in values))

if missing:
    print(f"{SCORE_DIR} で {SCORE_FILE} が未作成または空の条件", ", ".join(missing), file=sys.stderr)
