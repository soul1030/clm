"""開発用8問か MMLU 4科目を選び、生成の前に Direct と Raw の入力を確認する。"""
import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("split", choices=["dev", "test"])
parser.add_argument("--cache", type=Path, default=Path("cache/gpt2_study"))
args = parser.parse_args()

shots = [
    ("In which city is the Colosseum located?", "Rome"),
    ("What city does Narita Airport serve?", "Tokyo"),
    ("What is the capital of France?", "Paris"),
    ("Mount Everest is located in which mountain range?", "Himalayas"),
]
prefix = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in shots)

old_questions = args.root / "data/questions.jsonl"
if args.split == "dev":
    examples = [
        "What do people normally board at a railway station?",
        "What part of a city is called its downtown area?",
        "Which room in a house is usually used to prepare meals?",
        "What does a bridge allow a traveler to cross?",
        "How many sides does a triangle have?",
        "What is the opposite of the word empty?",
        "What happens to a piece of ice when it gets warm?",
        "What is the next number in the sequence 2, 4, 6, 8?",
    ]
    questions = [dict(question_id=f"dev-{i}", index=i, question=q) for i, q in enumerate(examples)]
elif old_questions.exists():
    questions = [json.loads(line) for line in old_questions.read_text().splitlines()]
else:
    questions = []
    subjects = {"high_school_geography": "in", "global_facts": "in",
                "formal_logic": "out", "astronomy": "out"}
    args.cache.mkdir(parents=True, exist_ok=True)
    source = "https://huggingface.co/datasets/cais/mmlu/resolve/main"
    for subject, domain in subjects.items():
        path = args.cache / f"{subject}.parquet"
        if not path.exists():
            urlretrieve(f"{source}/{subject}/test-00000-of-00001.parquet", path)
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            questions.append(dict(
                question_id=f"{subject}-{i}", index=len(questions), domain=domain, subject=subject,
                question=row["question"].replace("\n", " ").strip(),
                reference=row["choices"][row["answer"]],
            ))

# 4択の選択肢と正答はモデルに与えない。正答は後の採点専用。
path = args.root / "steps" / f"{args.split}_prompts.jsonl"
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf8") as f:
    for row in questions:
        row["raw"] = row["question"]
        row["direct"] = prefix + f"Question: {row['question']}\nAnswer:"
        print(json.dumps(row, ensure_ascii=False), file=f)
print(path, len(questions), "問")
print(questions[0]["direct"])
