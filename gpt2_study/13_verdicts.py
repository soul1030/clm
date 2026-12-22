"""判定原文を読み、BA の左右を戻す。両順序で一致した勝敗と判定不能を分ける。"""
import argparse
import json
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("responses", type=Path)
args = parser.parse_args()

axes = ["factuality", "concision", "naturalness"]
swap = {"A": "B", "B": "A"}


def valid(r):
    if not isinstance(r, dict) or set(r) != {"valid", *axes, "overall", "reason"}:
        return False
    if not isinstance(r["reason"], str) or not r["reason"].strip():
        return False
    if r["valid"] is False:
        return r["overall"] == "invalid_question" and all(r[k] is None for k in axes)
    return (r["valid"] is True and r["overall"] in ("A", "B", "tie", "both_bad")
            and all(r[k] in ("A", "B", "tie") for k in axes))


pairs = {}
with args.responses.open(encoding="utf8") as f:
    for line in f:
        row = json.loads(line)
        pairs.setdefault(row["question_id"], {})[row["order"]] = json.loads(row["raw"])

counts = Counter()
with args.responses.with_suffix(".verdicts.jsonl").open("w") as f:
    for qid, pair in pairs.items():
        ab, ba = pair.get("AB"), pair.get("BA")
        result = dict(question_id=qid)
        if not valid(ab) or not valid(ba):
            result["overall"] = "error"
        else:
            for k in axes + ["overall"]:
                reversed_label = swap.get(ba[k], ba[k])
                result[k] = ab[k] if ab[k] == reversed_label else "inconsistent"
        counts[result["overall"]] += 1
        print(json.dumps(result), file=f)

accepted = counts["A"] + counts["B"] + counts["tie"]
summary = dict(n=len(pairs), counts=counts, accepted=accepted,
               win_rate=counts["A"] / accepted if accepted else None)
print(summary)
args.responses.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
