"""判定原文を読み、BA の左右を戻す。両順序で一致した勝敗と判定不能を分ける。"""
import json
from collections import Counter

from config_experiment import JUDGE_FILE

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


def parse_answer(raw):
    # 原文が途中で切れていても、判定を推測して補完しない。
    try:
        answer = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, dict(error=type(exc).__name__, detail=str(exc))
    if not valid(answer):
        return None, dict(error="schema")
    return answer, None


pairs, errors = {}, []
with JUDGE_FILE.open(encoding="utf8") as f:
    for number, line in enumerate(f, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            # 外側の JSONL まで壊れている行は設問を特定できない。
            errors.append(dict(line=number, error="invalid_jsonl", detail=str(exc)))
            continue
        if (not isinstance(row, dict) or not isinstance(row.get("question_id"), (str, int))
                or row.get("order") not in ("AB", "BA")):
            errors.append(dict(line=number, error="invalid_row"))
            continue
        qid, order = row["question_id"], row["order"]
        answer, error = parse_answer(row.get("raw"))
        # 両方の応答が不正な設問も、1問として集計に残す。
        pairs.setdefault(qid, {})[order] = answer
        if error:
            errors.append(dict(line=number, question_id=qid, order=order,
                               finish_reason=row.get("finish_reason"), **error))

counts = Counter()
with JUDGE_FILE.with_suffix(".verdicts.jsonl").open("w") as f:
    for qid, pair in pairs.items():
        ab, ba = pair.get("AB"), pair.get("BA")
        result = dict(question_id=qid)
        if ab is None or ba is None:
            result["overall"] = "error"
            for order in ("AB", "BA"):
                if order not in pair:
                    errors.append(dict(question_id=qid, order=order, error="missing_order"))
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
JUDGE_FILE.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))

error_file = JUDGE_FILE.with_suffix(".errors.jsonl")
with error_file.open("w", encoding="utf8") as f:
    for error in errors:
        print(json.dumps(error, ensure_ascii=False), file=f)
if errors:
    print("応答ごとのエラー", dict(Counter(e["error"] for e in errors)), error_file)
