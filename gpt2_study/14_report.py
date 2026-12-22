"""同じ epoch に保存した数値を CSV にする。再学習・再生成・API 呼び出しは行わない。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path, help="seed_42/epoch_5 などの比較先")
args = parser.parse_args()

folder = args.folder
out = folder / "report"
out.mkdir(exist_ok=True)
models = ["base", "cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi"]
scores, ppl, sensitivity = {}, {}, []
for name in models:
    path = folder / name
    if (path / "ppl.json").exists():
        ppl[name] = json.loads((path / "ppl.json").read_text())
    if (path / "scores.jsonl").exists():
        frame = pd.read_json(path / "scores.jsonl", lines=True).set_index("question_id")
        scores[name] = frame
        for tau in [3, 5, 10]:
            for gamma in [0, 0.025, 0.05, 0.1]:
                excess = (frame.direct_length_tokens - tau).clip(lower=0)
                qa = frame.direct_bert_f1 * np.exp(-gamma * excess)
                sensitivity.append(dict(model=name, tau=tau, gamma=gamma, direct_qa=qa.mean()))

if ppl:
    table = pd.DataFrame.from_dict(ppl, orient="index")
    if "base" in ppl:
        table["delta_ppl_pct"] = 100 * (table.ppl / ppl["base"]["ppl"] - 1)
    table.to_csv(out / "ppl.csv", index_label="model")

# 各設問で差を取り、同じ設問を単位に再標本化する。差の符号は右条件 − 左条件。
pairs = [("base", name) for name in models[1:]] + [
    ("cpt_multi", "cpt_rdf_multi"), ("lora_multi", "lora_rdf_multi"),
    ("cpt_multi", "lora_multi"), ("cpt_rdf_multi", "lora_rdf_multi"),
]
means, contrasts = [], []
groups = ["all", "in", "out", "high_school_geography", "global_facts", "formal_logic", "astronomy"]
for group in groups:
    data = {}
    for model, frame in scores.items():
        part = frame if group == "all" else frame[(frame.domain == group) | (frame.subject == group)]
        data[model] = part.drop(columns=["domain", "subject"])
        means.append(dict(model=model, group=group, n=len(part), **data[model].mean().to_dict()))

    differences = {}
    for left, right in pairs:
        if left in data and right in data:
            differences[f"{right}-{left}"] = data[right] - data[left]
    if all(name in data for name in models[1:]):
        differences["interaction"] = (data["lora_rdf_multi"] - data["lora_multi"]) - (
            data["cpt_rdf_multi"] - data["cpt_multi"]
        )

    for label, diff in differences.items():
        for metric in diff.columns:
            values = diff[metric].dropna().to_numpy()
            lo, hi = None, None
            if len(values) >= 2:
                rng = np.random.default_rng(42)
                samples = rng.choice(values, size=(1000, len(values))).mean(axis=1)
                lo, hi = np.quantile(samples, [0.025, 0.975])
            contrasts.append(dict(group=group, contrast=label, metric=metric, n=len(values),
                                  difference=diff[metric].mean(), lo95=lo, hi95=hi))

if means:
    pd.DataFrame(means).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
if contrasts:
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)
print(out, "QA", list(scores), "PPL", list(ppl))
