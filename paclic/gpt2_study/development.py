"""test を開く前の共通入力で、反復や空回答と WebNLG dev の損失を確認する。"""

from statistics import mean
from .common import MODES, dump, lines, locked
from .generation import generate, records
from .scoring import repeat


def questions():
    # 予備確認専用の手作り入力。正誤の採点や本評価には使わない。
    texts = (
        "What do people normally board at a railway station?",
        "What part of a city is called its downtown area?",
        "Which room in a house is usually used to prepare meals?",
        "What does a bridge allow a traveler to cross?",
        "How many sides does a triangle have?",
        "What is the opposite of the word empty?",
        "What happens to a piece of ice when it gets warm?",
        "What is the next number in the sequence 2, 4, 6, 8?",
    )
    return [
        dict(question_id=f"dev-{i}", index=i, question=q) for i, q in enumerate(texts)
    ]


def inspect_dev(root, c, m, exp, epoch, device):
    from .training import load_model, validate

    dest = generate(root, c, m, exp, epoch, device, dev=True)
    with locked(dest):
        qs = questions()
        outputs, missing = records(dest, qs)
        if missing or any(r["finish"] == "error" for r in outputs.values()):
            raise ValueError("開発用の生成に欠測があります " + str(dest))
        model = load_model(root, c, m, exp, epoch, device)
        rows = lines(root / "data/dev.jsonl")
        loss = validate(
            model,
            rows,
            "multi",
            m["base"]["eos"],
            device,
            c["training"]["micro_batch"],
            False,
        )
        info = dict(
            model_key=dest.name,
            webnlg_dev_multi_nll=loss,
            entries=len(rows),
            prompts=qs,
        )
        for mode in MODES:
            rs = [outputs[q["question_id"], mode] for q in qs]
            info[mode] = dict(
                empty_rate=mean(not r["text"].strip() for r in rs),
                repeat_tokens=mean(repeat(r["token_ids"]) for r in rs),
                length_tokens=mean(len(r["token_ids"]) for r in rs),
                limit_rate=mean(r["finish"] == "limit" for r in rs),
            )
        dump(dest / "summary.json", info)
        return {k: v for k, v in info.items() if k != "prompts"}
