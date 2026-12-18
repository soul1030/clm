"""GPT-2 WebNLG 実験の共通 CLI。"""

import argparse
import math
import os
import time
import uuid
from pathlib import Path
from .common import EXPS, PAIRS, encode, load, dump, environment, locked
from .config import study, judge_settings, miniature

ACTIONS = "plan prepare pilot train dev evaluate score ppl extract analyze judge report".split()


def plan(root, c):
    m = load(root / "manifest.json") if (root / "manifest.json").exists() else None
    n = m["questions"] if m else 576
    print("保存先", root)
    for i, exp in enumerate(EXPS):
        print("E" + str(i), exp, "学習" if i else "評価のみ")
    print("学習4条件", n, "問", 5 * n * 2, "生成", len(PAIRS) * 2 * n, "判定")
    print("比較候補 epoch", c["training"]["comparison_epochs"])
    print("予定保存先", "models / evaluation / analysis / judge / reports")
    if not (m and m["pilot"]):
        print("LoRA 更新予定", 12 * 6 * 768 * c["lora"]["r"], "パラメータ、24射影")
    if m:
        a = m["audit"]["train"]
        updates = math.ceil(a["accepted"] / c["training"]["effective_batch_entries"])
        print(
            "1 epoch 更新数", updates, "Multi / RDF Multi", a["multi"], a["rdf_multi"]
        )
        print("追加トークン", a["rdf_multi"]["tokens"] - a["multi"]["tokens"])


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--root", type=Path)
    p.add_argument("--cache", type=Path, default=Path("cache/gpt2_study"))
    p.add_argument("--config", type=Path)
    p.add_argument("--judge-config", type=Path)
    p.add_argument("--dev-pairs", type=Path, help="Judge 校正専用の公開 JSONL")
    p.add_argument("--device", choices=["cpu", "cuda"])
    targets = p.add_mutually_exclusive_group()
    targets.add_argument("--experiment", choices=EXPS)
    targets.add_argument("--all", action="store_true")
    p.add_argument("--epoch", type=int)
    p.add_argument("--probe", choices=["qa_prompt", "rdf_probe", "gold_prefix"])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args(argv)
    if a.dev_pairs and (a.action != "judge" or a.epoch is not None):
        p.error("--dev-pairs は epoch を指定しない judge 専用")
    if a.action == "train" and a.experiment not in EXPS[1:]:
        p.error("train は --experiment に E1〜E4 の条件名を指定")
    if a.action in ("dev", "evaluate", "score", "extract", "ppl") and not (
        a.all or a.experiment
    ):
        p.error("--experiment または --all を指定")
    if a.action == "judge" and not (a.execute or a.dry_run):
        p.error("judge は --dry-run または --execute が必要")
    if a.action in ("judge", "analyze") and not a.all:
        p.error("--all を指定")
    if (
        a.action
        in ("dev", "evaluate", "score", "extract", "ppl", "analyze", "judge", "report")
        and a.experiment != "base"
        and not a.dev_pairs
        and not a.epoch
    ):
        p.error("評価する --epoch を明示")
    if a.action == "extract" and not a.probe:
        p.error("--probe を指定")
    for opt, valid in {
        "execute": ["judge"],
        "dry_run": ["judge"],
        "probe": ["extract"],
        "resume": ["train"],
        "experiment": ["train", "dev", "evaluate", "score", "extract", "ppl"],
        "all": [
            "dev",
            "evaluate",
            "score",
            "extract",
            "ppl",
            "analyze",
            "judge",
            "report",
        ],
        "epoch": [
            "dev",
            "evaluate",
            "score",
            "extract",
            "ppl",
            "analyze",
            "judge",
            "report",
        ],
    }.items():
        if getattr(a, opt) and a.action not in valid:
            p.error(f"--{opt} は {a.action} では使えません")
    a.root = (
        a.root
        or Path("runs/gpt2_study") / ("smoke" if a.action == "pilot" else "exp01")
    ).resolve()
    if a.action == "pilot" or a.offline or a.dry_run:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return a


def run_stage(a, c, m, j):
    root = a.root
    stage = a.action
    epoch = a.epoch
    if stage == "train":
        from .training import train

        return train(root, c, m, a.experiment, a.device, a.resume)
    if stage == "judge":
        from .judge import judge

        if a.execute and j["backend"] == "api" and a.offline:
            raise ValueError("offline と API 実行は併用できません")
        return judge(
            root, c, m, epoch, j, a.device, dry_run=not a.execute, dev_pairs=a.dev_pairs
        )
    if stage == "analyze":
        from .probes import PROBES, probe_path
        from .similarity import analyze

        found = False
        for p in PROBES:
            complete = [
                (probe_path(root, c, m, p, e, epoch) / "complete.json").exists()
                for e in EXPS
            ]
            if any(complete):
                if not all(complete):
                    raise ValueError(f"{p} の条件が不足しています")
                print(analyze(root, c, m, epoch, p))
                found = True
        if not found:
            raise ValueError("extract を先に実行してください")
        return
    if stage == "report":
        from .reporting import report

        return report(root, c, m, epoch, j)
    for exp in EXPS if a.all else [a.experiment]:
        args = (root, c, m, exp, epoch, a.device)
        if stage == "dev":
            from .development import inspect_dev

            print(encode(inspect_dev(*args)))
        elif stage == "evaluate":
            from .generation import generate

            print(generate(*args))
        elif stage == "score":
            from .scoring import score

            print(score(*args, offline=a.offline))
        elif stage == "ppl":
            from .perplexity import ppl

            print(exp, ppl(*args))
        elif stage == "extract":
            from .probes import extract

            print(extract(*args, probe=a.probe))


def pilot(a, c, m, j):
    import torch
    from .training import train
    from .probes import PROBES

    torch.set_num_threads(2)
    print("合成データ・極小 GPT-2・mock F1 / Judge。研究成績には使えません。")
    for exp in EXPS[1:]:
        train(a.root, c, m, exp, a.device)
    for stage in (
        "dev",
        "evaluate",
        "score",
        "ppl",
        "extract",
        "analyze",
        "judge",
        "report",
    ):
        for probe in PROBES if stage == "extract" else [None]:
            kwargs = dict(
                vars(a),
                action=stage,
                epoch=2,
                probe=probe,
                all=True,
                offline=True,
                execute=stage == "judge",
            )
            out = run_stage(argparse.Namespace(**kwargs), c, m, j)
    info = load(out / "report.json")
    if not (
        info["qa_complete"]
        and info["ppl_complete"]
        and info["judge_complete"]
        and all(x == 8 for x in info["analysis_pairs"].values())
    ):
        raise RuntimeError("縮小実験に欠測があります")
    print("PILOT_OK", out)


def dispatch(a, c, j):
    from .dataset import prepare, verify

    if a.dev_pairs:
        return run_stage(a, c, {"pilot": False}, j)
    if a.action in ("prepare", "pilot"):
        m = prepare(a.root, c, a.cache, pilot=a.action == "pilot", offline=a.offline)
        print(encode(m["audit"]))
        plan(a.root, c)
        if a.action == "pilot":
            return pilot(a, c, m, j)
        return
    m = verify(a.root, c, pilot=load(a.root / "manifest.json")["pilot"])
    return run_stage(a, c, m, j)


def main(argv=None):
    a = args_for(argv)
    os.environ.setdefault("HF_HOME", str((a.cache / "hf").resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str((a.cache / "matplotlib").resolve()))
    c = study(a.config)
    j = judge_settings(a.judge_config)
    fixture = (a.root / "manifest.json").exists() and load(
        a.root / "manifest.json"
    ).get("pilot") is True
    if fixture and a.action in ("train", "prepare"):
        raise ValueError("pilot の保存先を本実験に使うことはできません")
    if fixture or a.action == "pilot":
        c = miniature(c)
        if j["backend"] != "mock" and (a.execute or a.action == "pilot"):
            raise ValueError("pilot は mock 専用です")
        if not a.dry_run:
            j = judge_settings()
        a.device = a.device or "cpu"
        a.offline = True
    a.device = a.device or "cuda"
    if a.action == "plan":
        return plan(a.root, c)
    if (
        a.epoch is not None
        and a.experiment != "base"
        and a.epoch not in c["training"]["save_epochs"]
    ):
        raise ValueError("保存対象外の epoch")
    if (
        a.action in ("train", "dev", "ppl", "evaluate", "extract", "score")
        and a.device == "cpu"
    ):
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
    if any(
        (a.root / sub).exists()
        for sub in ("paper/data", "pilot/data", "data/manifest.json")
    ):
        raise ValueError("旧実験の保存先です。別の --root を指定してください")
    run = a.root / "history" / (str(time.time_ns()) + "_" + uuid.uuid4().hex + ".json")
    record = dict(
        settings=c,
        judge=j,
        env=environment(),
        command={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
    )
    dump(run, dict(record, status="running"))
    try:
        if a.action == "pilot":
            with locked(a.root / "pilot_guard"):
                dispatch(a, c, j)
        else:
            dispatch(a, c, j)
    except BaseException as e:
        dump(run, dict(record, status="failed", error=type(e).__name__))
        raise
    dump(run, dict(record, status="done"))


if __name__ == "__main__":
    main()
