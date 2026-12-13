"""Expand PACLIC conditions through the shared Config class. No automatic training."""

import csv
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "iroha"))
from config import Config


def settings():
    return json.loads((HERE / "experiments.json").read_text())


def build(root, pilot=False, micro=None, seed=None):
    s = settings()
    stages = [(k, s[k], None, None, None) for k in ("reference", "base")]
    for name, fmt, slm, tag in s["series"]:
        for n in s["ratios"]:
            row = dict(
                s["continued"],
                EXPERIMENT_NAME=f"exp_G_finetune_{tag}^{n}",
                BASE_EXP_NAME=s["base"]["EXPERIMENT_NAME"],
                USE_SLM=slm,
                WIKITEXT_MIX_MULTIPLIER=n,
                FINETUNE_TRAIN_FILE=fmt + "-train.bin",
                FINETUNE_VAL_FILE=fmt + "-dev.bin",
            )
            stages.append(("continued", row, name, fmt, n))
    runs = []
    for stage, row, name, fmt, n in stages:
        params = {
            **s["common"],
            **row,
            "CHECKPOINT_ROOT": str(root / "checkpoints"),
            "UNIGRAM_MODEL_PATH": str(root / "data" / "shared.model"),
            "FINETUNE_DATA_DIR": str(root / "data"),
            "STAGE": stage,
            "FORMAT": name or stage,
            "CORPUS": fmt,
            "N": n,
            "PILOT": pilot,
            "SEED": seed if seed is not None else s["seed"],
        }
        if pilot:
            params.update(
                MAX_STEPS=2,
                EVAL_STEPS=1,
                TRAIN_LENGTH=48,
                SEQ_LEN=512,
                N_LAYERS=2,
                N_HEADS=4,
                N_KV_HEADS=4,
                D_MODEL=64,
                EMBEDDING_DIM=32,
                BASE_BATCH_SIZE=4,
                FINETUNE_BATCH_SIZE=4,
                WARMUP_STEPS=0,
                BASE_DEVICE_BATCH_SIZE=2,
                FINETUNE_DEVICE_BATCH_SIZE=2,
            )
        if micro is not None:
            params.update(
                BASE_DEVICE_BATCH_SIZE=micro, FINETUNE_DEVICE_BATCH_SIZE=micro
            )
        c = Config(overrides=params)
        c.USE_EARLY_STOPPING = False
        c.UNIGRAM_MODEL_PATH = params["UNIGRAM_MODEL_PATH"]
        if (
            c.device_batch_size <= 0
            or c.device_batch_size * c.accumulation_steps != c.active_eff_batch
        ):
            raise ValueError(
                "micro batch must be positive and divide each effective batch exactly"
            )
        if (
            c.TRAIN_LENGTH > c.SEQ_LEN
            or c.VOCAB_SIZE != 8000
            or c.OPTIMIZER_TYPE != "adamw"
        ):
            raise ValueError("Incompatible setting")
        if c.STAGE == "continued" and not pilot:
            expected = (12, 12, 12, 768, 128, 1024, 1024, 64, 2e-5, 10000, 0.7)
            actual = (
                c.N_LAYERS,
                c.N_HEADS,
                c.N_KV_HEADS,
                c.D_MODEL,
                c.EMBEDDING_DIM,
                c.SEQ_LEN,
                c.TRAIN_LENGTH,
                c.active_eff_batch,
                c.active_lr,
                c.MAX_STEPS,
                c.SLM_KEEP_RATIO,
            )
            if actual != expected:
                raise ValueError(f"Off paper protocol: {actual}")
        runs.append(c)
    if (
        len(runs) != 34
        or len({r.EXPERIMENT_NAME for r in runs}) != 34
        or len({(r.CORPUS, r.USE_SLM, r.N) for r in runs[2:]}) != 32
    ):
        raise ValueError("Missing or duplicated experiment")
    return runs


def choose(runs, suite):
    if suite == "full":
        return runs
    if suite == "base":
        return runs[:2]
    if suite == "reference":
        return runs[:1]
    if suite in ("core", "n1", "reverse"):
        return runs[:2] + [
            c
            for c in runs[2:]
            if (suite == "n1" and c.N == 1)
            or (
                suite != "n1"
                and c.CORPUS in ("A2", "B2")
                and c.USE_SLM
                and (c.N == 1 or (suite == "reverse" and c.N == 5))
            )
        ]
    matched = [c for c in runs[2:] if c.EXPERIMENT_NAME == suite]
    if len(matched) != 1:
        raise ValueError(f"Unknown suite: {suite}")
    return runs[:2] + matched


def export(runs, path):
    fields = "STAGE EXPERIMENT_NAME FORMAT USE_SLM N TRAIN_LENGTH active_eff_batch device_batch_size accumulation_steps active_lr MAX_STEPS".split()
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields + ["WikiText_fraction"])
        for c in runs:
            w.writerow(
                [getattr(c, k) for k in fields]
                + [c.N / (1 + c.N) if c.N is not None else ""]
            )
