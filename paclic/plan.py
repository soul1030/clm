"""Expand PACLIC conditions through the shared Config class. No automatic training."""

import csv
import math
import re
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "iroha"))
from config import Config
from data import RDF_SYMBOLS

PAPER = 34  # build() returns the reference, Base and the 32 paper conditions first
# A variant may change these. They act on continued training only, so Base stays shared.
CHANGEABLE = {
    "DROPOUT",
    "FINETUNE_LR",
    "MAX_STEPS",
    "N",
    "SEED",
    "SLM_KEEP_RATIO",
    "USE_SLM",
    "WARMUP_STEPS",
    "WEIGHT_DECAY",
}


def settings():
    return json.loads((HERE / "experiments.json").read_text())


def variant(v, paper):
    """One extra continued run: a paper condition with some values changed."""
    change = dict(v["set"])
    if (
        v["from"] not in paper
        or not re.fullmatch(r"[\w.^-]+", v["name"])
        or v["name"].casefold()
        in {".", "..", "full", "variants", "base", "reference", "n1", "core", "reverse"}
        or not change
        or set(change) - CHANGEABLE
    ):
        raise ValueError(
            f"Cannot use {v}. from: a paper condition, name: letters, digits and ._^-, "
            f"set: at least one of {sorted(CHANGEABLE)}"
        )
    stage, row, name, fmt, n = paper[v["from"]]
    n = change.pop("N", n)
    if type(n) is not int or n < 0:
        raise ValueError(f"N must be a whole number, 0 or more: {v}")
    for key, value in change.items():
        if key == "USE_SLM":
            valid = type(value) is bool
        elif key in {"SEED", "MAX_STEPS", "WARMUP_STEPS"}:
            valid = type(value) is int and value >= (1 if key == "MAX_STEPS" else 0)
            if key == "SEED" and valid:
                valid = value < 2**64
        else:
            valid = type(value) in (int, float) and math.isfinite(value)
            if valid:
                valid = {
                    "SLM_KEEP_RATIO": 0 < value <= 1,
                    "DROPOUT": 0 <= value < 1,
                    "FINETUNE_LR": value > 0,
                    "WEIGHT_DECAY": value >= 0,
                }[key]
        if not valid:
            raise ValueError(f"Invalid variant value: {key}={value!r}")
    row = dict(row, **change, EXPERIMENT_NAME=v["name"], WIKITEXT_MIX_MULTIPLIER=n)
    return stage, row, name, fmt, n


def build(root, pilot=False, micro=None, seed=None, mode="original"):
    if mode not in {"original", "paper"}:
        raise ValueError("Unknown data mode")
    s = settings()
    stages = [(k, s[k], None, None, None) for k in ("reference", "base")]
    for name, fmt, slm, tag in s["series"]:
        is_rdf = mode == "original" and fmt.startswith("B")
        for n in s["ratios"]:
            row = dict(
                s["continued"],
                EXPERIMENT_NAME=f"exp_G_finetune_{tag}^{n}",
                BASE_EXP_NAME=s["base"]["EXPERIMENT_NAME"],
                USE_SLM=slm,
                WIKITEXT_MIX_MULTIPLIER=n,
                FINETUNE_TRAIN_FILE=fmt + "-train.bin",
                FINETUNE_VAL_FILE=fmt + "-dev.bin",
                ADD_SPECIAL_TOKENS=is_rdf,
                VOCAB_SIZE=s["common"]["VOCAB_SIZE"] + len(RDF_SYMBOLS) * is_rdf,
            )
            stages.append(("continued", row, name, fmt, n))
    paper = {x[1]["EXPERIMENT_NAME"]: x for x in stages[2:]}
    stages += [variant(v, paper) for v in s.get("variants", [])]
    runs = []
    for stage, row, name, fmt, n in stages:
        tokenizer = "rdf.model" if row.get("ADD_SPECIAL_TOKENS") else "shared.model"
        params = {
            "SEED": seed if seed is not None else s["seed"],
            **s["common"],
            **row,
            "DATA_MODE": mode,
            "TOKENIZER_TYPE": "unigram" if mode == "original" else "sentencepiece_bpe",
            "CHECKPOINT_ROOT": str(root / "checkpoints"),
            "UNIGRAM_MODEL_PATH": str(root / "data" / tokenizer),
            "FINETUNE_DATA_DIR": str(root / "data"),
            "STAGE": stage,
            "FORMAT": name or stage,
            "CORPUS": fmt,
            "N": n,
            "PILOT": pilot,
        }
        if pilot:
            params.update(
                MAX_STEPS=2,
                EVAL_STEPS=1,
                TRAIN_LENGTH=48,
                SEQ_LEN=1024,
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
            or s["common"]["VOCAB_SIZE"] != 8000
            or c.OPTIMIZER_TYPE != "adamw"
        ):
            raise ValueError("Incompatible setting")
        if c.STAGE == "continued" and not pilot and len(runs) < PAPER:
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
        len(paper) != PAPER - 2
        or len({r.EXPERIMENT_NAME.casefold() for r in runs}) != len(runs)
        or len({(r.CORPUS, r.USE_SLM, r.N) for r in runs[2:PAPER]}) != PAPER - 2
    ):
        raise ValueError("Missing or duplicated experiment")
    return runs


def choose(runs, suite):
    runs, variants = runs[:PAPER], runs[PAPER:]
    if suite == "full":
        return runs
    if suite == "variants":
        if not variants:
            raise ValueError("Add conditions to variants in experiments.json first")
        return runs[:2] + variants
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
    matched = [c for c in runs[2:] + variants if c.EXPERIMENT_NAME == suite]
    if len(matched) != 1:
        raise ValueError(f"Unknown suite: {suite}")
    return runs[:2] + matched


def export(runs, path):
    fields = "STAGE EXPERIMENT_NAME FORMAT USE_SLM N VOCAB_SIZE TRAIN_LENGTH active_eff_batch device_batch_size accumulation_steps active_lr MAX_STEPS SLM_KEEP_RATIO WARMUP_STEPS DROPOUT WEIGHT_DECAY SEED".split()
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields + ["WikiText_fraction"])
        for c in runs:
            w.writerow(
                [getattr(c, k) for k in fields]
                + [c.N / (1 + c.N) if c.N is not None else ""]
            )
