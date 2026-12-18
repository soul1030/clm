"""Compare the prepared data and a CPU pilot against a trusted iroha-machine directory.

Run after 'prepare' and 'pilot --suite full'. No archived weights are needed.
The local source directory is imported and executed; only use code you trust.
"""

import argparse
import copy
import importlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
import data
import evaluate
import plan
import train
from compare_wiki import SerialPool


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_original(path):
    # Preserve references already bound by plan and train, but make the archived
    # imports resolve to their own implementations. This CLI runs in a fresh process.
    sys.path.insert(0, str(path))
    names = (
        "config",
        "layers",
        "model",
        "text_cleaner",
        "tokenizer",
        "dataset",
        "trainer",
        "prepare_finetune_data",
        "evaluate_mmlu_behavior",
    )
    for name in names:
        sys.modules.pop(name, None)
    with patch.dict(
        sys.modules, {"nltk": None}
    ):  # prevent the old import-time download
        modules = {name: importlib.import_module(name) for name in names}
        for name, module in modules.items():
            check(Path(module.__file__).resolve() == path / (name + ".py"), name)
    sys.modules.update(modules)
    return modules


def compare_web(old, src, folder, cache):
    prep = old["prepare_finetune_data"]
    table = pq.read_table(cache / "web.parquet").to_pylist()
    with (
        patch.object(prep, "load_dataset", return_value=table),
        patch.object(prep.mp, "Pool", SerialPool),
        patch.object(
            sys,
            "argv",
            ["prepare_finetune_data.py", "--save_dir", "records", "--seed", "42"],
        ),
    ):
        prep.main()
    cfg = old["config"].Config(
        overrides=dict(
            MODE="finetune",
            EXPERIMENT_NAME="rdf",
            DATASET_PATH="Salesforce/wikitext",
            PRESET="target_wikitext103",
            GPU_IDS="0",
            UNIGRAM_MODEL_PATH=str(folder / "shared.model"),
            ADD_SPECIAL_TOKENS=True,
            FINETUNE_DATA_DIR="records",
            FINETUNE_TRAIN_FILE="train_B2.txt",
            FINETUNE_VAL_FILE="val_B2.txt",
            WIKITEXT_MIX_MULTIPLIER=0,
            AUTO_TUNE_BATCH=False,
            COMPILE_MODEL=False,
            CREATE_TOKENIZER=False,
            N_LAYERS=2,
            D_MODEL=64,
            EMBEDDING_DIM=32,
            N_HEADS=4,
            N_KV_HEADS=4,
        )
    )
    # Exercise main.py's real symbol extension and tokenizer. Stop before training.
    with (
        patch.object(old["config"], "Config", return_value=cfg),
        patch.object(old["trainer"], "train_model"),
    ):
        runpy.run_path(str(src / "main.py"), run_name="__main__")
    rdf = Path(cfg.UNIGRAM_MODEL_PATH)
    check(
        rdf.read_bytes() == (folder / "rdf.model").read_bytes(), "RDF symbol extension"
    )
    tokenizers = [
        spm.SentencePieceProcessor(model_file=str(p))
        for p in (folder / "shared.model", rdf)
    ]
    outputs = {}
    for split, entries in data.web(cache / "web.parquet").items():
        records = [data.formats(*entry) for entry in entries]
        for fmt in ("A1", "A2", "B", "B2"):
            name = f"{fmt}-{split}"
            source = (
                Path("records")
                / f"{'val' if split == 'dev' else split}_{'B1' if fmt == 'B' else fmt}.txt"
            )
            texts = [text for group in records for text in group[fmt]]
            check(
                source.read_text(encoding="utf8") == "\n".join(texts) + "\n",
                f"{name} records",
            )
            sp = tokenizers[int(fmt.startswith("B"))]
            old["dataset"].tokenize_to_chunks(
                str(source), name, "chunk", sp, sp.eos_id(), True
            )
            expected = torch.cat(
                [
                    torch.load(p, map_location="cpu", weights_only=True)
                    for p in sorted(Path(name).glob("*.pt"))
                ]
            ).numpy()
            actual = np.fromfile(folder / (name + ".bin"), dtype="<u2")
            check(np.array_equal(actual, expected), f"{name} token IDs")
            outputs[name] = dict(records=len(texts), tokens=len(actual))
    return outputs


def compare_training(old, root, runs, c):
    """Replay each actual batch through the old train_model, including dropout."""
    device = torch.device("cpu")
    ref, base = runs[:2]
    c = copy.deepcopy(c)
    c.save_dir = str(Path(c.EXPERIMENT_NAME).resolve())
    c.MAX_STEPS = 12
    c.EVAL_STEPS = 13
    c.SEQ_LEN = c.TRAIN_LENGTH
    c.WARMUP_STEPS = 2
    c.load_checkpoint_dir = c.save_dir
    inputs = []
    ref_rows = []
    start = {}
    calculate = train.training_loss

    def capture(model, teacher, x, y, config, dev):
        if not inputs:
            start["state"] = copy.deepcopy(model.state_dict())
            start["rng"] = torch.get_rng_state()
        inputs.append(torch.cat([x, y[:, -1:]], dim=1))
        if teacher is not None:
            with torch.no_grad():
                losses = train.token_loss(teacher, x, y, dev).reshape(x.shape)
                ref_rows.append(torch.nn.functional.pad(losses, (1, 0)))
        return calculate(model, teacher, x, y, config, dev)

    with patch.object(train, "training_loss", capture):
        train.train_one(
            root, c, [ref, base, c], device, data.sha(root / "data/manifest.json"), 0
        )
    expected = train.load_model(c, device)
    original = old["model"].LanguageModel(c, c.VOCAB_SIZE)
    original.load_state_dict(start["state"], strict=True)
    stream = torch.cat(inputs).flatten()
    baseline = torch.cat(ref_rows).flatten() if ref_rows else None
    sp = spm.SentencePieceProcessor(model_file=c.UNIGRAM_MODEL_PATH)
    offsets = iter(
        torch.arange(0, len(stream), c.SEQ_LEN + 1).split(c.device_batch_size)
    )

    def replay(*args, **kwargs):
        return next(offsets)

    def load(folder, return_ref_loss):
        return stream, baseline if return_ref_loss else None

    trainer = old["trainer"]
    c.save_dir = str(Path("old-" + c.EXPERIMENT_NAME).resolve())
    c.load_checkpoint_dir = c.save_dir
    with (
        patch.object(trainer, "load_dataset_1d", load),
        patch.object(trainer, "save_checkpoint"),
        patch.object(trainer, "ExperimentLogger"),
        patch.object(torch, "randint", replay),
    ):
        torch.set_rng_state(start["rng"])
        trainer.train_model(original, sp, device, c, 0, 1)
    check(next(offsets, None) is None, "unconsumed replay batch")
    actual = original.eval().state_dict()
    diff = max(
        float((v - actual[k]).abs().max()) for k, v in expected.state_dict().items()
    )
    with torch.no_grad():
        x = inputs[-1][:, :-1]
        delta = float((expected(x)[0] - original(x)[0]).abs().max())
    check(diff == delta == 0.0, f"{c.EXPERIMENT_NAME}: weights {diff}, logits {delta}")
    return dict(
        updates=c.MAX_STEPS,
        micro_batches=len(inputs),
        max_weight_diff=diff,
        max_logit_diff=delta,
    )


def compare_eval(old, cache, folder, runs):
    original = old["evaluate_mmlu_behavior"]

    def load(repo, subject, **kwargs):
        check(repo == "cais/mmlu" and kwargs["split"] == "test", subject)
        return pq.read_table(cache / (subject + ".parquet")).to_pylist()

    with patch.object(original, "load_dataset", load):
        source = original.prepare_mmlu_dataset()
    questions = [
        json.loads(s)
        for s in (folder / "questions.jsonl").read_text(encoding="utf8").splitlines()
    ]
    check(len(source) == len(questions) == 576, "MMLU row count")
    qa, mc = evaluate.prompts()
    check(
        (qa, mc)
        == tuple(original.build_few_shot_prompt(k) for k in ("qa", "mmlu_official")),
        "4-shot prompts",
    )
    device = torch.device("cpu")
    cfg = dict(plan.settings()["evaluation"], generation="original")
    c = runs[1]
    sp = spm.SentencePieceProcessor(model_file=c.UNIGRAM_MODEL_PATH)
    current = train.load_model(c, device)
    prior = old["model"].LanguageModel(c, c.VOCAB_SIZE).eval()
    prior.load_state_dict(current.state_dict(), strict=True)
    matches = {"raw": 0, "direct": 0}
    causal_matches = {"raw": 0, "direct": 0}
    id_matches = {"raw": 0, "direct": 0}
    causal_id_matches = {"raw": 0, "direct": 0}
    penalty_changes = 0
    collisions = []
    for i, (a, b) in enumerate(zip(source, questions)):
        check(b["id"].startswith(a["subset"] + "-"), b["id"])
        check(
            (a["q_full"], a["options"], a["a"], a["domain"], a["correct_option"])
            == (
                b["q"],
                b["options"],
                b["options"][b["answer"]],
                b["domain"] + "_domain",
                "ABCD"[b["answer"]],
            ),
            b["id"],
        )
        prompt = (
            mc
            + "Question: "
            + a["q_full"]
            + "\n"
            + "".join(f"{t}. {v}\n" for t, v in zip("ABCD", a["options"]))
            + "Answer:"
        )
        check(prompt == mc + evaluate.mcq(b["q"], b["options"]), b["id"])
        ids = sp.encode(prompt)
        for j in range(4):
            for k in range(j):
                opts = b["options"].copy()
                if opts[j] == opts[k]:
                    continue
                opts[j], opts[k] = opts[k], opts[j]
                if sp.encode(mc + evaluate.mcq(b["q"], opts)) == ids:
                    collisions.append(b["id"])
        ok, pred = original.evaluate_mmlu_official_logits(
            prior, sp, device, prompt, a["correct_option"]
        )
        choice = evaluate.predict_mcq(current, sp, b, device, mc)
        check(pred == "ABCD"[choice] and ok == int(choice == b["answer"]), b["id"])
        if i % 50 == 0:
            print("Comparing generated answers", i, flush=True)
        seed = 42 + 2 * i
        train.initialize(seed)
        result = evaluate.question(current, sp, b, device, cfg, seed)
        train.initialize(seed)
        causal = evaluate.question(
            current, sp, b, device, dict(cfg, generation="causal"), seed
        )
        check(causal["mcq_answer"] == choice, b["id"])
        for mode, text, seed_value in (
            ("raw", a["q_full"], seed),
            ("direct", qa + "Question: " + a["q_full"] + "\nAnswer:", seed + 1),
        ):
            train.initialize(seed_value)
            with patch.object(sp, "decode", wraps=sp.decode) as decode:
                answer = original.generate_text(
                    prior,
                    sp,
                    device,
                    text,
                    cfg[mode]["max_new_tokens"],
                    temp=cfg[mode]["temperature"],
                )
            ids = decode.call_args.args[0]
            check(ids == result[mode]["token_ids"], f"generated IDs: {b['id']} {mode}")
            id_matches[mode] += 1
            if mode == "direct":
                excess = max(0, len(ids) - cfg["threshold"])
                penalty_changes += int(
                    original.calculate_length_penalty(answer.lower().strip())
                    != math.exp(-cfg["gamma"] * excess)
                )
            matches[mode] += int(answer == result[mode]["text"])
            check(answer == result[mode]["text"], f"generation: {b['id']} {mode}")
            causal_matches[mode] += int(answer == causal[mode]["text"])
            causal_id_matches[mode] += int(ids == causal[mode]["token_ids"])
            for output in (answer, result[mode]["text"]):
                check(
                    original.evaluate_bigram_repetition_rate(output)
                    == evaluate.repeat(output.strip().lower().split()),
                    b["id"],
                )
                check(
                    original.calculate_generation_length(output)
                    == len(output.strip().split()),
                    b["id"],
                )
    return dict(
        questions=len(source),
        matched_mcq_logits_choices=len(source),
        changed_length_penalties_on_identical_direct_outputs=penalty_changes,
        indistinguishable_mcq=len(set(collisions)),
        identical_token_ids=id_matches,
        identical_decoded_text=matches,
        causal=dict(
            questions=len(source),
            identical_token_ids=causal_id_matches,
            identical_decoded_text=causal_matches,
        ),
        metric_inputs_per_mode=2 * len(source),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    src, cache, root, report = (
        p.resolve() for p in (args.original, args.cache, args.root, args.report)
    )
    torch.set_num_threads(1)
    folder = root / "paper/data"
    pilot = root / "pilot"
    meta = data.verify(folder, False)
    tiny = data.verify(pilot / "data", True)
    for key, sha in meta["input_sha256"].items():
        check(data.sha(cache / (key + ".parquet")) == sha, key)
    for file in ("shared.model", "rdf.model", "questions.jsonl"):
        check(tiny["files"][file] == meta["files"][file], file)
    runs = plan.build(pilot, True)
    result = {}
    cwd = Path.cwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            old = read_original(src)
            result["web"] = compare_web(old, src, folder, cache)
            result["rdf_model_equal"] = True
            print("WebNLG", result["web"], flush=True)
            result["training"] = {
                c.EXPERIMENT_NAME: compare_training(old, pilot, runs, c)
                for c in runs[2:]
                if c.N == 1 and c.CORPUS in {"A2", "B2"}
            }
            print("Training", result["training"], flush=True)
            result["evaluation"] = compare_eval(old, cache, folder, runs)
            print("Evaluation", result["evaluation"], flush=True)
        finally:
            os.chdir(cwd)
    data.dump(report, result)


if __name__ == "__main__":
    main()
