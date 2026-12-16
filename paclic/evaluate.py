"""Evaluate freshly loaded checkpoints and retain predictions by question ID."""

import json
import math
from pathlib import Path
import statistics
import sentencepiece as spm
import torch
from plan import HERE, settings
from data import sha, dump
from train import initialize, load_model, model_file


def prompts():
    pool = json.loads((HERE / "shots.json").read_text())
    if len(pool["qa"]) != 4 or len(pool["mmlu"]) != 4:
        raise ValueError("Expected four shots")
    qa = "".join(f"Question: {ex['q']}\nAnswer: {ex['a']}\n\n" for ex in pool["qa"])
    mc = "".join(
        mcq(ex["q"], ex["choices"]) + " " + ex["answer"] + "\n\n" for ex in pool["mmlu"]
    )
    return qa, mc


def mcq(question, choices):
    return (
        f"Question: {question}\n"
        + "".join(f"{a}. {b}\n" for a, b in zip("ABCD", choices))
        + "Answer:"
    )


def repeat(seq):
    if len(seq) < 2:
        return 0.0
    return 1 - len(set(zip(seq, seq[1:]))) / (len(seq) - 1)


def metrics(text, ids):
    words = text.strip().lower().split()
    return dict(
        text=text,
        token_ids=ids,
        length_tokens=len(ids),
        length_words=len(words),
        repeat_words=repeat(words),
        repeat_tokens=repeat(ids),
    )


def agg(rows):
    result = {}
    for group in ["in", "out", "all"]:
        rs = [r for r in rows if group == "all" or r["domain"] == group]
        if not rs:
            continue

        def avg(fn):
            return statistics.mean(fn(r) for r in rs)

        info = {"questions": len(rs), "MCQ_pct": 100 * avg(lambda r: r["mcq_correct"])}
        for mode in ["direct", "raw"]:
            for key in [
                "length_words",
                "length_tokens",
                "repeat_words",
                "repeat_tokens",
            ]:
                scale = 100 if key.startswith("repeat") else 1
                info[mode + "_" + key + ("_pct" if scale == 100 else "")] = scale * avg(
                    lambda r: r[mode][key]
                )
            info[mode + "_eos_pct"] = 100 * avg(lambda r: r[mode]["finish"] == "eos")
        if "bert_f1" in rs[0]:
            for k in ("bert_f1", "direct_qa"):
                info[k + "_pct"] = 100 * avg(lambda r: r[k])
        result[group] = info
    return result


@torch.inference_mode()
def generate(m, sp, device, text, mode, cfg):
    opts = cfg[mode]
    ids = sp.encode(text)
    if len(ids) + opts["max_new_tokens"] > m.config.SEQ_LEN:
        raise ValueError(
            "Prompt plus answer exceeds context. Do not silently truncate."
        )
    x = torch.tensor([ids], device=device)
    original = cfg["generation"] == "original"
    for layer in m.layers:
        layer.attention.original_prefill = original
    y = m.generate(
        x,
        **opts,
        # Original SentencePiece path passed pad_id=0, disabling early stop.
        eos_token_id=None if original else sp.eos_id(),
        top_k=cfg["top_k"],
        top_p=cfg["top_p"],
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        presence_penalty=cfg["presence_penalty"],
        frequency_penalty=cfg["frequency_penalty"],
    )
    new = y[0, len(ids) :].tolist()
    end = bool(not original and new and new[-1] == sp.eos_id())
    if end:
        new.pop()
    return dict(metrics(sp.decode(new), new), finish="eos" if end else "limit")


@torch.inference_mode()
def question(m, sp, q, device, cfg, seed):
    qa, mc = prompts()
    raw = generate(m, sp, device, q["q"], "raw", cfg)
    initialize(seed + 1)
    direct = generate(
        m, sp, device, qa + "Question: " + q["q"] + "\nAnswer:", "direct", cfg
    )
    pred = predict_mcq(m, sp, q, device, mc)
    return dict(
        id=q["id"],
        domain=q["domain"],
        seed=seed,
        raw=raw,
        direct=direct,
        mcq_answer=pred,
        mcq_correct=pred == q["answer"],
        gold=q["options"][q["answer"]],
    )


@torch.inference_mode()
def predict_mcq(m, sp, q, device, mc):
    cand = [sp.encode(x) for x in "ABCD"]
    if any(len(x) != 1 for x in cand) or len(set(t[0] for t in cand)) != 4:
        raise ValueError("A/B/C/D must be four distinct individual tokens")
    prompt = sp.encode(mc + mcq(q["q"], q["options"]))
    if len(prompt) > m.config.SEQ_LEN:
        raise ValueError("MCQ exceeds context")
    logits = m(torch.tensor([prompt], device=device))[0][0, -1]
    return logits[[v[0] for v in cand]].argmax().item()


def evaluate(
    root,
    runs,
    device,
    suite,
    limit=0,
    skip_bert=False,
    generation="causal",
    penalty=True,
):
    cfg = settings()["evaluation"]
    cfg["generation"] = folder = generation
    if not penalty:
        cfg.update(presence_penalty=0.0, frequency_penalty=0.0)
        folder += "-no-penalty"
    questions = [
        json.loads(x) for x in (root / "data/questions.jsonl").read_text().splitlines()
    ]
    pilot = runs[0].PILOT
    for i, q in enumerate(questions):
        q["index"] = i
    per = limit or (1 if pilot else 0)
    if per:
        qs = []
        for key in (
            "high_school_geography",
            "global_facts",
            "formal_logic",
            "astronomy",
        ):
            qs.extend([q for q in questions if q["id"].startswith(key + "-")][:per])
        questions = qs
    tag = ("subset" + str(per) if per else "full") + (
        "-no-bert" if skip_bert else "-bert"
    )
    dest = root / "evaluation" / folder / tag / suite
    dest.mkdir(parents=True, exist_ok=True)
    scorer = None
    if not skip_bert:
        from bert_score import BERTScorer
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            repo_id=cfg["bert_model"],
            revision=cfg["bert_revision"],
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
            ],
        )

        scorer = BERTScorer(
            model_type=model_dir,
            num_layers=cfg["bert_layers"],
            lang="en",
            rescale_with_baseline=False,
            device=str(device),
            batch_size=8,
        )
    results = {}
    model_hashes = {}
    for c in runs[1:]:
        saved = json.loads((Path(c.save_dir) / "run.json").read_text())
        if (
            sha(root / "data" / "manifest.json") != saved["input_manifest"]
            or json.loads(json.dumps(vars(c))) != saved["config"]
            or sha(model_file(c))
            != json.loads((Path(c.save_dir) / "complete.json").read_text())["sha256"]
        ):
            raise ValueError("Mismatched model or data: " + c.EXPERIMENT_NAME)
        model_hashes[c.EXPERIMENT_NAME] = json.loads(
            (Path(c.save_dir) / "complete.json").read_text()
        )["sha256"]
        sp = spm.SentencePieceProcessor(model_file=c.UNIGRAM_MODEL_PATH)
        if (len(sp), sp.eos_id(), sp.pad_id()) != (c.VOCAB_SIZE, 3, 0):
            raise ValueError("Tokenizer does not match " + c.EXPERIMENT_NAME)
        m = load_model(c, device)
        rows = []
        path = dest / (c.EXPERIMENT_NAME + ".jsonl")
        tmp = path.with_suffix(".part")
        with tmp.open("w", encoding="utf8") as f:
            for i, q in enumerate(questions):
                # Same sampling for every model, also when a variant was trained with its own seed.
                seed = runs[0].SEED + 2 * q["index"]
                initialize(seed)
                row = question(m, sp, q, device, cfg, seed)
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                if (i + 1) % 50 == 0:
                    print(c.EXPERIMENT_NAME, i + 1, flush=True)
        del m
        if scorer is not None:
            valid = [r for r in rows if r["direct"]["text"].strip()]
            for r in rows:
                r["bert_f1"] = 0.0
            if valid:
                vals = scorer.score(
                    [r["direct"]["text"] for r in valid],
                    [r["gold"] for r in valid],
                    batch_size=8,
                )[2]
                for r, v in zip(valid, vals.tolist()):
                    r["bert_f1"] = v
            for r in rows:
                excess = max(0, r["direct"]["length_tokens"] - cfg["threshold"])
                r["direct_qa"] = r["bert_f1"] * math.exp(-cfg["gamma"] * excess)
            tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        tmp.replace(path)
        results[c.EXPERIMENT_NAME] = agg(rows)
        print(c.EXPERIMENT_NAME, results[c.EXPERIMENT_NAME]["all"], flush=True)
    dump(
        dest / "scores.json",
        dict(
            protocol=cfg,
            seed=runs[0].SEED,
            pilot=pilot,
            data_mode=runs[0].DATA_MODE,
            input_manifest=sha(root / "data" / "manifest.json"),
            bert=not skip_bert,
            per_subject_limit=per,
            models=results,
            checkpoint_sha256=model_hashes,
            scoring_code=sha(__file__),
            prompt_sha256=sha(HERE / "shots.json"),
        ),
    )
    print("Saved", dest / "scores.json")
