import csv
import math
import statistics
from pathlib import Path
from .common import MODES, code, digest, dump, groups, jsonl, lines, locked, sha
from .generation import directory, records


def repeat(seq):
    return 0.0 if len(seq) < 2 else 1 - len(set(zip(seq, seq[1:]))) / (len(seq) - 1)


def direct_qa(f1, length, tau=3, gamma=0.05):
    return f1 * math.exp(-gamma * max(0, length - tau))


def values(mode, row, f1, rescaled, c):
    text = row["text"]
    ids = row["token_ids"]
    words = text.lower().split()
    empty = not bool(text.strip())
    if empty:
        f1 = rescaled = 0.0
    vals = dict(
        bert_f1=f1,
        bert_f1_rescaled=rescaled,
        length_tokens=len(ids),
        length_words=len(words),
        repeat_tokens=repeat(ids),
        repeat_words=repeat(words),
        empty_rate=int(empty),
        eos_rate=int(row["finish"] == "eos"),
        limit_rate=int(row["finish"] == "limit"),
    )
    out = {mode + "_" + k: v for k, v in vals.items()}
    if mode == "direct":
        out["direct_qa"] = direct_qa(f1, len(ids), c["tau"], c["gamma"])
    return out


def bert_pairs(pairs, e, device, offline):
    import bert_score
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download

    path = (
        Path(bert_score.__file__).parent
        / "rescale_baseline"
        / "en"
        / (e["bert_model"] + ".tsv")
    )
    with path.open(encoding="utf8") as f:
        baseline = float(
            next(
                r["F"] for r in csv.DictReader(f) if int(r["LAYER"]) == e["bert_layer"]
            )
        )
    model = snapshot_download(
        e["bert_model"],
        revision=e["bert_revision"],
        max_workers=1,
        local_files_only=offline,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer*.json",
            "merges.txt",
            "vocab.json",
        ],
    )
    scorer = BERTScorer(
        model_type=model,
        num_layers=e["bert_layer"],
        device=device,
        lang="en",
        rescale_with_baseline=False,
        baseline_path=str(path),
        batch_size=8,
    )
    scores = (
        scorer.score(*map(list, zip(*pairs)), batch_size=8)[2].tolist() if pairs else []
    )
    return [(f, (f - baseline) / (1 - baseline)) for f in scores], dict(
        backend="bert-score",
        baseline_sha256=sha(path),
        english_baseline_f1=baseline,
        model=e["bert_model"],
        revision=e["bert_revision"],
        layer=e["bert_layer"],
    )


def score_options(c):
    return {k: v for k, v in c["evaluation"].items() if not k.startswith("ppl_")}


def scored_dir(dest, c, m):
    return (
        dest
        / "scores"
        / digest(
            [
                score_options(c),
                m["pilot"],
                code("scoring"),
                sha(dest / "predictions.jsonl"),
            ]
        )[:16]
    )


def summarize(rows):
    keys = (
        "bert_f1",
        "bert_f1_rescaled",
        "length_tokens",
        "length_words",
        "repeat_tokens",
        "repeat_words",
        "empty_rate",
        "eos_rate",
        "limit_rate",
    )
    metrics = ["direct_qa"] + [mode + "_" + k for mode in MODES for k in keys]
    result = {}
    for name, group in groups(rows):
        counts = {}
        means = {}
        for key in metrics:
            xs = [r[key] for r in group if r.get(key) is not None]
            counts[key] = len(xs)
            means[key] = statistics.mean(xs) if xs else None
        result[name] = dict(
            expected=len(group),
            n=counts,
            missing={k: len(group) - v for k, v in counts.items()},
            means=means,
        )
    return result


def score(root, c, m, exp, epoch, device, offline=False):
    dest = directory(root, c, m, exp, epoch)
    qs = lines(root / "data/questions.jsonl")
    indexed, missing = records(dest, qs)
    if not indexed:
        raise FileNotFoundError(dest / "predictions.jsonl")
    e = score_options(c)
    pairs = {}
    for q in qs:
        for mode in MODES:
            k = q["question_id"], mode
            r = indexed.get(k)
            if r and r["finish"] != "error" and r["text"].strip():
                pairs[k] = (r["text"], q["reference"])
    if m["pilot"]:
        sims = [(float(x == y), float(x == y)) for x, y in pairs.values()]
        info = {"backend": "mock", "method": "exact_match"}
    else:
        sims, info = bert_pairs(list(pairs.values()), e, device, offline)
    mapping = dict(zip(pairs, sims, strict=True))
    out = []
    for q in qs:
        row = {k: q[k] for k in ("question_id", "subject", "domain")}
        for mode in MODES:
            k = q["question_id"], mode
            r = indexed.get(k)
            row[mode + "_finish"] = r["finish"] if r else "missing"
            if r and r["finish"] != "error":
                row.update(values(mode, r, *mapping.get(k, (0.0, 0.0)), e))
        out.append(row)
    target = scored_dir(dest, c, m)
    with locked(target):
        jsonl(target / "questions.jsonl", out)
        dump(
            target / "metrics.json",
            dict(
                settings=e,
                scorer=info,
                groups=summarize(out),
                predictions=sha(dest / "predictions.jsonl"),
                questions=sha(target / "questions.jsonl"),
                missing=len(missing),
                errors=sum(r["finish"] == "error" for r in indexed.values()),
                complete=not missing
                and all(r["finish"] != "error" for r in indexed.values()),
            ),
        )
    return target
