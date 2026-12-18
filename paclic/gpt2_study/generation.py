"""質問文だけを入力に使う。全条件で通番を固定する。"""

from .common import (
    MODES,
    code,
    digest,
    dump,
    jsonl,
    lines,
    load,
    locked,
    model_key,
    sha,
    signature,
)
from .models import tokenizer


def protocol(c, m):
    return (
        "qa_"
        + digest(
            [
                m["files"]["questions.jsonl"],
                m["files"]["shots.json"],
                m["base"],
                c["generation"],
                code("generation", "models"),
                c["training"]["seed"],
            ]
        )[:16]
    )


def directory(root, c, m, exp, epoch):
    return root / "evaluation" / protocol(c, m) / model_key(c, exp, epoch)


def prompts(q, shots, mode):
    if mode == "raw":
        return q["question"]
    if len(shots) != 4:
        raise ValueError("4-shot")
    prefix = "".join(f"Question: {s['q']}\nAnswer: {s['a']}\n\n" for s in shots)
    return prefix + f"Question: {q['question']}\nAnswer:"


def index_records(rows, questions):
    expected = {(q["question_id"], mode) for q in questions for mode in MODES}
    result = {}
    for r in rows:
        key = (r["question_id"], r["mode"])
        if key not in expected or key in result:
            raise ValueError(f"重複または対象外 {key}")
        if r["finish"] not in ("eos", "limit", "error"):
            raise ValueError("終了理由の不一致")
        result[key] = r
    return result, expected - result.keys()


def records(dest, questions):
    path = dest / "predictions.jsonl"
    if not path.is_file():
        return {}, set((q["question_id"], mode) for q in questions for mode in MODES)
    info = load(dest / "generation.json")
    if sha(path) != info["sha256"] or info["model_key"] != dest.name:
        raise ValueError("生成物の不一致 " + str(path))
    return index_records(lines(path), questions)


def generate(root, c, m, exp, epoch, device, *, dev=False):
    import torch
    from .training import checkpoint_info, load_model

    if dev:
        from .development import questions

        qs = questions()
        tag = digest([qs, protocol(c, m), code("development")])[:16]
        dest = root / "development" / tag / model_key(c, exp, epoch)
    else:
        dest = directory(root, c, m, exp, epoch)
        qs = lines(root / "data/questions.jsonl")
    g = c["generation"]
    ref = checkpoint_info(root, c, m, exp, epoch)[1]
    with locked(dest):
        signature(
            dest / "settings.json",
            dict(model_key=dest.name, weights=ref, manifest=digest(m), generation=g),
        )
        path = dest / "predictions.jsonl"
        # index のない中断ファイルは再計算する。
        prior, missing = (
            records(dest, qs) if (dest / "generation.json").exists() else ({}, True)
        )
        if not missing and all(r["finish"] != "error" for r in prior.values()):
            return dest
        model = load_model(root, c, m, exp, epoch, device)
        tok = tokenizer(root, m)
        shots = load(root / "data/shots.json")
        output = []
        for q in qs:
            for mode in MODES:
                key = q["question_id"], mode
                if key in prior and prior[key]["finish"] != "error":
                    output.append(prior[key])
                    continue
                seed = c["training"]["seed"] + 2 * q["index"] + int(mode == "direct")
                prompt = prompts(q, shots, mode)
                row = dict(
                    experiment=exp,
                    checkpoint="pretrained" if exp == "base" else f"epoch_{epoch}",
                    question_id=q["question_id"],
                    mode=mode,
                    prompt_hash=digest(prompt),
                    seed=seed,
                )
                opts = g[mode]
                ids = tok.encode(prompt, add_special_tokens=False, verbose=False)
                try:
                    if (
                        not ids
                        or len(ids) + opts["max_new_tokens"] > c["model"]["context"]
                    ):
                        raise ValueError(f"入力長超過 {key} ({len(ids)})")
                    torch.manual_seed(seed)
                    x = torch.tensor([ids], device=device)
                    with torch.inference_mode():
                        y = model.generate(
                            input_ids=x,
                            attention_mask=torch.ones_like(x),
                            use_cache=True,
                            max_new_tokens=opts["max_new_tokens"],
                            temperature=opts["temperature"],
                            do_sample=True,
                            top_k=g["top_k"],
                            top_p=g["top_p"],
                            pad_token_id=tok.eos_token_id,
                            eos_token_id=tok.eos_token_id,
                            repetition_penalty=1.0,
                            no_repeat_ngram_size=0,
                        )
                    new = y[0, len(ids) :].tolist()
                    eos = bool(new and new[-1] == tok.eos_token_id)
                    if eos:
                        new.pop()
                    row.update(
                        token_ids=new,
                        text=tok.decode(new, clean_up_tokenization_spaces=False),
                        finish="eos" if eos else "limit",
                        error=None,
                    )
                except (RuntimeError, ValueError) as exc:
                    row.update(
                        token_ids=None, text=None, finish="error", error=f"{key} {exc}"
                    )
                    print("生成失敗", key, str(exc)[:120], flush=True)
                output.append(row)
        jsonl(path, output)
        errors = sum(r["finish"] == "error" for r in output)
        dump(
            dest / "generation.json",
            dict(
                sha256=sha(path),
                model_key=dest.name,
                weights=ref,
                count=len(output),
                errors=errors,
                complete=not errors,
            ),
        )
        return dest
