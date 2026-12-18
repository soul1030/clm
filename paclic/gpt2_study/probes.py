"""全条件共通の入力を使い、残差出力と選択した query 行だけを持ち帰る。"""

import re
import numpy as np
import torch
from .common import (
    atomic,
    code,
    digest,
    dump,
    hashes,
    lines,
    load,
    locked,
    model_key,
    signature,
)
from .generation import prompts
from .models import tokenizer

PROBES = ("qa_prompt", "rdf_probe", "gold_prefix")


def probe_path(root, c, m, probe, exp, epoch):
    tag = digest(
        [
            probe,
            c["analysis"],
            m["files"],
            m["base"],
            code("probes", "models", "generation"),
        ]
    )[:16]
    return root / "analysis" / (probe + "_" + tag) / model_key(c, exp, epoch)


def inputs(root, tok, probe):
    if probe == "rdf_probe":
        for row in lines(root / "data/dev.jsonl"):
            text = row["text"]["rdf_multi"].rsplit(" <text> ", 1)[0] + " <text>"
            yield dict(id=row["entry_id"], domain="dev", subject="webnlg", text=text)
        return
    shots = load(root / "data/shots.json")
    for q in lines(root / "data/questions.jsonl"):
        text = prompts(q, shots, "direct")
        start = len(text) - len("\nAnswer:") - len(q["question"])
        if probe == "gold_prefix":
            # 先頭半分の文字列。境界で GPT-2 BPE が変わるため全体を一度だけ符号化する。
            text += " " + q["reference"][: max(1, len(q["reference"]) // 2)]
        yield dict(
            id=q["question_id"],
            domain=q["domain"],
            subject=q["subject"],
            text=text,
            span=(start, start + len(q["question"])),
        )


def overlap(offsets, spans):
    return [
        i
        for i, (a, b) in enumerate(offsets)
        if a < b and any(a < y and b > x for x, y in spans)
    ]


def encode_probe(row, tok, rdf):
    text = row["text"]
    encoded = tok(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    ids = encoded["input_ids"]
    if not 2 <= len(ids) <= 1024:
        raise ValueError(f"解析入力長 {row['id']} {len(ids)}")
    query = len(ids) - 1
    keys = list(range(query if rdf else query + 1))
    offsets = encoded["offset_mapping"]
    tags = []
    facts = []
    if rdf:
        tags = overlap(
            offsets, [t.span() for t in re.finditer(r"</?(?:triples|text)>", text)]
        )
        facts = overlap(offsets, [(len("<triples> "), text.rindex(" </triples>"))])
    questions = overlap(offsets, [row["span"]]) if "span" in row else []
    if not rdf and not questions:
        raise ValueError("設問部分が空です " + row["id"])
    return dict(
        id=row["id"],
        domain=row["domain"],
        subject=row["subject"],
        ids=ids,
        mask=encoded["attention_mask"],
        query=query,
        keys=keys,
        tags=sorted(set(tags) & set(keys)),
        facts=sorted((set(facts) - set(tags)) & set(keys)),
        question=questions,
    )


@torch.inference_mode()
def measure(model, row, device, c):
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    blocks = core.transformer.h
    layers = len(c["analysis"]["hidden_layers"])
    heads = c["analysis"]["attention_heads"]
    if len(blocks) != layers:
        raise ValueError("層数不一致")
    xs = []
    means = []

    def hook(module, inputs, output):
        states = output[0] if isinstance(output, tuple) else output
        xs.append(states[0, row["query"]].float().cpu())
        if row["question"]:
            means.append(states[0, row["question"]].float().mean(0).cpu())

    handles = [b.register_forward_hook(hook) for b in blocks]
    try:
        x = torch.tensor([row["ids"]], device=device)
        mask = torch.tensor([row["mask"]], device=device)
        y = model(
            x,
            attention_mask=mask,
            use_cache=False,
            output_attentions=True,
            return_dict=True,
        )
    finally:
        for h in handles:
            h.remove()
    if len(xs) != layers or not y.attentions or len(y.attentions) != layers:
        raise ValueError("残差または Attention がありません")
    att = []
    for a in y.attentions:
        if (
            a is None
            or a.shape != (1, heads, x.size(1), x.size(1))
            or not torch.isfinite(a).all()
        ):
            raise ValueError("Attention の形状または有限性")
        p = a[0, :, row["query"], row["keys"]].float()
        mass = p.sum(-1, keepdim=True)
        if (mass <= 0).any() or (p < 0).any():
            raise ValueError("Attention 質量の不一致")
        att.append((p / mass).cpu())
    hidden = torch.stack(xs).numpy()
    if hidden.shape != (layers, core.config.n_embd) or not np.isfinite(hidden).all():
        raise ValueError("隠れ状態の不一致")
    return (
        hidden,
        torch.stack(means).numpy() if means else None,
        torch.stack(att).numpy(),
    )


def extract(root, c, m, exp, epoch, device, probe):
    from .training import load_model, checkpoint_info

    tok = tokenizer(root, m)
    rows = [
        encode_probe(r, tok, probe == "rdf_probe") for r in inputs(root, tok, probe)
    ]
    dest = probe_path(root, c, m, probe, exp, epoch)
    with locked(dest):
        signature(
            dest / "settings.json",
            dict(
                input_hash=digest(rows),
                weights=checkpoint_info(root, c, m, exp, epoch)[1],
                probe=probe,
                hook="transformer.h[i] output before ln_f",
                backend="eager",
                count=len(rows),
            ),
        )
        model = load_model(root, c, m, exp, epoch, device)
        hidden = []
        means = []
        data = dest / "features"
        for i, row in enumerate(rows):
            h, mean, attention = measure(model, row, device, c)
            hidden.append(h)
            if mean is not None:
                means.append(mean)
            with atomic(data / f"{i}.npy") as p:
                with p.open("wb") as f:
                    np.save(f, attention)
        with atomic(data / "hidden.npz") as p:
            with p.open("wb") as f:
                np.savez(f, hidden=hidden, question_mean=means)
        dump(data / "inputs.json", rows)
        dump(dest / "complete.json", hashes(data))
    return dest
