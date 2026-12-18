import math
from .common import code, digest, dump, load, locked, model_key


def windows(n, context, stride):
    if not 0 < stride < context or n < 2:
        raise ValueError("窓・系列長")
    first = 1
    for start in range(0, n, stride):
        end = min(n, start + context)
        yield start, end, first
        first = end
        if end == n:
            break


def compute(ids, context, stride, logits):
    import torch

    loss = 0.0
    size = 0
    for start, end, first in windows(len(ids), context, stride):
        z = logits(ids[start:end])[0, first - start - 1 : -1].float()
        y = torch.tensor(ids[first:end], device=z.device)
        loss += torch.nn.functional.cross_entropy(z, y, reduction="sum").item()
        size += len(y)
    if size != len(ids) - 1 or not math.isfinite(loss):
        raise ValueError("PPL の予測位置または損失が不正です")
    return dict(nll=loss, targets=size, ppl=math.exp(loss / size))


def ppl_path(root, c, m, exp, epoch):
    e = c["evaluation"]
    tag = digest(
        [
            m["files"]["wiki.json"],
            m["base"],
            e["ppl_context"],
            e["ppl_stride"],
            code("perplexity", "models"),
        ]
    )
    return (
        root
        / "evaluation"
        / ("ppl_" + tag[:16])
        / model_key(c, exp, epoch)
        / "perplexity.json"
    )


def ppl(root, c, m, exp, epoch, device):
    import torch
    from .training import checkpoint_info, load_model

    e = c["evaluation"]
    dest = ppl_path(root, c, m, exp, epoch)
    base = ppl_path(root, c, m, "base", epoch)
    if exp != "base" and not base.exists():
        ppl(root, c, m, "base", epoch, device)
    with locked(dest.parent):
        ck = checkpoint_info(root, c, m, exp, epoch)[1]
        if dest.exists() and load(dest)["weights"] == ck:
            return load(dest)
        model = load_model(root, c, m, exp, epoch, device)

        def logits(ids):
            return model(torch.tensor([ids], device=device), use_cache=False).logits

        with torch.inference_mode():
            result = compute(
                load(root / "data/wiki.json"), e["ppl_context"], e["ppl_stride"], logits
            )
        baseline = load(base)["ppl"] if exp != "base" else result["ppl"]
        result.update(
            weights=ck,
            context=e["ppl_context"],
            stride=e["ppl_stride"],
            delta_ppl_pct=100 * (result["ppl"] / baseline - 1),
        )
        dump(dest, result)
        return result
