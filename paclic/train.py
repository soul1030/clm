"""Single-device training with an aligned, frozen SLM reference."""

import contextlib
import json
import math
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from plan import HERE
from model import LanguageModel
from data import sha, dump


def initialize(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def model_file(c):
    return Path(c.save_dir) / "checkpoint_final.pt"


def save(payload, path):
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_model(c, device):
    obj = torch.load(model_file(c), map_location="cpu", weights_only=True)
    if (
        obj["step"] != c.MAX_STEPS
        or obj["config"]["EXPERIMENT_NAME"] != c.EXPERIMENT_NAME
    ):
        raise ValueError(f"Incomplete checkpoint in {c.save_dir}")
    m = LanguageModel(c, c.VOCAB_SIZE)
    m.load_state_dict(obj["model_state"], strict=True)
    return m.to(device).eval()


def read_stream(root, name):
    return np.memmap(root / "data" / (name + ".bin"), mode="r", dtype="<u2")


def streams(root, c):
    if c.STAGE == "reference":
        return [read_stream(root, "wiki2-train")], read_stream(root, "wiki2-validation")
    if c.STAGE == "base":
        return [read_stream(root, "wiki103-train")], read_stream(
            root, "wiki103-validation"
        )
    return [
        read_stream(root, c.CORPUS + "-train"),
        read_stream(root, "wiki103-train"),
    ], read_stream(root, c.CORPUS + "-dev")


def web_count(total, n):
    """Cumulative number of same-length WebNLG samples. Avoid per-step rounding drift."""
    if n is None:
        return 0
    return (2 * total + 1 + n) // (2 * (1 + n))


def fetch(streams, c, step):
    size, length = c.active_eff_batch, c.TRAIN_LENGTH
    rng = np.random.default_rng(np.random.SeedSequence([c.SEED, step]))
    total = (step + 1) * size
    num = web_count(total, c.N) - web_count(total - size, c.N)
    sizes = [size] if c.N is None else [num, size - num]
    result = np.empty((size, length + 1), dtype=np.int64)
    start = 0
    for stream, b in zip(streams, sizes):
        if b:
            # Each input predicts length targets entirely inside one source.
            indices = rng.integers(len(stream) - length, size=b)
            result[start : start + b] = stream[indices[:, None] + np.arange(length + 1)]
            start += b
    rng.shuffle(result)
    return torch.from_numpy(result), num


def selection_mask(loss, ref, fraction):
    # Original trainer includes ties at the quantile boundary.
    delta = (loss.detach() - ref).float()
    return delta >= torch.quantile(delta, 1.0 - fraction)


def training_loss(model, ref, x, y, c, device):
    mask = None
    if ref is not None and c.SLM_KEEP_RATIO < 1:
        # Rank in eval mode so dropout does not perturb the selection.
        with torch.no_grad():
            model.eval()
            try:
                scores = token_loss(model, x, y, device)
                baseline = token_loss(ref, x, y, device)
                mask = selection_mask(scores, baseline, c.SLM_KEEP_RATIO)
            finally:
                model.train()
    with amp(device):
        logits = model(x)[0].flatten(0, 1)
        targets = y.flatten()
        if mask is not None:
            logits, targets = logits[mask], targets[mask]
        return F.cross_entropy(
            logits, targets, ignore_index=0, label_smoothing=c.LABEL_SMOOTHING
        )


def amp(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def token_loss(m, x, y, device):
    with amp(device):
        logits = m(x)[0]
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")


@torch.no_grad()
def validate(m, stream, c, device):
    m.eval()
    L = c.TRAIN_LENGTH
    losses = []
    for i in np.linspace(0, len(stream) - L - 1, 2 if c.PILOT else 16, dtype=int):
        t = torch.from_numpy(stream[i : i + L + 1].astype(np.int64)).to(device)[None]
        losses.append(token_loss(m, t[:, :-1], t[:, 1:], device).mean())
    m.train()
    return torch.stack(losses).mean().item()


def train_one(root, c, runs, device, manifest_sha, snapshot):
    out = Path(c.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "resume.pt"
    final = model_file(c)
    before = [model_file(runs[1])] if c.STAGE == "continued" else []
    if c.USE_SLM:
        before.append(model_file(runs[0]))
    record = {
        "config": vars(c),
        "input_manifest": manifest_sha,
        "parents": {p.parent.name: sha(p) for p in before},
        "code": {
            s: sha(HERE / s)
            for s in [
                "train.py",
                "plan.py",
                "iroha/model.py",
                "iroha/layers.py",
                "iroha/config.py",
            ]
        },
        "torch": str(torch.__version__),
        "device": str(device),
        "precision": "bf16"
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else "fp32",
    }
    signature = out / "run.json"
    if signature.exists():
        if json.loads(signature.read_text()) != json.loads(json.dumps(record)):
            prior = json.loads(signature.read_text())
            current = json.loads(json.dumps(record))
            diff = [
                key
                for key in sorted(set(prior) | set(current))
                if prior.get(key) != current.get(key)
            ]
            if "config" in diff:
                old, new = prior["config"], current["config"]
                diff.extend(
                    f"config.{key}"
                    for key in sorted(set(old) | set(new))
                    if old.get(key) != new.get(key)
                )
            raise ValueError(
                f"Different run settings in {out}: {diff}. Choose a new --root."
            )
    elif final.exists() or last.exists():
        raise ValueError(f"Unidentified weights in {out}")
    else:
        dump(signature, record)
    if final.exists():
        if (out / "complete.json").exists() and sha(final) == json.loads(
            (out / "complete.json").read_text()
        )["sha256"]:
            print("Already trained:", c.EXPERIMENT_NAME)
            return
        raise ValueError("Unverified final checkpoint: " + str(final))
    c.save_config()
    initialize(c.SEED)
    train, val = streams(root, c)
    ref = load_model(runs[0], device) if c.USE_SLM else None
    # Every run starts with the plain 8,000 tokens.
    m = LanguageModel(c, runs[0].VOCAB_SIZE)
    if c.STAGE == "continued":
        base = torch.load(model_file(runs[1]), map_location="cpu", weights_only=True)
        m.load_state_dict(base["model_state"], strict=True)
        del base
        # RDF conditions have six more symbols. They start at the mean embedding, in the
        # reference too, so that SLM can compare both models on the same tokens.
        m.resize_token_embeddings(c.VOCAB_SIZE)
        if ref is not None:
            ref.resize_token_embeddings(c.VOCAB_SIZE)
    if ref is not None:
        ref.requires_grad_(False)
    m = m.to(device).train()
    opt = torch.optim.AdamW(
        m.parameters(),
        lr=c.active_lr,
        betas=c.OPTIMIZER_BETAS,
        weight_decay=c.WEIGHT_DECAY,
    )
    done = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        m.load_state_dict(state["model_state"], strict=True)
        opt.load_state_dict(state["optimizer_state"])
        done = state["step"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    print(c.EXPERIMENT_NAME, "start", done, "target", c.MAX_STEPS, flush=True)
    block_losses = []
    for step in range(done, c.MAX_STEPS):
        # Shared code uses cosine decay; table LR is interpreted as peak LR.
        warm = c.WARMUP_STEPS
        factor = (
            max(0.01, step / max(1, warm))
            if step < warm
            else max(
                0.01,
                0.5
                * (1 + math.cos(math.pi * (step - warm) / max(1, c.MAX_STEPS - warm))),
            )
        )
        for g in opt.param_groups:
            g["lr"] = factor * c.active_lr
        opt.zero_grad(set_to_none=True)
        batch, num = fetch(train, c, step)
        total = 0.0
        for micro in batch.split(c.device_batch_size):
            ids = micro.to(device)
            x, y = ids[:, :-1], ids[:, 1:]
            loss = training_loss(m, ref, x, y, c, device) / c.accumulation_steps
            loss.backward()
            total = total + loss.detach()
            del loss
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        block_losses.append(total.item())
        k = step + 1
        if k % 50 == 0:
            print(c.EXPERIMENT_NAME, k, "loss", round(block_losses[-1], 5), flush=True)
        if snapshot and k % snapshot == 0 and k < c.MAX_STEPS:
            save(
                {"step": k, "config": vars(c), "model_state": m.state_dict()},
                out / f"step_{k:06d}.pt",
            )
        if k % c.EVAL_STEPS and k != c.MAX_STEPS:
            continue
        web = web_count(k * c.active_eff_batch, c.N)
        info = {
            "step": k,
            "train_loss": sum(block_losses) / len(block_losses),
            "check_loss": validate(m, val, c, device),
            "lr": factor * c.active_lr,
            "web_targets": web * c.TRAIN_LENGTH,
            "wiki_targets": (k * c.active_eff_batch - web) * c.TRAIN_LENGTH,
            "slm": ref is not None,
        }
        block_losses.clear()
        print(info, flush=True)
        dump(out / f"metrics_{k:06d}.json", info)
        payload = {"step": k, "model_state": m.state_dict(), "config": vars(c)}
        if k < c.MAX_STEPS:
            save(
                dict(
                    payload,
                    optimizer_state=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()
                    if device.type == "cuda"
                    else None,
                ),
                last,
            )
        else:
            save(payload, final)
            dump(out / "complete.json", dict(info, sha256=sha(final)))
            last.unlink(missing_ok=True)


def train(root, runs, device, snapshot):
    digest = sha(root / "data" / "manifest.json")
    for c in runs:
        train_one(root, c, runs, device, digest, snapshot)
