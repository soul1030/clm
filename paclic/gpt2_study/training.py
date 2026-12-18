"""条件単位の学習。途中再開と解析用チェックポイントは独立に保存する。"""

import contextlib
import math
import random
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import GPT2LMHeadModel, get_cosine_schedule_with_warmup
from .common import (
    EXPS,
    atomic,
    check_files,
    code,
    digest,
    dump,
    environment,
    hashes,
    jsonl,
    lines,
    load,
    locked,
    model_dir,
    signature,
)
from .dataset import batches, pad
from .models import base_model, tied


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(cuda):
    name, arr, *tail = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, arr.tolist(), *tail),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if cuda else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    name, arr, *tail = state["numpy"]
    np.random.set_state((name, np.array(arr, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def initialize(root, c, meta, exp, device):
    if exp not in EXPS[1:]:
        raise ValueError("E0 は評価専用です")
    m = base_model(root, meta).to(device).eval()
    attention = []
    total = sum(p.numel() for p in m.parameters())
    target = total
    if exp.startswith("lora"):
        adapter = c["lora"]
        d, h = m.config.n_embd, m.config.n_layer
        expected = {
            f"transformer.h.{i}.attn.{p}"
            for i in range(h)
            for p in ("c_attn", "c_proj")
        }
        x = torch.tensor([[0, 1, 2, 3]], device=device)
        with torch.no_grad():
            before = m(x, use_cache=False).logits
        cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=adapter["r"],
            lora_alpha=adapter["alpha"],
            lora_dropout=adapter["dropout"],
            target_modules=adapter["target_modules"],
            fan_in_fan_out=True,
            bias="none",
        )
        m = get_peft_model(m, cfg).eval()
        attention = sorted(
            k for k, v in m.get_base_model().named_modules() if hasattr(v, "lora_A")
        )
        if set(attention) != expected:
            raise ValueError(f"LoRA 対象が不正です {attention}")
        target = h * adapter["r"] * 6 * d
        with torch.no_grad():
            torch.testing.assert_close(
                m(x, use_cache=False).logits, before, atol=1e-6, rtol=1e-5
            )
        for k, v in m.named_parameters():
            if v.requires_grad != (".lora_A." in k or ".lora_B." in k):
                raise ValueError(k)
    else:
        m.requires_grad_(True)
    tied(m)
    actual = sum(p.numel() for p in m.parameters() if p.requires_grad)
    if target != actual:
        raise ValueError(f"更新数が不正です {target} / {actual}")
    return m, dict(
        target_modules=attention,
        trainable=actual,
        base_parameters=total,
        trainable_ratio=actual / sum(p.numel() for p in m.parameters()),
    )


def checkpoint_info(root, c, meta, exp, epoch):
    if exp == "base":
        return root / "base/model", digest(meta["base"])
    run = model_dir(root, c, exp)
    path = run / "checkpoints" / f"epoch_{epoch}"
    record = load(path / "index.json")
    if (
        record["base"] != digest(meta["base"])
        or record["manifest"] != digest(meta)
        or record["experiment"] != exp
        or record["name"] != path.name
        or record["seed"] != c["training"]["seed"]
    ):
        raise ValueError("チェックポイント取り違え " + str(path))
    check_files(path, record["files"])
    return path, digest(record)


def load_model(root, c, meta, exp, epoch, device):
    path, _ = checkpoint_info(root, c, meta, exp, epoch)
    if exp == "base":
        model = base_model(root, meta)
    elif exp.startswith("lora"):
        model = PeftModel.from_pretrained(
            base_model(root, meta), path, local_files_only=True, is_trainable=False
        )
    else:
        model = GPT2LMHeadModel.from_pretrained(
            path, local_files_only=True, attn_implementation="eager"
        )
    tied(model)
    return model.to(device).eval()


def store_checkpoint(m, folder, name, exp, meta, step, seed):
    target = folder / name
    ref = dict(
        base=digest(meta["base"]),
        manifest=digest(meta),
        experiment=exp,
        name=name,
        step=step,
        tokenizer={
            k: v for k, v in meta["base"]["files"].items() if k.startswith("tokenizer/")
        },
        seed=seed,
    )
    folder.mkdir(exist_ok=True, parents=True)
    if target.exists():
        old = load(target / "index.json")
        if any(old.get(k) != v for k, v in ref.items()):
            raise ValueError(f"既存チェックポイント {target}")
        check_files(target, old["files"])
        return digest(old)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "model"
        args = {"save_embedding_layers": False} if exp.startswith("lora") else {}
        m.save_pretrained(path, safe_serialization=True, **args)
        ref["files"] = hashes(path)
        dump(path / "index.json", ref)
        path.rename(target)
    return digest(ref)


def nll(m, ids, eos, device, bf16=False):
    x, mask, labels = pad(ids, eos, device)
    with (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if bf16
        else contextlib.nullcontext()
    ):
        logits = m(input_ids=x, attention_mask=mask, use_cache=False).logits
        return F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )


def accumulate(m, ids, eos, device, micro, bf16=False):
    count = sum(len(row) - 1 for row in ids)
    loss = 0.0
    for start in range(0, len(ids), micro):
        part = nll(m, ids[start : start + micro], eos, device, bf16) / count
        if not torch.isfinite(part):
            raise FloatingPointError("非有限の学習損失")
        part.backward()
        loss += part.item()
    return loss, count


@torch.no_grad()
def validate(m, rows, fmt, eos, device, micro, bf16):
    m.eval()
    ids = [r["ids"][fmt] for r in rows]
    total = sum(
        nll(m, ids[i : i + micro], eos, device, bf16).item()
        for i in range(0, len(ids), micro)
    )
    if not math.isfinite(total):
        raise FloatingPointError("非有限の dev 損失")
    return total / sum(len(s) - 1 for s in ids)


def train(root, c, meta, exp, device, resume=False, stop_at=None):
    out = model_dir(root, c, exp)
    with locked(out):
        t = c["training"]
        cuda = device == "cuda"
        bf16 = cuda and torch.cuda.is_bf16_supported() and t["precision"] != "fp32"
        if t["precision"] == "bf16" and not bf16:
            raise ValueError("BF16 非対応")
        env = environment()
        params = dict(
            training=t,
            lora=c["lora"] if exp.startswith("lora") else None,
            experiment=exp,
            manifest=digest(meta),
            base=digest(meta["base"]),
            code=code("training", "dataset", "models", "common"),
            versions={
                k: env["packages"][k]
                for k in ("torch", "transformers", "peft", "numpy", "accelerate")
            },
            device=device,
            precision="bf16" if bf16 else "fp32",
            gpu=torch.cuda.get_device_name(0) if cuda else None,
        )
        signature(out / "run.json", params)
        final = out / "complete.json"
        statefile = out / "resume.pt"
        if final.exists():
            done = load(final)
            if done["signature"] != digest(params):
                raise ValueError("完了記録の不一致")
            for ep in t["save_epochs"]:
                if (
                    checkpoint_info(root, c, meta, exp, ep)[1]
                    != done["checkpoints"][str(ep)]
                ):
                    raise ValueError("保存重みの不一致")
            print(exp, "完了済み")
            return done
        if statefile.exists() and not resume:
            raise ValueError("途中状態があります。--resume を指定してください")
        if resume and not statefile.exists():
            raise ValueError("再開状態がありません")
        dump(out / "environment.json", env)
        seed_all(t["seed"])
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        model, stats = initialize(root, c, meta, exp, device)
        print(exp, stats, flush=True)
        fmt = "rdf_multi" if "rdf" in exp else "multi"
        data, dev = (lines(root / f"data/{s}.jsonl") for s in ("train", "dev"))
        size = math.ceil(len(data) / t["effective_batch_entries"])
        total = t["epochs"] * size
        use_lora = exp.startswith("lora")
        lr = t["lr_lora" if use_lora else "lr_full"]
        opt = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=lr,
            weight_decay=t["weight_decay"],
        )
        scheduler = get_cosine_schedule_with_warmup(
            opt, math.floor(t["warmup_ratio"] * total), total
        )
        step = 0
        updates = []
        epochs = []
        saved = {}
        if resume:
            s = torch.load(statefile, map_location="cpu", weights_only=True)
            if s["signature"] != digest(params):
                raise ValueError("再開設定の不一致")
            if use_lora:
                set_peft_model_state_dict(model, s["state"])
            else:
                model.load_state_dict(s["state"])
            opt.load_state_dict(s["optimizer"])
            scheduler.load_state_dict(s["scheduler"])
            step = s["step"]
            updates, epochs, saved = s["updates"], s["epochs"], s["saved"]
            if not (
                0 < step <= total
                and s["epoch"] == step // size + 1
                and s["next_batch"] == step % size
                and [u["step"] for u in updates] == list(range(1, step + 1))
                and [e["epoch"] for e in epochs] == list(range(1, step // size + 1))
            ):
                raise ValueError("再開状態の更新番号または epoch が不一致です")
            for ep in range(1, (step - 1) // size + 2):
                for batch, u in zip(
                    batches(data, c, ep), updates[(ep - 1) * size : ep * size]
                ):
                    if u["epoch"] != ep or u["ids"] != [r["entry_id"] for r in batch]:
                        raise ValueError(f"再開状態の入力順が不一致です epoch {ep}")
                if ep <= step // size and ep in t["save_epochs"]:
                    if checkpoint_info(root, c, meta, exp, ep)[1] != saved.get(str(ep)):
                        raise ValueError(f"再開時の保存重みが不一致です epoch {ep}")
            # 状態の置換後、ログ出力前に停止した場合も更新番号を一致させる。
            jsonl(out / "updates.jsonl", updates)
            jsonl(out / "epochs.jsonl", epochs)
            restore_rng(s["rng"])
            del s
        previous = updates[-1]["seconds"] if updates else 0
        start = time.monotonic()
        eos = meta["base"]["eos"]
        for ep in range(step // size + 1, t["epochs"] + 1):
            order = batches(data, c, ep)
            for index in range(step % size, size):
                batch = order[index]
                model.train()
                opt.zero_grad(set_to_none=True)
                loss, num = accumulate(
                    model,
                    [r["ids"][fmt] for r in batch],
                    eos,
                    device,
                    t["micro_batch"],
                    bf16,
                )
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), t["max_grad_norm"], error_if_nonfinite=True
                )
                current_lr = opt.param_groups[0]["lr"]
                opt.step()
                scheduler.step()
                step += 1
                elapsed = previous + time.monotonic() - start
                updates.append(
                    dict(
                        step=step,
                        epoch=ep,
                        ids=[r["entry_id"] for r in batch],
                        targets=num,
                        loss=loss,
                        lr=current_lr,
                        grad_norm=float(norm),
                        seconds=elapsed,
                    )
                )
                snap = t["snapshot_every_updates"]
                if snap and step % snap == 0:
                    store_checkpoint(
                        model,
                        out / "checkpoints",
                        f"step_{step}",
                        exp,
                        meta,
                        step,
                        t["seed"],
                    )
                end = index + 1 == size
                if end:
                    dev_loss = validate(
                        model, dev, fmt, eos, device, t["micro_batch"], bf16
                    )
                    if ep in t["save_epochs"]:
                        saved[str(ep)] = store_checkpoint(
                            model,
                            out / "checkpoints",
                            f"epoch_{ep}",
                            exp,
                            meta,
                            step,
                            t["seed"],
                        )
                    epochs.append(
                        dict(
                            epoch=ep,
                            dev_loss=dev_loss,
                            seconds=elapsed,
                            epoch_seconds=elapsed
                            - (epochs[-1]["seconds"] if epochs else 0),
                            peak_vram_bytes=max(
                                torch.cuda.max_memory_allocated(),
                                epochs[-1]["peak_vram_bytes"] if epochs else 0,
                            )
                            if cuda
                            else None,
                            **stats,
                        )
                    )
                    print(exp, ep, step, "dev", dev_loss, flush=True)
                if end or step % t["resume_every_updates"] == 0 or step == stop_at:
                    with atomic(statefile) as f:
                        torch.save(
                            dict(
                                signature=digest(params),
                                state=get_peft_model_state_dict(
                                    model, save_embedding_layers=False
                                )
                                if use_lora
                                else model.state_dict(),
                                optimizer=opt.state_dict(),
                                scheduler=scheduler.state_dict(),
                                epoch=step // size + 1,
                                next_batch=step % size,
                                step=step,
                                rng=rng_state(cuda),
                                updates=updates,
                                epochs=epochs,
                                saved=saved,
                            ),
                            f,
                        )
                    jsonl(out / "updates.jsonl", updates)
                    jsonl(out / "epochs.jsonl", epochs)
                    if step == stop_at:
                        return None
        result = dict(
            signature=digest(params),
            checkpoints=saved,
            steps=step,
            targets=sum(u["targets"] for u in updates),
            seconds=epochs[-1]["seconds"],
            peak_vram_bytes=epochs[-1]["peak_vram_bytes"],
            **stats,
        )
        dump(final, result)
        statefile.unlink(missing_ok=True)
        return result
