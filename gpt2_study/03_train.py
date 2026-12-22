"""1回につき1条件を Base から学習する。1エントリにつき最後の EOS まで予測する。"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import GPT2LMHeadModel, get_cosine_schedule_with_warmup

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("experiment", choices=["cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi"])
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--freeze-lora-tags", action="store_true",
                    help="LoRA で追加タグの埋め込みを固定し、Attention の LoRA だけを更新")
args = parser.parse_args()

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
method, fmt = args.experiment.split("_", 1)
out = args.root / "models" / args.experiment / f"seed_{args.seed}"

# CPT は全パラメータを更新。LoRA は Attention 内の QKV と出力射影に追加。
model = GPT2LMHeadModel.from_pretrained(args.root / "base/model", attn_implementation="eager").to(device)
eos = model.config.eos_token_id
if method == "lora":
    # single では両形式とも同じ4行を更新可能にする。元の語彙は固定。
    tag_ids = None if args.freeze_lora_tags else getattr(model.config, "rdf_tag_ids", None)
    print("LoRA と一緒に学習するタグ ID", tag_ids or [])
    adapter = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05,
                         target_modules=["c_attn", "attn.c_proj"], fan_in_fan_out=True,
                         trainable_token_indices=tag_ids)
    model = get_peft_model(model, adapter)
else:
    model.requires_grad_(True)
lr = 1e-4 if method == "lora" else 2e-5
trainable = [p for p in model.parameters() if p.requires_grad]
print(method, fmt, "更新パラメータ数", sum(p.numel() for p in trainable), "学習率", lr)


def sequences(split):
    with (args.root / "data" / f"{split}.jsonl").open(encoding="utf8") as f:
        return [json.loads(line)["ids"][fmt] for line in f]


def summed_nll(seqs):
    # 右パディングだけを -100 にする。実際の文末 EOS は損失に含める。
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s) for s in seqs], batch_first=True, padding_value=eos
    ).to(device)
    lengths = torch.tensor([len(s) for s in seqs], device=device)
    mask = torch.arange(x.size(1), device=device)[None, :] < lengths[:, None]
    labels = x.masked_fill(~mask, -100)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(x, attention_mask=mask.long(), use_cache=False).logits
    # 位置 t の出力で位置 t+1 を当てる。
    return F.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                           labels[:, 1:].flatten(), reduction="sum")


train, dev = sequences("train"), sequences("dev")
batch_size, micro = 16, 2
steps = math.ceil(len(train) / batch_size) * args.epochs
optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * steps), steps)

out.mkdir(parents=True)  # 新しい条件の保存先を作る。既存の学習結果は上書きしない。
with (out / "epochs.jsonl").open("w") as log:
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        order = train.copy()
        random.Random(args.seed + epoch).shuffle(order)
        model.train()
        total_loss = 0
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            # 16件全体の予測数で割り、2件ずつ勾配を加算してから1回更新。
            targets = sum(len(s) - 1 for s in batch)
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(batch), micro):
                loss = summed_nll(batch[j:j + micro])
                (loss / targets).backward()
                total_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            dev_loss = sum(summed_nll(dev[i:i + micro]).item() for i in range(0, len(dev), micro))
        record = dict(epoch=epoch, train_loss=total_loss / sum(len(s) - 1 for s in train),
                      dev_loss=dev_loss / sum(len(s) - 1 for s in dev),
                      seconds=round(time.monotonic() - start, 2))
        print(record, flush=True)
        print(json.dumps(record), file=log, flush=True)
        checkpoint = out / "checkpoints" / f"epoch_{epoch}"
        model.save_pretrained(checkpoint)
        print(checkpoint)
