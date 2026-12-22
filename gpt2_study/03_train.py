"""1回につき1条件を Base から学習する。1エントリにつき最後の EOS まで予測する。"""
import json
import math
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import GPT2LMHeadModel, get_cosine_schedule_with_warmup

from config_common import LORA_TARGETS
from config_experiment import (
    BATCH_SIZE, CONDITION, CPT_LR, FREEZE_LORA_TAGS, LORA_ALPHA, LORA_DROPOUT,
    LORA_LR, LORA_RANK, MAX_GRAD_NORM, MICRO_BATCH_SIZE, MODEL_DIR, ROOT, SEED,
    TRAIN_EPOCHS, WARMUP_RATIO, WEIGHT_DECAY,
)

assert CONDITION != "base", "base は学習前の比較用です。03 では CPT か LoRA を選んでください"
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
method, fmt = CONDITION.split("_", 1)
print("学習条件", CONDITION, "保存先", MODEL_DIR, flush=True)

# CPT は全パラメータを更新。LoRA は Attention 内の QKV と出力射影に追加。
model = GPT2LMHeadModel.from_pretrained(ROOT / "base/model", attn_implementation="eager").to(device)
eos = model.config.eos_token_id
if method == "lora":
    # single では両形式とも同じ4行を更新可能にする。元の語彙は固定。
    tag_ids = None if FREEZE_LORA_TAGS else getattr(model.config, "rdf_tag_ids", None)
    print("LoRA と一緒に学習するタグ ID", tag_ids or [])
    adapter = LoraConfig(task_type="CAUSAL_LM", r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                         target_modules=LORA_TARGETS, fan_in_fan_out=True,
                         trainable_token_indices=tag_ids)
    model = get_peft_model(model, adapter)
else:
    model.requires_grad_(True)
lr = LORA_LR if method == "lora" else CPT_LR
trainable = [p for p in model.parameters() if p.requires_grad]
print(method, fmt, "更新パラメータ数", sum(p.numel() for p in trainable), "学習率", lr)


def sequences(split):
    with (ROOT / "data" / f"{split}.jsonl").open(encoding="utf8") as f:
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
steps = math.ceil(len(train) / BATCH_SIZE) * TRAIN_EPOCHS
optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=WEIGHT_DECAY)
scheduler = get_cosine_schedule_with_warmup(optimizer, int(WARMUP_RATIO * steps), steps)

MODEL_DIR.mkdir(parents=True)  # 新しい条件の保存先を作る。既存の学習結果は上書きしない。
with (MODEL_DIR / "epochs.jsonl").open("w") as log:
    for epoch in range(1, TRAIN_EPOCHS + 1):
        start = time.monotonic()
        order = train.copy()
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        total_loss = 0
        for i in range(0, len(order), BATCH_SIZE):
            batch = order[i:i + BATCH_SIZE]
            # 実効バッチ全体の予測数で割り、マイクロバッチごとに勾配を加算してから1回更新。
            targets = sum(len(s) - 1 for s in batch)
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(batch), MICRO_BATCH_SIZE):
                loss = summed_nll(batch[j:j + MICRO_BATCH_SIZE])
                (loss / targets).backward()
                total_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            dev_loss = sum(summed_nll(dev[i:i + MICRO_BATCH_SIZE]).item() for i in range(0, len(dev), MICRO_BATCH_SIZE))
        record = dict(epoch=epoch, train_loss=total_loss / sum(len(s) - 1 for s in train),
                      dev_loss=dev_loss / sum(len(s) - 1 for s in dev),
                      seconds=round(time.monotonic() - start, 2))
        print(record, flush=True)
        print(json.dumps(record), file=log, flush=True)
        checkpoint = MODEL_DIR / "checkpoints" / f"epoch_{epoch}"
        model.save_pretrained(checkpoint)
        print(checkpoint)
