import math
import re
import yaml
from .common import HERE, PAIRS, read


def require(ok, key):
    if not ok:
        raise ValueError(f"設定値を確認してください {key}")


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def parse(path, name):
    default = yaml.safe_load(read(HERE / "configs" / (name + ".yaml")))
    if path is None:
        return default

    # 既定の辞書を型と変更可能なキーの基準にする。
    def overlay(dest, src, prefix):
        require(isinstance(src, dict), prefix)
        for k, v in src.items():
            key = prefix + "." + str(k)
            require(k in dest, key)
            old = dest[k]
            if isinstance(old, dict):
                overlay(old, v, key)
            else:
                require(
                    old is None
                    or (number(v) if type(old) is float else type(old) is type(v)),
                    key,
                )
                dest[k] = v

    overlay(default, yaml.safe_load(read(path)), name)
    return default


def study(path=None):
    c = parse(path, "study")
    defaults = parse(None, "study")
    t, g, adapter, e = (c[k] for k in ("training", "generation", "lora", "evaluation"))
    for section, keys in dict(
        data=defaults["data"],
        analysis=defaults["analysis"],
        model=["id", "context"],
        training=["label_smoothing", "optimizer", "scheduler"],
        generation=[
            "do_sample",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "no_repeat_ngram_size",
        ],
        lora=["bias", "target_modules", "fan_in_fan_out"],
        evaluation=["bert_model", "bert_layer", "bert_revision"],
    ).items():
        for k in keys:
            require(c[section][k] == defaults[section][k], f"{section}.{k}")
    rev = c["model"]["revision"]
    require(
        rev is None or isinstance(rev, str) and re.fullmatch("[0-9a-f]{40}", rev),
        "revision",
    )
    for k in (
        "epochs",
        "micro_batch",
        "gradient_accumulation",
        "resume_every_updates",
        "max_grad_norm",
        "lr_full",
        "lr_lora",
    ):
        require(number(t[k]) and t[k] > 0, k)
    snap = t["snapshot_every_updates"]
    require(snap is None or type(snap) is int and snap > 0, "snapshot_every_updates")
    require(
        t["micro_batch"] * t["gradient_accumulation"] == t["effective_batch_entries"],
        "effective_batch_entries",
    )
    require(
        0 <= t["seed"] < 2**32
        and 0 <= t["warmup_ratio"] < 1
        and t["weight_decay"] >= 0,
        "seed/warmup_ratio/weight_decay",
    )
    for k in ("save_epochs", "comparison_epochs"):
        xs = t[k]
        require(
            xs
            and all(type(x) is int and 1 <= x <= t["epochs"] for x in xs)
            and xs == sorted(set(xs)),
            k,
        )
    require(
        set(t["comparison_epochs"] + [t["epochs"]]) <= set(t["save_epochs"]),
        "save_epochs",
    )
    require(t["precision"] in ("auto", "fp32", "bf16"), "precision")
    require(
        adapter["r"] > 0 and adapter["alpha"] > 0 and 0 <= adapter["dropout"] < 1,
        "lora",
    )
    for mode, shots in [("direct", 4), ("raw", 0)]:
        d = g[mode]
        require(
            d["shots"] == shots
            and 0 < d["max_new_tokens"] < 1024
            and d["temperature"] > 0,
            mode,
        )
    require(0 < g["top_p"] <= 1 and 0 < g["top_k"] <= 50257, "top_p/top_k")
    require(
        0 < e["ppl_stride"] < e["ppl_context"] <= 1024
        and e["tau"] >= 0
        and e["gamma"] >= 0,
        "evaluation",
    )
    return c


def judge_settings(path=None):
    j = parse(path, "judge")
    require(
        j["backend"] in ("mock", "api", "local") and j["swap_order"],
        "backend/swap_order",
    )
    require(
        j["pairs"] == [list(p) for p in PAIRS] and j["prompt_version"] == "qa_pair_v1",
        "pairs/prompt_version",
    )
    if j["backend"] != "mock":
        for k in ("model_id", "revision"):
            require(
                type(j[k]) is str
                and j[k].strip()
                and "://" not in j[k]
                and "?" not in j[k],
                k,
            )
    for k in ("api_base_env", "api_key_env"):
        require(re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", j[k]), k)
    require(
        j["api_token_field"] in ("max_tokens", "max_completion_tokens"),
        "api_token_field",
    )
    require(j["send_temperature"] or j["backend"] == "api", "send_temperature")
    for k in (
        "temperature",
        "max_output_tokens",
        "max_concurrency",
        "retries",
        "timeout_seconds",
    ):
        require(
            number(j[k]) and j[k] >= (0 if k in ("temperature", "retries") else 1), k
        )
    for k in ("input_usd_per_million", "output_usd_per_million"):
        require(j[k] is None or number(j[k]) and j[k] >= 0, k)
    return j


def miniature(cfg):
    from copy import deepcopy

    c = deepcopy(cfg)
    c["training"].update(
        epochs=2,
        save_epochs=[1, 2],
        comparison_epochs=[1, 2],
        effective_batch_entries=4,
        micro_batch=2,
        gradient_accumulation=2,
        resume_every_updates=1,
    )
    c["analysis"].update(hidden_layers=[1, 2], attention_heads=2)
    c["evaluation"].update(ppl_context=32, ppl_stride=16)
    c["generation"]["direct"]["max_new_tokens"] = 4
    c["generation"]["raw"]["max_new_tokens"] = 5
    return c
