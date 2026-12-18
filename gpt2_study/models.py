"""元の GPT-2 語彙と重みをローカルに固定する。"""

from pathlib import Path
from .common import hashes, check_files


def fixture():
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {x: i for i, x in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = 256
    inner = Tokenizer(models.BPE(vocab, []))
    inner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    inner.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=inner, eos_token="<|endoftext|>", model_max_length=1024
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        m = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=257,
                n_layer=2,
                n_head=2,
                n_embd=16,
                n_positions=1024,
                eos_token_id=256,
                bos_token_id=256,
            )
        )
    return tok, m


def validate(tok, m, pilot):
    c = m.config
    expected = (257, 256, 2, 2, 16) if pilot else (50257, 50256, 12, 12, 768)
    if (
        len(tok),
        tok.eos_token_id,
        c.n_layer,
        c.n_head,
        c.n_embd,
    ) != expected or not tok.is_fast:
        raise ValueError("GPT-2 構成・語彙の不一致")
    if (c.vocab_size, c.eos_token_id, c.n_positions) != (
        len(tok),
        tok.eos_token_id,
        1024,
    ):
        raise ValueError("語彙・EOS・位置数の不一致")
    tied(m)


def tied(m):
    if (
        m.get_input_embeddings().weight.data_ptr()
        != m.get_output_embeddings().weight.data_ptr()
    ):
        raise ValueError("入力と出力の重みが共有されていません")


def acquire(folder, cfg, pilot, offline):
    if pilot:
        tok, m = fixture()
        revision = "fixture-v1"
    else:
        from huggingface_hub import snapshot_download
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        mc = cfg["model"]
        cache = Path(
            snapshot_download(
                mc["id"],
                revision=mc["revision"],
                max_workers=1,
                local_files_only=offline,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "tokenizer.json",
                    "vocab.json",
                    "tokenizer_config.json",
                    "merges.txt",
                    "model.safetensors",
                ],
            )
        )
        revision = cache.name
        if len(revision) != 40 or (mc["revision"] and mc["revision"] != revision):
            raise ValueError("モデルの固定 SHA を確認できません")
        tok = GPT2TokenizerFast.from_pretrained(cache, local_files_only=True)
        m = GPT2LMHeadModel.from_pretrained(cache, local_files_only=True)
    validate(tok, m, pilot)
    m.save_pretrained(folder / "model", safe_serialization=True)
    tok.save_pretrained(folder / "tokenizer")
    return tok, dict(
        id="fixture" if pilot else cfg["model"]["id"],
        revision=revision,
        vocab=len(tok),
        eos=tok.eos_token_id,
        files=hashes(folder),
    )


def tokenizer(root, meta):
    from transformers import AutoTokenizer

    folder = root / "base"
    check_files(
        folder,
        {k: v for k, v in meta["base"]["files"].items() if k.startswith("tokenizer/")},
    )
    tok = AutoTokenizer.from_pretrained(
        folder / "tokenizer", use_fast=True, local_files_only=True
    )
    if (
        len(tok) != meta["base"]["vocab"]
        or not tok.is_fast
        or tok.eos_token_id != meta["base"]["eos"]
    ):
        raise ValueError("トークナイザの不一致")
    return tok


def base_model(root, meta):
    from transformers import GPT2LMHeadModel

    check_files(root / "base", meta["base"]["files"])
    m = GPT2LMHeadModel.from_pretrained(
        root / "base/model", local_files_only=True, attn_implementation="eager"
    )
    validate(tokenizer(root, meta), m, meta["pilot"])
    return m.eval()
