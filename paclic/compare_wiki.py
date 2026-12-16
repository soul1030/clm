"""Run the trusted original WikiText worker on each pinned shard, on CPU."""

import argparse
import hashlib
import json
import os
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import datasets
import pyarrow.parquet as pq
import sentencepiece as spm
import torch


class SerialPool:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def imap_unordered(self, func, items, **kwargs):
        return map(func, items)


class Block:
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def select(self, indices):
        return {"text": [self.texts[i] for i in indices]}


def build_reference(cache):
    import tokenizer

    wiki = {
        k: Block(
            pq.read_table(cache / f"wiki2-{k}-0.parquet", columns=["text"])[
                "text"
            ].to_pylist()
        )
        for k in ("train", "validation", "test")
    }
    cfg = SimpleNamespace(
        EXPERIMENT_NAME="compare_original",
        save_dir=".",
        VOCAB_SIZE=8000,
        DATASET_PATH="Salesforce/wikitext",
        DATASET_NAME="wikitext-2-raw-v1",
        CLEAN_TEXT=True,
    )

    def load(*args, split=None, **kwargs):
        return wiki[split] if split else wiki

    with (
        patch.object(datasets, "load_dataset", load),
        patch.object(
            tokenizer.mp, "get_context", return_value=SimpleNamespace(Pool=SerialPool)
        ),
        patch.object(os, "cpu_count", return_value=1),
    ):
        tokenizer._build_custom_tokenizer(cfg)
    return Path("custom_unigram_8000.model")


def compare_shards(paths, split, model):
    from dataset import _worker_process_split

    def rows():
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(4096, columns=["text"]):
                yield from batch.column(0).to_pylist()

    stream = rows()
    digest = hashlib.sha256()
    tokens = 0
    row_count = 0
    shards = 0
    while block := list(islice(stream, 4096)):
        with TemporaryDirectory(dir=".") as folder:
            args = (
                "Salesforce/wikitext",
                "wikitext",
                split,
                "text",
                0,
                len(block),
                0,
                folder,
                "unigram",
                str(model),
                3,
                True,
                8000,
            )
            with patch.object(datasets, "load_dataset", return_value=Block(block)):
                counts = _worker_process_split(args)
            length = 0
            for file in sorted(Path(folder).glob("*.pt")):
                ids = torch.load(file, map_location="cpu", weights_only=True).numpy()
                digest.update(ids.astype("<u2").tobytes())
                length += len(ids)
            if not length or length != int(counts.sum()):
                raise RuntimeError(f"Invalid worker output at {row_count}")
            tokens += length
        row_count += len(block)
        shards += 1
        if shards % 50 == 0:
            print(paths[0].name, row_count, tokens, flush=True)
    return dict(rows=row_count, shards=shards, tokens=tokens, sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--data", type=Path, default=Path("runs/paper/data"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    original, cache, folder, report = (
        p.resolve() for p in (args.original, args.cache, args.data, args.report)
    )
    sys.path.insert(0, str(original))
    torch.set_num_threads(1)
    results = {}
    cwd = Path.cwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            model = build_reference(cache)
            old, new = [
                spm.SentencePieceProcessor(model_file=str(file))
                for file in (model, folder / "shared.model")
            ]
            matches = sum(
                old.id_to_piece(i) == new.id_to_piece(i)
                and old.get_score(i) == new.get_score(i)
                for i in range(8000)
            )
            print("Matching IDs and scores", matches, flush=True)
            results["pieces_matched"] = matches
            if matches != 8000:
                raise ValueError("Unigram models differ")
            for corpus in ("wiki2", "wiki103"):
                for split in ("train", "validation"):
                    key = f"{corpus}-{split}"
                    paths = [
                        cache / f"{key}-{i}.parquet"
                        for i in range(2 if key == "wiki103-train" else 1)
                    ]
                    row = compare_shards(paths, split, model)
                    results[key] = row
                    print(key, row, flush=True)
        finally:
            os.chdir(cwd)
    failed = []
    for key, row in results.items():
        if key == "pieces_matched":
            continue
        path = folder / (key + ".bin")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        row["matched"] = (
            digest.hexdigest() == row["sha256"]
            and path.stat().st_size == row["tokens"] * 2
        )
        if not row["matched"]:
            failed.append(key)
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    if failed:
        raise ValueError(f"Different token streams: {failed}")
    print("All four WikiText streams match.")


if __name__ == "__main__":
    main()
