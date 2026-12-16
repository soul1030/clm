"""Pinned sources, tokenizer, four WebNLG corpora, WikiText and MMLU.

Original-data runs follow iroha-machine. Paper-data runs use WebNLG 2017
and the four formats in Table 2. Both use the same training schedule.
"""

import hashlib
from itertools import combinations, islice
import json
import random
import re
import shutil
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "iroha"))
from text_cleaner import clean_text

SOURCES = json.loads((HERE / "sources.json").read_text())
# Added to the tokenizer of the RDF conditions after Base training, as in the original main.py.
RDF_SYMBOLS = ["<system>", "</system>", "<rdf>", "</rdf>", "<style>", "</style>"]
SHUFFLE_SEED = 42
# A worker in dataset.py joins rows before cleaning. Use hardware-independent
# worker boundaries and include the final partial shard.
WIKI_ROWS_PER_SHARD = 4096
PAPER_TAGS = [
    "<subj>",
    "</subj>",
    "<pred>",
    "</pred>",
    "<obj>",
    "</obj>",
    "<text>",
    "</text>",
    "<triples>",
    "</triples>",
    "|",
    "?",
]
DOMAINS = {
    "high_school_geography": "in",
    "global_facts": "in",
    "formal_logic": "out",
    "astronomy": "out",
}
CATEGORIES = {"airport", "city", "building", "monument"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def get(cache, name):
    spec = SOURCES[name]
    out = cache / (name + ".parquet")
    if out.exists():
        if sha(out) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {out}")
        return out
    tmp = out.with_suffix(".part")
    errors = []
    for rev in [spec["revision"], "main"]:
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{rev}/{spec['path']}"
        try:
            print("Downloading", name, flush=True)
            with urllib.request.urlopen(url, timeout=180) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            if sha(tmp) != spec["sha256"]:
                raise ValueError("unexpected SHA-256")
            tmp.replace(out)
            return out
        except (OSError, ValueError) as e:
            errors.append(str(e))
    raise RuntimeError(f"{name} failed. Place verified file at {out}. {errors}")


def wiki_rows(paths, limit=None):
    n = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(4096, columns=["text"]):
            for s in batch.column(0).to_pylist():
                s = clean_text(s or "")
                if s:
                    yield s
                    n += 1
                    if limit and n >= limit:
                        return


def wiki_documents(paths, limit=None):
    """Reproduce the article and EOS boundaries inside each original worker."""

    def rows():
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(4096, columns=["text"]):
                yield from batch.column(0).to_pylist()

    def clean(parts):
        for doc in clean_text("\n".join(parts), chunk_size_chars=4096).split(
            " <|EOF|> "
        ):
            if doc.strip():
                yield doc.strip()

    stream = islice(rows(), limit)
    while shard := list(islice(stream, WIKI_ROWS_PER_SHARD)):
        parts = []
        for text in shard:
            if not text:
                continue
            if not text.strip() or len(text) > 50000:
                if parts:
                    yield from clean(parts)
                    parts.clear()
                if len(text) > 50000:
                    for start in range(0, len(text), 50000):
                        yield from clean([text[start : start + 50000]])
            else:
                parts.append(text)
        if parts:
            yield from clean(parts)


def rdf(triples):
    """One graph in the notation of create_rdf_string: ':Subject :property :Object .' per triple."""

    def name(x):
        return re.sub(r"\s+", "_", re.sub(r'["\']', "", x.strip()))

    parts = []
    for s, p, o in triples:
        p = name(p)
        for long, short in [
            ("architecturalStyle", "style"),
            ("buildingType", "type"),
            ("cityServed", "city"),
        ]:
            p = p.replace(long, short)
        parts.append(f":{name(s)} :{p} :{name(o)} .")
    return " ".join(parts)


def formats(triples, texts):
    """The training records that one WebNLG entry gives in each format."""
    graph = f"<rdf>{rdf(triples)}</rdf>"
    return {
        "A1": texts[:1],  # Single: the first text
        "A2": texts,  # Multi: every text is a record of its own
        "B": [f"{graph} {texts[0]}"],  # RDF: graph and first text
        "B2": [f"{graph} {t}" for t in texts],
    }  # RDF Multi: the graph is repeated for every text


def paper_formats(triples, texts):
    facts = [[x.strip('"').replace("_", " ") for x in t] for t in triples]
    tags = " ".join(
        "<subj> {} </subj> <pred> {} </pred> <obj> {} </obj>".format(*t) for t in facts
    )
    pipes = " ; ".join(" | ".join(t) for t in facts)
    first, multi = texts[0], " ".join(texts)
    return {
        "A1": [first],
        "A2": [multi],
        "B": [f"{tags} <text> {first} </text>"],
        "B2": [f"<triples> {pipes} </triples> <text> {multi} </text>"],
    }


def web_entries(path):
    """Filter and collect records in file order before the seeded shuffle."""
    entries = []
    for rec in pq.read_table(path).to_pylist():
        if rec["category"].strip().lower() not in CATEGORIES:
            continue
        triples = [
            [x.strip() for x in t.split("|")]
            for group in rec["modified_triple_sets"]["mtriple_set"]
            for t in group
        ]
        triples = [t for t in triples if len(t) == 3]
        texts = [t.strip() for t in rec["lex"]["text"] if t and t.strip()]
        if triples and texts:
            entries.append((triples, texts))
    # The source lists entries about one subject together, so the order matters.
    random.Random(SHUFFLE_SEED).shuffle(entries)
    return entries


def web(path):
    entries = web_entries(path)
    a, b = int(len(entries) * 0.8), int(len(entries) * 0.9)
    return {"train": entries[:a], "dev": entries[a:b], "test": entries[b:]}


def train_tokenizer(lines, path):
    """Unigram model with the options of the original tokenizer.py. The fixed order makes it repeatable."""
    # In-memory model writer prevents different absolute paths from changing the identity.
    with path.open("wb") as w:
        spm.SentencePieceTrainer.train(
            sentence_iterator=lines,
            model_writer=w,
            vocab_size=8000,
            model_type="unigram",
            num_threads=1,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            max_sentence_length=16384,
            input_sentence_size=500000,
            shuffle_input_sentence=True,
            minloglevel=2,
        )


def train_paper_tokenizer(lines, path):
    with path.open("wb") as w:
        spm.SentencePieceTrainer.train(
            sentence_iterator=lines,
            model_writer=w,
            vocab_size=8000,
            model_type="bpe",
            num_threads=1,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            user_defined_symbols=PAPER_TAGS,
            character_coverage=0.9995,
            byte_fallback=True,
            shuffle_input_sentence=False,
            minloglevel=2,
        )


def add_symbols(source, target):
    """Copy a tokenizer and append RDF_SYMBOLS, each as one token. All other token IDs stay the same."""
    model = pb2.ModelProto()
    model.ParseFromString(source.read_bytes())
    for symbol in RDF_SYMBOLS:
        model.pieces.add(
            piece=symbol, score=0.0, type=pb2.ModelProto.SentencePiece.USER_DEFINED
        )
    target.write_bytes(model.SerializeToString())


def load_tokenizers(output, mode="original"):
    plain = spm.SentencePieceProcessor(model_file=str(output / "shared.model"))
    extended = (
        spm.SentencePieceProcessor(model_file=str(output / "rdf.model"))
        if mode == "original"
        else plain
    )
    letters = [plain.encode(x) for x in "ABCD"]
    if (len(plain), plain.pad_id(), plain.unk_id(), plain.eos_id()) != (
        8000,
        0,
        1,
        3,
    ) or (
        mode == "original"
        and (
            len(extended) != 8006
            or [extended.piece_to_id(x) for x in RDF_SYMBOLS]
            != list(range(8000, 8000 + len(RDF_SYMBOLS)))
        )
    ):
        raise ValueError("Tokenizer ID mismatch")
    if (
        any(len(x) != 1 for x in letters)
        or len({x[0] for x in letters} - {plain.unk_id()}) != 4
    ):
        raise ValueError("A/B/C/D must be four distinct known tokens")
    return plain, extended


def encode(sp, lines, path, batch_size=2048):
    """Append one EOS per nonempty record. Keep large WikiText shards bounded."""
    batch, size, unknown = [], 0, 0

    def write(ids):
        nonlocal size, unknown
        arr = np.fromiter(ids, dtype="<u2")
        arr.tofile(f)
        size += len(arr)
        unknown += int((arr == sp.unk_id()).sum())

    def flush():
        write(
            n
            for row in sp.encode(
                batch, out_type=int, add_eos=True, num_threads=min(batch_size, 4)
            )
            for n in row
        )
        batch.clear()

    with path.open("wb") as f:
        for line in lines:
            batch.append(line)
            if len(batch) == batch_size:
                flush()
        if batch:
            flush()
    return size, unknown


def pipeline():
    return {name: sha(HERE / name) for name in ["data.py", "iroha/text_cleaner.py"]}


def verify(output, pilot, mode="original"):
    meta = json.loads((output / "manifest.json").read_text())
    if (
        meta.get("data_mode") != mode
        or meta["pilot"] != pilot
        or meta["pipeline"] != pipeline()
        or meta["sources"] != sha(HERE / "sources.json")
    ):
        raise ValueError(
            "Different data pipeline or profile. Use a new data directory."
        )
    for k, expected in meta["files"].items():
        if sha(output / k) != expected:
            raise ValueError("Changed input: " + k)
    return meta


def prepare(output, cache, pilot=False, mode="original"):
    if mode not in {"original", "paper"}:
        raise ValueError(f"Unknown data mode: {mode}")
    if (output / "manifest.json").exists():
        return verify(output, pilot, mode)
    output.mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    original = mode == "original"
    skip = {"web-train", "web-dev"} if original else {"web", "wiki2-test-0"}
    if pilot:
        skip.add("wiki103-train-1")
    src = {k: get(cache, k) for k in SOURCES if k not in skip}
    meta = dict(
        pilot=pilot,
        data_mode=mode,
        pipeline=pipeline(),
        sources=sha(HERE / "sources.json"),
        input_sha256={k: SOURCES[k]["sha256"] for k in src},
        wiki_rows_per_shard=WIKI_ROWS_PER_SHARD,
        counts={},
        unknown={},
        web={},
        mmlu={},
        files={},
    )
    if original:
        train_tokenizer(
            wiki_rows(
                [
                    src[k]
                    for k in ["wiki2-train-0", "wiki2-validation-0", "wiki2-test-0"]
                ]
            ),
            output / "shared.model",
        )
        add_symbols(output / "shared.model", output / "rdf.model")
        splits = web(src["web"])
    else:
        train_paper_tokenizer(
            wiki_rows([src["wiki2-train-0"]]), output / "shared.model"
        )
        splits = {k: web_entries(src["web-" + k]) for k in ("train", "dev")}
    plain, extended = load_tokenizers(output, mode)
    for key in ["wiki2", "wiki103"]:
        for split in ["train", "validation"]:
            name = key + "-" + split
            files = [src[k] for k in sorted(src) if k.startswith(name + "-")]
            print("Encoding", name, flush=True)
            meta["counts"][name], meta["unknown"][name] = encode(
                plain,
                wiki_documents(files, 2048 if pilot else None),
                output / (name + ".bin"),
                batch_size=1,
            )
    seen = set()
    for split, entries in splits.items():
        graphs = {tuple(sorted(map(tuple, triples))) for triples, _ in entries}
        meta["web"][split] = dict(
            entries=len(entries),
            triple_occurrences=sum(len(t) for t, _ in entries),
            references=sum(len(t) for _, t in entries),
            unique_graphs=len(graphs),
        )
        if split == "dev":
            meta["web"][split]["graph_overlap_train"] = len(graphs & seen)
        if split == "train":
            seen = graphs
        formatter = formats if original else paper_formats
        records = [formatter(*entry) for entry in entries]
        for fmt in ["A1", "A2", "B", "B2"]:
            name = fmt + "-" + split
            meta["counts"][name], meta["unknown"][name] = encode(
                extended if fmt.startswith("B") else plain,
                [x for r in records for x in r[fmt]],
                output / (name + ".bin"),
            )
    collisions = []
    unknown_questions = 0
    with (output / "questions.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for subset, domain in DOMAINS.items():
            rows = pq.read_table(src[subset]).to_pylist()
            meta["mmlu"][subset] = len(rows)
            for i, r in enumerate(rows):
                choices = r["choices"]
                if len(choices) != 4 or r["answer"] not in range(4):
                    raise ValueError(f"Invalid question: {subset}-{i}")
                ids = [plain.encode(x) for x in choices]
                unknown_questions += plain.unk_id() in plain.encode(r["question"])
                pairs = [
                    [a, b]
                    for a, b in combinations(range(4), 2)
                    if choices[a] != choices[b] and ids[a] == ids[b]
                ]
                if pairs:
                    collisions.append(
                        dict(
                            id=f"{subset}-{i}",
                            pairs=pairs,
                            includes_gold=any(r["answer"] in pair for pair in pairs),
                        )
                    )
                f.write(
                    json.dumps(
                        dict(
                            id=f"{subset}-{i}",
                            domain=domain,
                            q=r["question"].replace("\n", " ").strip(),
                            options=r["choices"],
                            answer=r["answer"],
                        )
                    )
                    + "\n"
                )
    if list(meta["mmlu"].values()) != [198, 100, 126, 152]:
        raise ValueError("Unexpected MMLU split")
    meta["evaluation_audit"] = dict(
        unknown_questions=unknown_questions, choice_collisions=collisions
    )
    if collisions:
        print(
            f"WARNING: {len(collisions)} questions have indistinguishable choices. See evaluation_audit."
        )
    for name in (
        ["shared.model", "questions.jsonl"]
        + (["rdf.model"] if original else [])
        + [k + ".bin" for k in meta["counts"]]
    ):
        meta["files"][name] = sha(output / name)
    dump(output / "manifest.json", meta)
    print(json.dumps(meta["web"]), meta["mmlu"])
    print("Unknown tokens:", meta["unknown"])
    return meta


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), "--pilot" in sys.argv)
