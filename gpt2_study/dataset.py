"""WebNLG の対応を保った整形・監査と、評価専用データの分離。"""

import math
import random
import statistics
import shutil
import urllib.request
from collections import defaultdict
from .common import (
    HERE,
    SUBJECTS,
    atomic,
    check_files,
    code,
    digest,
    dump,
    hashes,
    jsonl,
    load,
    locked,
    sha,
)
from .models import acquire

SOURCES = ("web-train", "web-dev", "wiki2-test-0", *SUBJECTS)
FORMATS = ("multi", "rdf_multi")


def source_tables(cache, offline):
    import pyarrow.parquet as pq

    sources = load(HERE / "configs" / "sources.json")
    specs = {k: sources[k] for k in SOURCES}
    tables = {}
    for name, s in specs.items():
        path = cache / (name + ".parquet")
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}".format(
                **s
            )
            with atomic(path) as tmp:
                with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                    shutil.copyfileobj(r, f)
                if sha(tmp) != s["sha256"]:
                    raise ValueError("SHA-256 " + name)
        if sha(path) != s["sha256"]:
            raise ValueError("SHA-256 " + name)
        tables[name] = pq.read_table(path).to_pylist()
    return tables, specs


def synthetic():
    def web(i):
        return {
            "category": "City",
            "modified_triple_sets": {"mtriple_set": [[f"Town_{i} | in | Zone_{i}"]]},
            "lex": {
                "text": [
                    f"Town {i} is in Zone {i}.",
                    "A town." if i % 2 else "A small town.",
                ]
            },
        }

    tables = {
        "web-train": [web(i) for i in range(7)],
        "web-dev": [web(i) for i in range(6, 11)],
        "wiki2-test-0": [
            {"text": "A synthetic article."},
            {"text": "Another synthetic sentence for the pilot."},
        ],
    }
    for i, s in enumerate(SUBJECTS):
        tables[s] = [
            dict(
                question=f"Where is Town {i}?",
                choices=[f"Zone {i}", "West", "South", "East"],
                answer=0,
            )
        ]
    return tables, {"fixture": digest(tables)}


def formats(triples, texts):
    graph = " ; ".join(
        " | ".join(x.strip('"').replace("_", " ") for x in t) for t in triples
    )
    text = " ".join(texts)
    return {
        "multi": text,
        "rdf_multi": f"<triples> {graph} </triples> <text> {text} </text>",
    }


def web_rows(tables, cfg, tok):
    audit = {}
    accepted = {}
    prior = {}
    context = cfg["model"]["context"]
    for split in ("train", "dev"):
        bad = defaultdict(list)
        seen = defaultdict(list)
        lengths = []
        rows = []
        for i, raw in enumerate(tables["web-" + split]):
            if (raw.get("category") or "").strip().lower() not in cfg["data"][
                "categories"
            ]:
                continue
            eid = f"{split}-{i}"
            triples = []
            for group in (raw.get("modified_triple_sets") or {}).get(
                "mtriple_set"
            ) or []:
                for part in group or []:
                    t = [x.strip() for x in (part or "").split("|")]
                    if len(t) == 3 and all(t):
                        triples.append(t)
                    else:
                        bad["invalid_triple"].append(eid)
            texts = [
                v.strip()
                for v in ((raw.get("lex") or {}).get("text") or [])
                if v and v.strip()
            ]
            if not texts:
                bad["empty_reference"].append(eid)
            if not triples:
                bad["empty_graph"].append(eid)
            if not triples or not texts:
                continue
            norm = sorted(
                [
                    [
                        " ".join(x.strip('"').replace("_", " ").split()).casefold()
                        for x in t
                    ]
                    for t in triples
                ]
            )
            gid = digest(norm)
            seen[gid].append(eid)
            pair = formats(triples, texts)
            ids = {
                k: tok.encode(v, add_special_tokens=False, verbose=False)
                + [tok.eos_token_id]
                for k, v in pair.items()
            }
            width = max(map(len, ids.values()))
            lengths.append(width)
            if gid in prior:
                bad["overlap"].append(eid)
            if width > context:
                bad["oversize"].append(eid)
                continue
            if gid in prior:
                continue
            rows.append(
                dict(
                    entry_id=eid,
                    graph_id=gid,
                    triples=triples,
                    references=texts,
                    text=pair,
                    ids=ids,
                )
            )
        if not rows:
            raise ValueError("対象が空です " + split)
        if split == "train":
            prior = set(seen)
        counts = {
            k: dict(count=len(bad[k]), ids=bad[k])
            for k in (
                "empty_reference",
                "empty_graph",
                "invalid_triple",
                "oversize",
                "overlap",
            )
        }
        duplicates = {k: v for k, v in seen.items() if len(v) > 1}
        audit[split] = dict(
            accepted=len(rows),
            unique_graphs=len({r["graph_id"] for r in rows}),
            largest_before_exclusion=max(lengths),
            oversize_ratio=len(bad["oversize"]) / len(lengths),
            duplicates=duplicates,
            duplicate_graph_count=len(duplicates),
            **counts,
        )
        for fmt in FORMATS:
            ls = sorted(len(r["ids"][fmt]) for r in rows)
            audit[split][fmt] = dict(
                entries=len(ls),
                tokens=sum(ls),
                targets=sum(ls) - len(ls),
                median=statistics.median(ls),
                p95=ls[math.ceil(0.95 * len(ls)) - 1],
                maximum=max(ls),
            )
        accepted[split] = rows
    return accepted, audit


def questions(tables, pilot):
    qs = []
    for i, (subject, n) in enumerate(SUBJECTS.items()):
        if not pilot and len(tables[subject]) != n:
            raise ValueError("MMLU 件数 " + subject)
        for j, q in enumerate(tables[subject]):
            if len(q["choices"]) != 4 or q["answer"] not in range(4):
                raise ValueError(subject + str(j))
            qs.append(
                dict(
                    question_id=f"{subject}-{j}",
                    subject=subject,
                    index=len(qs),
                    domain="in" if i < 2 else "out",
                    question=q["question"].replace("\n", " ").strip(),
                    options=q["choices"],
                    answer=q["answer"],
                    reference=q["choices"][q["answer"]],
                )
            )
    return qs


def preparation(cfg, pilot):
    return dict(
        model=cfg["model"],
        data=cfg["data"],
        pilot=pilot,
        code=code("dataset", "models"),
        shots=sha(HERE / "configs" / "shots.json"),
        sources=sha(HERE / "configs" / "sources.json"),
    )


def verify(root, cfg, pilot=False):
    m = load(root / "manifest.json")
    if m["preparation"] != preparation(cfg, pilot):
        raise ValueError(
            "データ・モデル設定または準備コードが異なります。別の --root を指定してください"
        )
    check_files(root / "data", m["files"])
    return m


def prepare(root, cfg, cache, pilot=False, offline=False):
    with locked(root / "prepare"):
        if (root / "manifest.json").exists():
            m = verify(root, cfg, pilot)
            check_files(root / "base", m["base"]["files"])
            return m
        if (root / "models").exists():
            raise ValueError("既存モデルの manifest がありません")
        tables, specs = synthetic() if pilot else source_tables(cache, offline)
        tok, base = acquire(root / "base", cfg, pilot, offline)
        accepted, audit = web_rows(tables, cfg, tok)
        data = root / "data"
        for split, rows in accepted.items():
            jsonl(data / (split + ".jsonl"), rows)
        qs = questions(tables, pilot)
        jsonl(data / "questions.jsonl", qs)
        wiki = "\n\n".join(x["text"] for x in tables["wiki2-test-0"])
        dump(
            data / "wiki.json",
            tok.encode(wiki, add_special_tokens=False, verbose=False),
        )
        dump(data / "shots.json", load(HERE / "configs" / "shots.json")["qa"])
        m = dict(
            pilot=pilot,
            preparation=preparation(cfg, pilot),
            base=base,
            sources=specs,
            audit=audit,
            questions=len(qs),
            files=hashes(data),
        )
        dump(root / "manifest.json", m)
        return m


def batches(rows, cfg, epoch):
    order = list(rows)
    t = cfg["training"]
    random.Random(t["seed"] + epoch).shuffle(order)
    size = t["effective_batch_entries"]
    return [order[i : i + size] for i in range(0, len(order), size)]


def pad(ids, eos, device):
    import torch

    lengths = torch.tensor(list(map(len, ids)), device=device)
    x = torch.full((len(ids), max(map(len, ids))), eos, device=device, dtype=torch.long)
    for i, row in enumerate(ids):
        x[i, : len(row)] = torch.tensor(row, device=device)
    mask = torch.arange(x.shape[1], device=device)[None, :] < lengths[:, None]
    return x, mask.long(), x.masked_fill(~mask, -100)
