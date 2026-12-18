"""成果物の識別、排他、原子的な置換。"""

import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from filelock import FileLock, Timeout

HERE = Path(__file__).resolve().parent
EXPS = ("base", "cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi")
SUBJECTS = dict(
    high_school_geography=198, global_facts=100, formal_logic=126, astronomy=152
)
PAIRS = [(EXPS[i], EXPS[j]) for i, j in ((1, 2), (3, 4), (1, 3), (2, 4))]
MODES = ("direct", "raw")


def read(path):
    return Path(path).read_text(encoding="utf8")


def load(path):
    return json.loads(read(path))


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def hashes(directory):
    return {
        p.relative_to(directory).as_posix(): sha(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def check_files(directory, expected):
    bad = [
        k
        for k, v in expected.items()
        if not (directory / k).is_file() or sha(directory / k) != v
    ]
    if bad:
        raise ValueError(f"ファイル不一致 {bad}")


def code(*names):
    return {k: sha(HERE / (k + ".py")) for k in names}


@contextlib.contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    try:
        yield Path(temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def dump(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(encode(obj) + "\n", encoding="utf8", newline="\n")


def jsonl(path, rows):
    with atomic(path) as tmp:
        with tmp.open("w", encoding="utf8", newline="\n") as f:
            for row in rows:
                f.write(encode(row) + "\n")


def lines(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


@contextlib.contextmanager
def locked(folder):
    folder.mkdir(exist_ok=True, parents=True)
    lock = FileLock(str(folder / ".lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout as e:
        raise RuntimeError(f"二重起動 {folder}") from e
    try:
        yield
    finally:
        lock.release()


def signature(path, obj):
    if not path.exists():
        dump(path, obj)
        return

    def diff(a, b, p=""):
        if isinstance(a, dict) and isinstance(b, dict):
            return [
                x
                for k in sorted(a.keys() | b.keys())
                for x in diff(a.get(k), b.get(k), p + "." + k)
            ]
        return [] if a == b else [p.lstrip(".")]

    changes = diff(load(path), obj)
    if changes:
        raise ValueError(f"設定不一致 {changes}。別の --root を指定してください")


def environment():
    packages = {}
    for name in (
        "torch",
        "transformers",
        "tokenizers",
        "peft",
        "accelerate",
        "numpy",
        "pyarrow",
        "bert-score",
        "huggingface-hub",
        "matplotlib",
        "safetensors",
        "pyyaml",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=HERE, stderr=subprocess.DEVNULL
        )

    try:
        head = git("rev-parse", "HEAD").decode().strip()
        diff = hashlib.sha256(git("diff", "HEAD", "--", ".")).hexdigest()
    except (OSError, subprocess.CalledProcessError):
        head = os.getenv("STUDY_GIT_SHA")
        diff = os.getenv("STUDY_DIFF_SHA256")
        for value, width in ((head, 40), (diff, 64)):
            if value and (
                len(value) != width or any(k not in "0123456789abcdef" for k in value)
            ):
                raise ValueError("Git のハッシュ指定が不正です")
    return dict(
        python=platform.python_version(),
        packages=packages,
        git=head,
        diff_sha256=diff,
        source_sha256={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
    )


def model_key(cfg, exp, epoch):
    seed = cfg["training"]["seed"]
    return f"{exp}_seed_{seed}_" + ("pretrained" if exp == "base" else f"epoch_{epoch}")


def model_dir(root, cfg, exp):
    return root / "models" / exp / f"seed_{cfg['training']['seed']}"


def groups(rows):
    yield "all", rows
    for name in ("in", "out"):
        yield name, [r for r in rows if r["domain"] == name]
    for name in SUBJECTS:
        yield name, [r for r in rows if r["subject"] == name]
