"""対応する位置だけを比較する。未定義の数値は JSON では null。"""

import numpy as np
from .common import EXPS, PAIRS, check_files, code, digest, dump, load, locked
from .probes import probe_path


def cka(x, y):
    if x.shape[0] != y.shape[0]:
        raise ValueError("標本数不一致")
    if len(x) < 2:
        return None

    def gram(a):
        a = a.astype(np.float64)
        a -= a.mean(0)
        return a @ a.T

    a, b = gram(x), gram(y)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / den) if den else None


def layer_grid(x, y):
    """全層間の線形 CKA。中心化したグラム行列を各層1回だけ作る。"""

    def gram_stack(values):
        out = []
        for k in range(values.shape[1]):
            a = values[:, k].astype(np.float64)
            a -= a.mean(0)
            g = (a @ a.T).ravel()
            scale = np.linalg.norm(g)
            out.append(g / scale if scale and len(a) > 1 else np.full_like(g, np.nan))
        return np.stack(out)

    result = gram_stack(x) @ gram_stack(y).T
    return [[float(v) if np.isfinite(v) else None for v in row] for row in result]


def cosine(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den else None


def entropy(p):
    p = np.asarray(p, dtype=float)
    if p.shape[-1] <= 1:
        return None
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(-1) / np.log2(p.shape[-1])


def js(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.shape != q.shape or any(
        not np.allclose(a.sum(-1), 1, atol=1e-5) or (a < 0).any() for a in (p, q)
    ):
        raise ValueError("確率分布不一致")

    def term(x):
        return (x * np.log2(np.where(x > 0, x, 1))).sum(-1)

    return (term(p) + term(q)) / 2 - term((p + q) * 0.5)


def align(a, b):
    if not a or len({r["id"] for r in a}) != len(a) or digest(a) != digest(b):
        raise ValueError("入力 ID・マスク・順序・位置が一致しません")


def compare(a, b, rows, probe):
    with np.load(a / "hidden.npz") as left, np.load(b / "hidden.npz") as right:
        x, y = left["hidden"], right["hidden"]
        xmean, ymean = left["question_mean"], right["question_mean"]
    if x.shape != y.shape or x.shape[0] != len(rows):
        raise ValueError("特徴量形状")
    per = []
    heads = {}
    for i, r in enumerate(rows):
        p, q = (np.load(folder / f"{i}.npy") for folder in (a, b))
        if p.shape[-1] != len(r["keys"]):
            raise ValueError("key 位置")
        stats = {"js": js(p, q)}
        for name, arr in [("left", p), ("right", q)]:
            stats["entropy_" + name] = entropy(arr)
            for region in ("tags", "facts"):
                if r[region]:
                    ix = [r["keys"].index(k) for k in r[region]]
                    mass = arr[..., ix].sum(-1)
                    stats[region + "_" + name] = mass
                    stats[region + "_per_token_" + name] = mass / len(ix)
        for k, v in stats.items():
            if v is not None:
                heads.setdefault(k, []).append(v)
        rec = dict(
            id=r["id"],
            domain=r["domain"],
            tag_tokens=len(r["tags"]),
            triple_tokens=len(r["facts"]),
            js_by_layer=stats["js"].mean(-1).tolist(),
            cosine=[cosine(s, t) for s, t in zip(x[i], y[i])],
            l2=np.linalg.norm(x[i] - y[i], axis=-1).tolist(),
            norm_left=np.linalg.norm(x[i], axis=-1).tolist(),
            norm_right=np.linalg.norm(y[i], axis=-1).tolist(),
        )
        if len(xmean):
            rec["question_mean_cosine"] = [
                cosine(u, v) for u, v in zip(xmean[i], ymean[i])
            ]
        per.append(rec)
    curves = {}
    grid = layer_grid(x, y)
    for group in ["all"] if probe == "rdf_probe" else ["all", "in", "out"]:
        ix = [i for i, r in enumerate(rows) if group == "all" or r["domain"] == group]
        sims = [
            grid[k][k] if group == "all" else cka(x[ix, k], y[ix, k])
            for k in range(x.shape[1])
        ]
        cos = []
        for k in range(x.shape[1]):
            vals = [per[i]["cosine"][k] for i in ix if per[i]["cosine"][k] is not None]
            cos.append(float(np.mean(vals)) if vals else None)
        curves[group] = dict(
            n=len(ix),
            cka=sims,
            cosine=cos,
            cka_missing=[
                "標本不足" if len(ix) < 2 else "分母0" if v is None else None
                for v in sims
            ],
            cosine_missing="ノルム0または標本なし" if None in cos else None,
        )
    return dict(
        curves=curves,
        cross_layer_cka=grid,
        per_id=per,
        heads={k: np.mean(v, axis=0).tolist() for k, v in heads.items()},
        head_counts={k: len(v) for k, v in heads.items()},
        entropy_missing=len(rows) - len(heads.get("entropy_left", [])),
    )


def analysis_path(root, c, m, epoch, probe):
    tag = digest(
        [
            probe_path(root, c, m, probe, x, epoch).relative_to(root).as_posix()
            for x in EXPS
        ]
        + [code("similarity")]
    )
    return root / "analysis" / ("comparison_" + tag[:16])


def analyze(root, c, m, epoch, probe):
    paths = {x: probe_path(root, c, m, probe, x, epoch) for x in EXPS}
    dest = analysis_path(root, c, m, epoch, probe)
    ref = load(paths["base"] / "features/inputs.json")
    with locked(dest):
        for d in paths.values():
            check_files(d / "features", load(d / "complete.json"))
            current = load(d / "features/inputs.json")
            if load(d / "settings.json")["input_hash"] != digest(current):
                raise ValueError("入力ハッシュ不一致")
            align(ref, current)
        for a, b in [("base", e) for e in EXPS[1:]] + PAIRS:
            stats = compare(paths[a] / "features", paths[b] / "features", ref, probe)
            dump(
                dest / (a + "--" + b + ".json"),
                dict(left=a, right=b, probe=probe, input_hash=digest(ref), **stats),
            )
    return dest
