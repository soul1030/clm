"""同じ入力を与えた2条件を比較する。保存済みの特徴だけを使い、モデルは読み込まない。"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("left", type=Path)
parser.add_argument("right", type=Path)
parser.add_argument("probe", choices=["qa_prompt", "gold_prefix", "rdf_probe"])
args = parser.parse_args()

a, b = args.left / args.probe, args.right / args.probe
rows = json.loads((a / "inputs.json").read_text())
assert rows == json.loads((b / "inputs.json").read_text()), "比較する入力と順序を揃えてください"
with np.load(a / "hidden.npz") as left, np.load(b / "hidden.npz") as right:
    x, y = left["hidden"], right["hidden"]  # [設問, 層, 次元]
    xm, ym = left["question_mean"], right["question_mean"]


def cosine(u, v):
    # 設問ごと、層ごとに2モデルのベクトルの向きを比較する。
    u, v = u.astype(float), v.astype(float)
    return (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))


def gram_vectors(hidden):
    # 線形 CKA。各層で設問間の内積行列を作り、2モデルでそのパターンを比べる。
    vectors = []
    for layer in hidden.transpose(1, 0, 2):
        centered = layer.astype(float) - layer.mean(0, dtype=float)
        gram = centered @ centered.T
        norm = np.linalg.norm(gram)
        vectors.append(gram.flatten() / norm if norm else np.full(gram.size, np.nan))
    return np.stack(vectors)


cos = cosine(x, y)
curves = {}
groups = ["all"] if args.probe == "rdf_probe" else ["all", "in", "out"]
for group in groups:
    ix = [i for i, r in enumerate(rows) if group == "all" or r["domain"] == group]
    if not ix:
        continue
    grid = gram_vectors(x[ix]) @ gram_vectors(y[ix]).T
    if group == "all":
        cross_layer = np.where(np.isfinite(grid), grid, None).tolist()
    curves[group] = dict(n=len(ix), cosine=cos[ix].mean(0).tolist(),
                         cka=[float(v) if np.isfinite(v) else None for v in grid.diagonal()])


def entropy(p):
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(-1)


# 同一設問・同一層・同一ヘッドで Attention 分布を比較する。
per_id, heads = [], {}
question_cos = cosine(xm, ym) if len(xm) else None
for i, row in enumerate(rows):
    p = np.load(a / f"{i}.npy").astype(float)
    q = np.load(b / f"{i}.npy").astype(float)
    js = entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2
    stats = {"js": js}
    for name, prob in [("left", p), ("right", q)]:
        stats[f"entropy_{name}"] = entropy(prob) / np.log2(prob.shape[-1])
        for region in ["tags", "facts"]:
            if row[region]:
                mass = prob[..., row[region]].sum(-1)
                stats[f"{region}_{name}"] = mass
                stats[f"{region}_per_token_{name}"] = mass / len(row[region])
    for key, value in stats.items():
        heads.setdefault(key, []).append(value)
    item = dict(id=row["id"], domain=row["domain"], cosine=cos[i].tolist(),
                l2=np.linalg.norm(x[i] - y[i], axis=-1).tolist(),
                norm_left=np.linalg.norm(x[i], axis=-1).tolist(),
                norm_right=np.linalg.norm(y[i], axis=-1).tolist(),
                js_by_layer=js.mean(-1).tolist(),
                tag_tokens=len(row["tags"]), triple_tokens=len(row["facts"]))
    if question_cos is not None:
        item["question_mean_cosine"] = question_cos[i].tolist()
    per_id.append(item)

result = dict(left=args.left.name, right=args.right.name, probe=args.probe,
              curves=curves, cross_layer_cka=cross_layer, per_id=per_id,
              heads={k: np.mean(v, axis=0).tolist() for k, v in heads.items()})
out = args.left.parent / "comparisons" / args.probe
out.mkdir(parents=True, exist_ok=True)
path = out / f"{args.left.name}--{args.right.name}.json"
path.write_text(json.dumps(result, allow_nan=False))
print(path, curves["all"])
