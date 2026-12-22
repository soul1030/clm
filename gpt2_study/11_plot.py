"""比較 JSON 1件から層別のグラフと Attention のヒートマップを描く。"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("comparison", type=Path)
args = parser.parse_args()

path = args.comparison
data = json.loads(path.read_text())
title = f"{data['left']} vs {data['right']} | {data['probe']} | last input token"
curves = data["curves"]
ticks = range(1, len(curves["all"]["cka"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
for ax, metric in zip(axes[:2], ["cosine", "cka"]):
    for group, row in curves.items():
        ax.plot(ticks, row[metric], ".-", label=f"{group} (n={row['n']})")
    ax.set(xlabel="Block", ylabel=metric.upper(), xticks=list(ticks))
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.legend()
grid = np.asarray(data["cross_layer_cka"], dtype=float)
im = axes[2].imshow(grid, vmin=0, vmax=1, cmap="viridis")
axes[2].set_xticks(range(len(grid)), ticks)
axes[2].set_yticks(range(len(grid)), ticks)
axes[2].set(xlabel=data["right"], ylabel=data["left"], title=f"CKA n={curves['all']['n']}")
fig.colorbar(im, ax=axes[2], shrink=0.7)
fig.suptitle(title)
fig.savefig(path.with_name(path.stem + "_layers.png"), dpi=130)
plt.close(fig)

names = [key for key in data["heads"] if "per_token" not in key]
fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 4), layout="constrained")
for ax, name in zip(axes, names):
    matrix = np.asarray(data["heads"][name])
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(matrix.shape[1]), range(1, matrix.shape[1] + 1))
    ax.set_yticks(range(matrix.shape[0]), ticks)
    ax.set(title=name, xlabel="Head", ylabel="Block")
    fig.colorbar(im, ax=ax, shrink=0.7)
fig.suptitle(title)
fig.savefig(path.with_name(path.stem + "_heads.png"), dpi=130)
print(path.parent)
