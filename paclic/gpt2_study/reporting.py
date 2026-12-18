"""設問ごとに揃えた差分と、有効な測定だけの比較表を作成する。"""

import csv
import numpy as np
from .common import (
    EXPS,
    PAIRS,
    MODES,
    atomic,
    code,
    digest,
    dump,
    groups,
    lines,
    load,
    locked,
    model_dir,
    sha,
)
from .generation import directory, records
from .scoring import scored_dir, summarize, direct_qa
from .perplexity import ppl_path
from .judge import judge_dir

MISSING = "未測定"
CONTRASTS = {
    f"{b}-{a}": {a: -1, b: 1} for a, b in PAIRS + [("base", x) for x in EXPS[1:]]
}
CONTRASTS["interaction"] = {EXPS[4]: 1, EXPS[3]: -1, EXPS[2]: -1, EXPS[1]: 1}


def csv_file(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with atomic(path) as tmp:
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=names)
            w.writeheader()
            w.writerows(
                {k: v if v is not None else MISSING for k, v in row.items()}
                for row in rows
            )


def contrast(data, qids, weights, metric):
    values = []
    for qid in qids:
        terms = [data[e].get(qid, {}).get(metric) for e in weights]
        if None not in terms:
            values.append(sum(s * v for s, v in zip(weights.values(), terms)))
    return values


def estimate(values, seed):
    if not values:
        return None, None, None
    avg = float(np.mean(values))
    if len(values) < 2:
        return avg, None, None
    # 同じ抽出行列で対応済みの設問差分を 1,000 回再標本化する。
    rng = np.random.default_rng(seed)
    sample = rng.choice(values, size=(1000, len(values))).mean(1)
    lo, hi = np.quantile(sample, [0.025, 0.975])
    return avg, float(lo), float(hi)


def collect(root, c, m, epoch, j):
    from .probes import PROBES
    from .similarity import analysis_path

    qs = lines(root / "data/questions.jsonl")
    if len(qs) != m["questions"] or len(set(q["question_id"] for q in qs)) != len(qs):
        raise ValueError("設問 ID または件数が不正です")
    refs = {}
    data = {}
    status = {}
    costs = []
    points = []
    for exp in EXPS:
        dest = directory(root, c, m, exp, epoch)
        row = dict(experiment=exp, key=dest.name)
        cost = dict(experiment=exp)
        preds, missing = records(dest, qs)
        row.update(
            missing=len(missing),
            errors=sum(v["finish"] == "error" for v in preds.values()),
        )
        score_path = scored_dir(dest, c, m) / "metrics.json" if preds else None
        data[exp] = {}
        if score_path and score_path.exists():
            info = load(score_path)
            path = score_path.parent / "questions.jsonl"
            if info["questions"] != sha(path) or info["predictions"] != sha(
                dest / "predictions.jsonl"
            ):
                raise ValueError("採点ファイル不一致 " + exp)
            for r in lines(path):
                if r["question_id"] in data[exp]:
                    raise ValueError("重複 " + exp)
                data[exp][r["question_id"]] = r
            if set(data[exp]) != {q["question_id"] for q in qs}:
                raise ValueError("採点 ID 不一致 " + exp)
            row["scorer"] = info["scorer"]
            refs[str(score_path.relative_to(root))] = sha(score_path)
        row["qa_complete"] = (
            bool(data[exp])
            and not row["errors"]
            and not missing
            and all(
                all(k in v for k in ("direct_qa", "direct_bert_f1", "raw_bert_f1"))
                for v in data[exp].values()
            )
        )
        pplfile = ppl_path(root, c, m, exp, epoch)
        if pplfile.exists():
            refs[str(pplfile.relative_to(root))] = sha(pplfile)
            row["ppl"] = load(pplfile)
        else:
            row["ppl"] = None
        folder = model_dir(root, c, exp)
        if exp == "base":
            cost.update(
                trainable=0,
                targets=0,
                checkpoint_bytes=sum(
                    p.stat().st_size for p in (root / "base").rglob("*") if p.is_file()
                ),
            )
        elif (folder / "run.json").exists():
            settings = load(folder / "run.json")
            cost.update(gpu=settings["gpu"] or "CPU", precision=settings["precision"])
            if (folder / "epochs.jsonl").exists():
                measured = [
                    v for v in lines(folder / "epochs.jsonl") if v["epoch"] == epoch
                ]
                if measured:
                    r = measured[0]
                    updates = [
                        u
                        for u in lines(folder / "updates.jsonl")
                        if u["epoch"] <= epoch
                    ]
                    cost.update(
                        trainable=r["trainable"],
                        seconds=r["seconds"],
                        peak_vram_bytes=r["peak_vram_bytes"],
                        targets=sum(u["targets"] for u in updates),
                        steps=len(updates),
                        dev_loss=r["dev_loss"],
                        checkpoint_bytes=sum(
                            p.stat().st_size
                            for p in (folder / "checkpoints" / f"epoch_{epoch}").glob(
                                "*"
                            )
                            if p.is_file()
                        ),
                    )
        costs.append(cost)
        status[exp] = row
        for q in qs:
            qid = q["question_id"]
            sample = dict(
                experiment=exp,
                question_id=qid,
                subject=q["subject"],
                domain=q["domain"],
            )
            for mode in MODES:
                sample[mode + "_finish"] = preds.get((qid, mode), {}).get(
                    "finish", "missing"
                )
            sample.update(data[exp].get(qid, {}))
            points.append(sample)
    analyses = {}
    for probe in PROBES:
        folder = analysis_path(root, c, m, epoch, probe)
        for p in sorted(folder.glob("*.json")):
            refs[str(p.relative_to(root))] = sha(p)
            analyses[(probe, p.stem)] = p
    judge = judge_dir(root, c, m, epoch, j)
    if j["backend"] == "mock" and not m["pilot"]:
        judge = None
    if judge:
        for path in judge.glob("**/*.json"):
            refs[str(path.relative_to(root))] = sha(path)
    return qs, data, status, costs, points, analyses, judge, refs


def plot(out, analyses, data):
    if not analyses:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for (probe, pair), file in analyses.items():
        stats = load(file)
        n = len(stats["per_id"])
        prefix = f"{probe}__{pair}"
        fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        for a, metric in zip(ax[:2], ("cosine", "cka")):
            for name, r in stats["curves"].items():
                vals = r[metric]
                a.plot(
                    range(1, len(vals) + 1), vals, ".-", label=f"{name} (n={r['n']})"
                )
            a.set(xlabel="Block", ylabel=metric.upper(), xticks=range(1, len(vals) + 1))
            a.ticklabel_format(axis="y", style="plain", useOffset=False)
            a.legend()
        grid = np.asarray(stats["cross_layer_cka"], dtype=float)
        size = len(grid)
        im = ax[2].imshow(
            grid,
            vmin=0,
            vmax=1,
            extent=(0.5, size + 0.5, size + 0.5, 0.5),
            cmap="viridis",
        )
        ticks = range(1, size + 1)
        ax[2].set(
            title=f"CKA n={n}",
            xlabel=stats["right"],
            ylabel=stats["left"],
            xticks=ticks,
            yticks=ticks,
        )
        fig.colorbar(im, ax=ax[2], shrink=0.65)
        fig.suptitle(f"{pair} | {probe} | query = last token")
        fig.savefig(out / (prefix + "_layers.png"), dpi=120)
        plt.close(fig)
        matrices = stats["heads"]
        keys = [
            k
            for k in (
                "js",
                "entropy_left",
                "entropy_right",
                "tags_left",
                "tags_right",
                "facts_left",
                "facts_right",
            )
            if k in matrices
        ]
        fig, axes = plt.subplots(
            1,
            len(keys),
            figsize=(3.3 * len(keys), 4),
            layout="constrained",
            squeeze=False,
        )
        for key, ax in zip(keys, axes[0]):
            arr = np.array(matrices[key])
            im = ax.imshow(
                arr,
                aspect="auto",
                cmap="viridis",
                extent=(0.5, arr.shape[1] + 0.5, arr.shape[0] + 0.5, 0.5),
            )
            ax.set(
                title=f"{key} n={stats['head_counts'][key]}",
                xlabel="Head",
                ylabel="Block",
                xticks=range(1, arr.shape[1] + 1),
                yticks=range(1, arr.shape[0] + 1),
            )
            fig.colorbar(im, ax=ax, shrink=0.65)
        fig.suptitle(f"{pair} | {probe} | query = last token")
        fig.savefig(out / (prefix + "_heads.png"), dpi=120)
        plt.close(fig)
        if probe != "qa_prompt":
            continue
        samples = []
        for r in stats["per_id"]:
            a, b = [
                data[stats[k]].get(r["id"], {}).get("direct_repeat_tokens")
                for k in ("left", "right")
            ]
            if None not in (a, b, r["cosine"][-1]):
                samples.append((1 - r["cosine"][-1], r["js_by_layer"][-1], b - a))
        if not samples:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        vals = np.asarray(samples)
        for k, ax in enumerate(axes):
            ax.scatter(vals[:, k], vals[:, 2], s=10, alpha=0.5)
            ax.set(
                xlabel=("1 - cosine", "JS (bits)")[k],
                ylabel="Direct repeat (right - left)",
            )
        fig.suptitle(f"{pair} | QA last token, last block | n={len(samples)} / {n}")
        fig.savefig(out / (prefix + "_scatter.png"), dpi=120)
        plt.close(fig)


def report(root, c, m, epoch, j):
    qs, data, status, costs, points, analyses, judge, refs = collect(
        root, c, m, epoch, j
    )
    report_id = digest([c, j, epoch, status, costs, refs, code("reporting")])[:16]
    out = root / "reports" / report_id
    with locked(out):
        csv_file(out / "questions.csv", points)
        csv_file(out / "costs.csv", costs)
        scores = []
        sensitivity = []
        for exp in EXPS:
            for name, summary in summarize(
                [r for r in points if r["experiment"] == exp]
            ).items():
                for k, v in summary["means"].items():
                    scores.append(
                        dict(
                            experiment=exp,
                            group=name,
                            metric=k,
                            mean=v,
                            n=summary["n"][k],
                            missing=summary["missing"][k],
                            unit=unit(k),
                        )
                    )
                if name == "all":
                    for k in ("ppl", "delta_ppl_pct"):
                        ppl = status[exp]["ppl"] or {}
                        scores.append(
                            dict(
                                experiment=exp,
                                group="wiki2-test",
                                metric=k,
                                mean=ppl.get(k),
                                n=ppl.get("targets", 0),
                                missing=int(not ppl),
                                unit="%" if k.endswith("pct") else "PPL",
                            )
                        )
            for tau in (3, 5, 10):
                for gamma in (0, 0.025, 0.05, 0.1):
                    vs = [
                        direct_qa(
                            v["direct_bert_f1"], v["direct_length_tokens"], tau, gamma
                        )
                        for v in data[exp].values()
                        if "direct_bert_f1" in v
                    ]
                    sensitivity.append(
                        dict(
                            experiment=exp,
                            tau=tau,
                            gamma=gamma,
                            n=len(vs),
                            direct_qa=float(np.mean(vs)) if vs else None,
                        )
                    )
        csv_file(out / "scores.csv", scores)
        csv_file(out / "sensitivity.csv", sensitivity)
        comparisons = []
        for group, subset in groups(qs):
            ids = [q["question_id"] for q in subset]
            for label, weights in CONTRASTS.items():
                for metric in (
                    "direct_qa",
                    "direct_bert_f1",
                    "raw_bert_f1",
                    "direct_length_tokens",
                    "direct_repeat_tokens",
                    "direct_empty_rate",
                    "raw_repeat_tokens",
                    "raw_length_tokens",
                ):
                    vals = contrast(data, ids, weights, metric)
                    mean, lo, hi = estimate(vals, c["training"]["seed"])
                    comparisons.append(
                        dict(
                            group=group,
                            contrast=label,
                            metric=metric,
                            n=len(vals),
                            missing=len(ids) - len(vals),
                            difference=mean,
                            lo95=lo,
                            hi95=hi,
                            unit=unit(metric),
                        )
                    )
        csv_file(out / "contrasts.csv", comparisons)
        verdicts = []
        for a, b in PAIRS:
            path = judge / (a + "--" + b) / "summary.json" if judge else None
            info = (
                load(path)
                if path and path.exists()
                else {"complete": False, "win_rate": None}
            )
            verdicts.append(
                dict(
                    left=a,
                    right=b,
                    backend=j["backend"] if path and path.exists() else MISSING,
                    **{k: v for k, v in info.items() if k != "axes"},
                )
            )
        csv_file(out / "judge.csv", verdicts)
        usage = (
            load(judge / "usage.json")
            if judge and (judge / "usage.json").exists()
            else None
        )
        plot(out, analyses, data)
        qa = all(v["qa_complete"] for v in status.values())
        probes = {
            p: sum(k == p for k, _ in analyses)
            for p in ("qa_prompt", "rdf_probe", "gold_prefix")
        }
        info = dict(
            mock=m["pilot"],
            settings=c,
            judge_settings=j,
            epoch=epoch,
            seed=c["training"]["seed"],
            models=status,
            files=refs,
            preparation=digest(m),
            qa_complete=qa,
            judge_usage=usage,
            judge_complete=all(v["complete"] for v in verdicts),
            ppl_complete=all(v["ppl"] for v in status.values()),
            analysis_pairs=probes,
        )
        dump(out / "report.json", info)
        csv_file(out / "judge_costs.csv", [usage or {"backend": MISSING, "usd": None}])
        with atomic(out / "README.md") as tmp:
            tmp.write_text(
                f"# {'合成データ・mock 専用' if m['pilot'] else 'GPT-2 比較'}\n\n"
                f"seed {info['seed']}、epoch {epoch}。欠測は未測定として残します。\n\n"
                f"- QA 全件完了 {qa}、PPL 全条件完了 {info['ppl_complete']}\n"
                f"- Judge {j['backend'] if usage else MISSING}、全件完了 {info['judge_complete']}\n"
                f"- 内部解析（各8組） {probes}\n\n"
                "scores.csv の条件別平均と contrasts.csv の差を併読してください。区間は同じ設問の差を1,000回再抽出したもので、"
                "学習 seed 間のばらつきは含みません。反復率は空回答率・意味得点と合わせて判断します。\n",
                encoding="utf8",
            )
    print("レポート", out)
    return out


def unit(key):
    if key.endswith("length_tokens"):
        return "tokens"
    if key.endswith("length_words"):
        return "words"
    return "fraction" if "_repeat_" in key or key.endswith("_rate") else "score"
