"""PACLIC single-GPU experiment settings and reproducible launcher."""

import argparse
from pathlib import Path
import torch
from plan import build, choose, export
from data import prepare, verify
from train import train
from evaluate import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["plan", "prepare", "train", "eval", "all", "pilot"]
    )
    p.add_argument(
        "--suite",
        default="core",
        help="reference / base / core / n1 / reverse / full / variants / exact CPT name",
    )
    p.add_argument(
        "--data-mode",
        choices=["original", "paper"],
        default="original",
        help="original: v3 + Unigram, paper: 2017 + BPE",
    )
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--micro", type=int, help="sequences per micro-batch, e.g. 2 or 4")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--snapshot", type=int, default=0, help="also retain weights every N steps"
    )
    p.add_argument(
        "--with-bert", action="store_true", help="enable BERTScore in pilot too"
    )
    p.add_argument(
        "--skip-bert",
        action="store_true",
        help="do not report BERTScore or Direct QA score",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="evaluation samples per subject, 0 means all",
    )
    p.add_argument(
        "--generation",
        choices=["causal", "original"],
        default="causal",
        help="causal (default): stop on EOS, original: reproduce archived cached generation",
    )
    p.add_argument(
        "--no-penalty",
        action="store_true",
        help="evaluate without presence and frequency penalty, saved in a folder of its own",
    )
    p.add_argument("--csv", type=Path, help="save resolved plan as CSV")
    a = p.parse_args()
    if min(a.snapshot, a.limit) < 0:
        p.error("limits must be non-negative")
    if a.with_bert and a.skip_bert:
        p.error("choose either --with-bert or --skip-bert")
    pilot = a.action == "pilot"
    root = a.root.resolve()
    if a.data_mode == "paper":
        root = root / "paper-inputs"
    root = root / ("pilot" if pilot else "paper")
    print("Data mode:", a.data_mode, "Root:", root)
    runs = choose(build(root, pilot, a.micro, a.seed, a.data_mode), a.suite)
    for c in runs:
        print(
            f"{c.EXPERIMENT_NAME:36} n={str(c.N):4} SLM={int(c.USE_SLM)} LR={c.active_lr:g} "
            f"B={c.device_batch_size}x{c.accumulation_steps}={c.active_eff_batch} "
            f"L={c.TRAIN_LENGTH} updates={c.MAX_STEPS} keep={c.SLM_KEEP_RATIO:g} "
            f"warmup={c.WARMUP_STEPS} dropout={c.DROPOUT:g} wd={c.WEIGHT_DECAY:g} seed={c.SEED}"
        )
    if a.csv:
        export(runs, a.csv)
    if a.action == "plan":
        return
    device = torch.device(a.device or ("cpu" if pilot else "cuda"))
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if (
        a.action != "prepare"
        and device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        p.error("CUDA unavailable. To test the pipeline use: python run.py pilot")
    if a.action in ("prepare", "all", "pilot", "train"):
        meta = prepare(root / "data", a.cache, pilot, a.data_mode)
        print("Data:", meta["web"], meta["mmlu"])
    else:
        verify(root / "data", pilot, a.data_mode)
    if a.action in ("all", "pilot", "train"):
        train(root, runs, device, a.snapshot)
    if a.action in ("all", "pilot", "eval"):
        evaluate(
            root,
            runs,
            device,
            a.suite,
            a.limit,
            a.skip_bert or (pilot and not a.with_bert),
            a.generation,
            not a.no_penalty,
        )


if __name__ == "__main__":
    main()
