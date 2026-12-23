"""同じデータで Base と4条件を順番に実行する。個別実行には各番号のファイルを使う。"""
import json
import os
import subprocess
import sys
from pathlib import Path

from config_common import CONDITIONS
from config_experiment import EPOCH_DIR, EVAL_EPOCH, JUDGE_SEND, ROOT, SEED, SPLIT, TRAIN_EPOCHS


def run(script, condition=None):
    # 工程ごとに別プロセスで実行し、終了時にモデルと GPU メモリを解放する。
    env = os.environ.copy()
    if condition is not None:
        env["GPT2_STUDY_CONDITION"] = condition
    print(f"  {script}", flush=True)
    subprocess.run([sys.executable, "-u", Path(__file__).with_name(script)], env=env, check=True)


def needs_training(condition):
    if condition == "base":
        return False
    folder = ROOT / "models" / condition / f"seed_{SEED}"
    checkpoint = folder / "checkpoints" / f"epoch_{EVAL_EPOCH}"
    weights = "adapter_model.safetensors" if condition.startswith("lora") else "model.safetensors"
    if (checkpoint / weights).is_file():
        return False
    if folder.exists():
        raise SystemExit(f"{checkpoint} に重みがありません。保存済みの EVAL_EPOCH か新しい RUN_NAME を指定してください。")
    return True


def main():
    # 不足している重みを先に確認し、実行可能なときだけ生成結果を更新する。
    train = [name for name in CONDITIONS if needs_training(name)]
    if train and not 1 <= EVAL_EPOCH <= TRAIN_EPOCHS:
        raise SystemExit("新規学習では EVAL_EPOCH を 1 から TRAIN_EPOCHS の範囲にしてください。")
    print(f"保存先 {EPOCH_DIR}  評価 {SPLIT}", flush=True)
    print("新規学習", ", ".join(train) or "なし", flush=True)

    # 全条件で同じ Base、WebNLG、質問を使う。例示は毎回 04 で反映する。
    if not (ROOT / "base").exists():
        run("01_base.py")
    if not all((ROOT / "data" / name).is_file() for name in ("train.jsonl", "dev.jsonl")):
        run("02_webnlg.py")
    run("04_prompts.py")

    for i, condition in enumerate(CONDITIONS, 1):
        print(f"\n[{i}/{len(CONDITIONS)}] {condition}", flush=True)
        if condition in train:
            run("03_train.py", condition)
        elif condition != "base":
            print(f"  学習済みの epoch {EVAL_EPOCH} を使用", flush=True)

        run("05_generate.py", condition)
        if SPLIT == "dev":
            run("06_dev.py", condition)
        else:
            run("07_score.py", condition)
            run("08_ppl.py", condition)
            run("09_extract.py", condition)

    if SPLIT == "dev":
        print("\n条件                Multi NLL   Direct長   Raw長")
        for condition in CONDITIONS:
            row = json.loads((EPOCH_DIR / condition / "dev_summary.json").read_text())
            print(f"{condition:18} {row['webnlg_dev_multi_nll']:9.4f}"
                  f" {row['direct']['length_tokens']:9.2f} {row['raw']['length_tokens']:7.2f}")
    else:
        # 10・11 と Judge は設定した LEFT / RIGHT の1組。14 は全5条件をまとめる。
        run("10_compare.py")
        run("11_plot.py")
        run("14_report.py")
        if JUDGE_SEND is True:
            run("12_judge.py")
            run("13_verdicts.py")

    print(f"\n{len(CONDITIONS)}条件の実行完了 {EPOCH_DIR}")


if __name__ == "__main__":
    main()
