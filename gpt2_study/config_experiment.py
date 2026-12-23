"""実験ごとに編集する設定。数字はこの値を使う工程の番号。"""
import os

from config_common import CONDITIONS, DEFAULT_SHOTS, RUNS_DIR

# 01～14  同じ Base と学習データで比べる条件は RUN_NAME を揃える。
RUN_NAME = "rdf_single_01"
CONDITION = "cpt_rdf_multi"  # base / cpt_multi / cpt_rdf_multi / lora_multi / lora_rdf_multi
SEED = 42

# 01～03  タグの分割を変える場合は新しい RUN_NAME で 01 からやり直す。
RDF_TAGS = "single"         # single は1タグ1 ID、split は元の GPT-2 の分割
FREEZE_LORA_TAGS = False    # True なら追加した4行も固定する
TRAIN_EPOCHS = 5

# 04～09  評価だけやり直すときは、保存済みの epoch 番号を指定できる。
EVAL_EPOCH = TRAIN_EPOCHS   # 20 epoch 学習したうちの5周目を使うなら 5
SPLIT = "dev"               # 04・05 は dev（8問）または test（本評価）
SHOTS = DEFAULT_SHOTS       # 04 の例示。0-shot は []、先頭2例なら DEFAULT_SHOTS[:2]
PROBE = "qa_prompt"         # 09～11 は qa_prompt / gold_prefix / rdf_probe

# 10～13  比較する2条件。各条件の出力を作ってから比較する。
LEFT = "cpt_rdf_multi"
RIGHT = "lora_rdf_multi"
JUDGE_SEND = False          # 12 は True のときだけ送信する
JUDGE_LIMIT = None          # None は全問。試すなら 2
JUDGE_FILENAME = None       # None は条件名から作成。試すなら "trial.jsonl"

# 03  学習のハイパーパラメータ
BATCH_SIZE = 16             # 1回の更新に使う件数
MICRO_BATCH_SIZE = 2        # 一度に GPU に載せる件数
CPT_LR = 2e-5
LORA_LR = 1e-4
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

# 05、07  生成と Direct QA の長さペナルティ
DIRECT_MAX_TOKENS = 15
DIRECT_TEMPERATURE = 0.2
RAW_MAX_TOKENS = 30
RAW_TEMPERATURE = 0.8
TOP_K = 50
TOP_P = 0.9
TAU = 3
GAMMA = 0.05

# ここから下は上の設定で決まる。通常は編集不要。
# run.py は各工程のプロセスにだけ条件名を渡す。単独実行では先頭の CONDITION を使う。
CONDITION = os.environ.get("GPT2_STUDY_CONDITION", CONDITION)
assert CONDITION in CONDITIONS, f"CONDITION は {CONDITIONS} から選んでください"
ROOT = RUNS_DIR / RUN_NAME
MODEL_DIR = ROOT / "models" / CONDITION / f"seed_{SEED}"
CHECKPOINT = MODEL_DIR / "checkpoints" / f"epoch_{EVAL_EPOCH}"
EPOCH_DIR = ROOT / "steps" / f"seed_{SEED}" / f"epoch_{EVAL_EPOCH}"
RESULT_DIR = EPOCH_DIR / CONDITION
LEFT_DIR = EPOCH_DIR / LEFT
RIGHT_DIR = EPOCH_DIR / RIGHT
PAIR = f"{LEFT_DIR.name}--{RIGHT_DIR.name}"
COMPARISON_FILE = EPOCH_DIR / "comparisons" / PROBE / f"{PAIR}.json"
JUDGE_FILE = EPOCH_DIR / "judge" / (JUDGE_FILENAME or f"{PAIR}.jsonl")
