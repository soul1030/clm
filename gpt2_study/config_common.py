"""複数の実験で共通にする設定。モデルやデータの取得先、評価方法を変えるときに編集する。"""
from pathlib import Path

# 作業ディレクトリによらず、リポジトリ直下を基準にする。Docker 内では /glm。
PROJECT_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_DIR / "runs/gpt2_study"
CACHE_DIR = PROJECT_DIR / "cache/gpt2_study"

# 01～03、05～09  モデルと学習データ
BASE_MODEL = "openai-community/gpt2"
CONTEXT_LENGTH = 1024
CONDITIONS = ("base", "cpt_multi", "cpt_rdf_multi", "lora_multi", "lora_rdf_multi")
LORA_TARGETS = ["c_attn", "attn.c_proj"]
WEBNLG_CATEGORIES = {"airport", "city", "building", "monument"}
WEBNLG_SOURCE = "https://huggingface.co/datasets/webnlg-challenge/web_nlg/resolve/refs%2Fconvert%2Fparquet"

# 04、14  Direct の例示、科目と集計区分
DEFAULT_SHOTS = [
    ("In which city is the Colosseum located?", "Rome"),
    ("What city does Narita Airport serve?", "Tokyo"),
    ("What is the capital of France?", "Paris"),
    ("Mount Everest is located in which mountain range?", "Himalayas"),
]
MMLU_SOURCE = "https://huggingface.co/datasets/cais/mmlu/resolve/main"
MMLU_SUBJECTS = {
    "high_school_geography": "in",
    "global_facts": "in",
    "formal_logic": "out",
    "astronomy": "out",
}

# 07、08  BERTScore と WikiText-2 の PPL
BERT_MODEL = "roberta-large"
BERT_LAYER = 17
BERT_BATCH_SIZE = 8
WIKI_SOURCE = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main"
PPL_STRIDE = 512

# 12  接続先、モデル名、API キーはホストの .env または環境変数で設定する。
JUDGE_MAX_TOKENS = 1024
JUDGE_TIMEOUT = 120

# 14  感度分析と、同じ設問を使った差の再標本化
TAU_VALUES = (3, 5, 10)
GAMMA_VALUES = (0, 0.025, 0.05, 0.1)
BOOTSTRAP_SEED = 42
BOOTSTRAP_SAMPLES = 1000
