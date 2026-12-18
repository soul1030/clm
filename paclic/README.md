# PACLIC 継続事前学習の再現実験

同じ Base から始めて、学習データの形式、SLM の有無、WikiText の混合比によって MMLU の回答がどう変わるかを調べます。継続事前学習の数値と評価式は論文の表1・表3・式2〜6、既定のデータとトークナイザは共有版 `iroha-machine` に合わせています。

**元コードとの入出力比較は [CHECKS.md](CHECKS.md) にまとめました。** 全量のデータ準備と縮小モデルの動作を確認しました。論文規模での学習と掲載スコアの再現は未検証です。

## 研究室のGPUで実行する

Linux ホストの Docker Compose とコンテナ内の Bash を使います。まず `core` で、共通の Base と、そこから分岐した Multi（A2）・RDF Multi（B2）を比較します。初回は Hugging Face から公開データと RoBERTa-large を取得します。共有版の ZIP や学習済み重みは不要です。

**実行順**　[ホストで準備](#ホストで準備する) → [コンテナで動作確認](#コンテナで動作確認する) → [全量データの照合](#全量データを準備して照合する) → [GPU 1台](#gpuを1台使う場合) または [GPU 2台](#gpuを2台使う場合) で学習 → [評価](#全576問を評価する)

### ホストで準備する

SSH 接続後、長時間の実行にはホストで `tmux new -s clm-pr2` を使うと、切断後も `tmux attach -t clm-pr2` で戻れます。以下は `~/clm` に取得済みの例です。初回だけ `git clone https://github.com/soul1030/clm.git ~/clm` で取得します。

```bash
cd ~/clm/paclic
git status --short
nvidia-smi
df -h .
docker compose version
```

PR #2 をマージ前に試す場合は、作業ツリーに未保存の変更がなく、このディレクトリを使う学習が停止していることを確認してから次を実行します。実験に使ったコミットを `git rev-parse HEAD` で記録してください。

```bash
git fetch origin refs/pull/2/head
git switch --detach FETCH_HEAD
git rev-parse HEAD
```

`.env` の既存設定を残し、ホストとコンテナの UID/GID を揃えます。`paclic` はコンテナの `/glm` にマウントされます。GPU は研究室で自分に割り当てられたものを使ってください。

```bash
test -f .env || touch .env
export CLM_UID="$(id -u)" CLM_GID="$(id -g)"
export COMPOSE_FILE=docker-compose.yml
```

**1台なら次のブロックを省略**します。既定の Compose は `count: 1` です。2台なら、ホストの GPU 0 と 1 を割り当てる例として、次のようにローカル用のファイルを作ります。番号は `nvidia-smi` で確認し、割り当てに合わせて置き換えてください。特定の1台を指定する場合は `["0"]` のようにします。[Docker Compose の仕様](https://docs.docker.com/compose/how-tos/gpu-support/)に従い、`count` を `device_ids` に置き換えます。

```bash
sed 's/count: 1$/device_ids: ["0", "1"]/' docker-compose.yml > compose.gpu.local.yml
export COMPOSE_FILE=compose.gpu.local.yml
grep 'device_ids' "$COMPOSE_FILE"
```

次は1台・2台共通です。`up` は既存コンテナ `gp23a118` を再作成することがあるので、実行中のジョブがないときに行います。同じ設定で既に起動済みなら `exec` だけで入れます。

```bash
docker compose config --quiet
docker compose up -d --build glm
docker compose exec glm bash
```

### コンテナで動作確認する

ここからは **コンテナ内の同じ Bash** で順に実行します。入り直した場合は次の設定を再実行します。別の条件で使った `--root` との混在を避けるため、seed と本学習のマイクロバッチを保存先に含めます。

```bash
cd /glm
set -o pipefail
MICRO=4
export ROOT="runs/pr2_seed42_m${MICRO}"
export HF_HOME=/glm/cache/hf
mkdir -p "$ROOT/logs" "$HF_HOME"
COMMON=(--device cuda --root "$ROOT" --cache cache --seed 42 --data-mode original)
MAIN=("${COMMON[@]}" --micro "$MICRO")
```

```bash
id
python - <<'PY'
import os, tempfile, torch
for path in [os.environ["ROOT"] + "/logs", "cache", os.environ["HF_HOME"]]:
    with tempfile.NamedTemporaryFile(dir=path) as f:
        f.write(b"ok")
    print("WRITE_OK", path)
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("GPU を認識できません。ホストと Compose の割り当てを確認してください。")
for i in range(torch.cuda.device_count()):
    with torch.cuda.device(i):
        print(i, torch.cuda.get_device_name(i), "BF16", torch.cuda.is_bf16_supported(),
              "GPU test", torch.ones(1, device=f"cuda:{i}").item())
PY
python -m unittest discover -s tests -v
python run.py plan "${MAIN[@]}" --suite full --csv "$ROOT/conditions.csv"
```

3か所で `WRITE_OK`、使う各 GPU で `GPU test 1.0`、テスト16件の成功を確認します。`plan` は参照・Base・継続32条件の設定を出力します。全条件では最終重みだけで約15 GBを見込み、データと再開用の保存領域も確保します。

続いて最初の GPU で縮小実験を実行します。`pilot` の既定デバイスは CPU なので、上の `COMMON` で `--device cuda` を指定しています。

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py pilot "${COMMON[@]}" --suite core --with-bert \
  2>&1 | tee -a "$ROOT/logs/pilot.log"
ls -lh "$ROOT/pilot/evaluation/causal/subset1-bert/core/"
```

各段階2更新、4科目各1問で BERTScore まで実行します。`scores.json` と3モデルの JSONL を確認します。縮小モデルの重みは本学習に引き継ぎません。

### 全量データを準備して照合する

`prepare` は1回だけ実行します。続く確認コードは実ファイルの SHA-256 を検査し、[元コードとの比較記録](comparison_results.json)にある16系列、トークナイザ2個、設問ファイルと照合します。

```bash
python -u run.py prepare "${MAIN[@]}" --suite core 2>&1 | tee -a "$ROOT/logs/prepare.log"
python - <<'PY'
import json, os
from pathlib import Path
import data
m = data.verify(Path(os.environ["ROOT"]) / "paper/data", False, "original")
ref = json.loads(Path("comparison_results.json").read_text(encoding="utf8"))["profiles"]["original"]
print("WebNLG", {k: v["entries"] for k, v in m["web"].items()})
print("MMLU", m["mmlu"])
diff = [k for k in ("input_sha256", "counts", "unknown", "web", "mmlu") if m[k] != ref[k]]
diff += [k for k, v in ref["files"].items() if m["files"].get(k) != v]
if diff:
    raise SystemExit("学習前に基準との差を確認してください " + repr(diff))
print("DATA_OK")
PY
```

WebNLG の train / dev / test が 2,744 / 343 / 343件、MMLU が計576問で `DATA_OK` なら次に進みます。元の Unigram では形式論理の28問で異なる選択肢が同じ ID 列になる警告が出ます。該当問を含めて集計します。詳細は [CHECKS.md](CHECKS.md) にあります。

### GPUを1台使う場合

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py train "${MAIN[@]}" --suite core \
  2>&1 | tee -a "$ROOT/logs/train-core.log"
```

参照モデル5,000更新、Base 50,000更新、A2・B2 各10,000更新の順に実行します。完了後は [評価](#全576問を評価する)に進みます。

### GPUを2台使う場合

**1台につき1条件を学習します。** 参照モデルと Base は先に1回だけ作り、同じ Base を使って GPU 0 で A2、GPU 1 で B2 を同時に学習します。`run.py` は1プロセスで1台を使う実装です。1モデルを複数台に分ける DDP には未対応で、`torchrun` で同じ条件を複数起動すると保存先が競合します。各モデルは1台のメモリに収まる必要があります。

先に [ホストでの2台割り当て](#ホストで準備する)を済ませ、コンテナ内で2台の GPU テストが成功し、両方で同じ精度（BF16 または FP32）を使えることを確認します。以下の 0 と 1 はコンテナ内の番号です。[CUDA_VISIBLE_DEVICES](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) でプロセスごとに使用する GPU を限定します。

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py train "${MAIN[@]}" --suite base \
  2>&1 | tee -a "$ROOT/logs/train-base.log"
```

**上の学習が正常終了してから**次を実行します。共通のデータと完成済みの重みだけを再利用し、継続学習の出力は条件名ごとに分かれます。同じ保存先で `core` や `full` を同時に走らせないでください。

```bash
train_pair() {
  local a="$1" b="$2" pa pb rc=0
  [[ -n "$a" && -n "$b" && "$a" != "$b" ]] || return 1
  local cp="$ROOT/paper/checkpoints"
  [[ -f "$cp/wikitext-2-raw-v1/emb_factor_L4_D256/exp_reference_wiki2/complete.json" &&
     -f "$cp/wikitext-103-raw-v1/emb_factor_L12_D768/exp_G_slm_target_768/complete.json" ]] ||
    { echo '先に --suite base を完了してください' >&2; return 1; }
  CUDA_VISIBLE_DEVICES=0 python -u run.py train "${MAIN[@]}" --suite "$a" \
    >> "$ROOT/logs/$a.log" 2>&1 &
  pa=$!
  CUDA_VISIBLE_DEVICES=1 python -u run.py train "${MAIN[@]}" --suite "$b" \
    >> "$ROOT/logs/$b.log" 2>&1 &
  pb=$!
  wait "$pa" || { echo "学習失敗 $a" >&2; rc=1; }
  wait "$pb" || { echo "学習失敗 $b" >&2; rc=1; }
  return "$rc"
}
train_pair 'exp_G_finetune_A2_Inclusive^1' 'exp_G_finetune_B2_Inclusive^1' && echo PAIR_OK
```

2つのログは `$ROOT/logs/` の各条件名の `.log` です。両方で参照と Base に `Already trained` が出て、最後に端末で `PAIR_OK` が表示されたら評価します。2台での GPU 実行は未検証です。CPU の縮小実験で、別プロセスが同じ親モデルを再利用して A2・B2 を学習できることを確認しています。

### 全576問を評価する

どちらの学習方法でも、評価は1回にまとめます。`--limit` や `--skip-bert` は付けません。

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py eval "${MAIN[@]}" --suite core --generation causal \
  2>&1 | tee -a "$ROOT/logs/eval-core.log"
python - <<'PY'
import json, os
from pathlib import Path
dest = Path(os.environ["ROOT"]) / "paper/evaluation/causal/full-bert/core"
s = json.loads((dest / "scores.json").read_text(encoding="utf8"))
assert s["bert"] and not s["pilot"] and len(s["models"]) == 3
print("model  group  N  MCQ%  F1%  DirectQA%  Direct長  Direct反復%")
for name, groups in s["models"].items():
    for group, n in (("in", 298), ("out", 278), ("all", 576)):
        r = groups[group]
        assert r["questions"] == n
        keys = ("MCQ_pct", "bert_f1_pct", "direct_qa_pct", "direct_length_tokens", "direct_repeat_tokens_pct")
        print(name, group, n, *(round(r[k], 3) for k in keys))
print("SCORES_OK", dest)
PY
```

`scores.json` が集計、各モデルの JSONL が設問ごとの結果です。旧コードの生成方法と比べる場合は、同じ `eval` コマンドで `--generation original` に変えます。`paper/evaluation/original/full-bert/core/` に分けて保存されます。

### 全32条件に広げる

1台なら `python -u run.py all "${MAIN[@]}" --suite full --generation causal` で学習から評価まで行います。2台なら、上で定義した `train_pair` と `plan` の CSV を使い、異なる条件を2件ずつ割り当てられます。コンテナに入り直した場合は `MAIN` と関数を再定義してください。参照・Base の完成後に実行します。

```bash
(
  set -e
  mapfile -t jobs < <(awk -F, '$1 == "continued" {print $2}' "$ROOT/conditions.csv")
  [[ ${#jobs[@]} -eq 32 ]] || { echo 'full の条件一覧を確認してください' >&2; exit 1; }
  for ((i=0; i<32; i+=2)); do
    train_pair "${jobs[i]}" "${jobs[i+1]}"
  done
  CUDA_VISIBLE_DEVICES=0 python -u run.py eval "${MAIN[@]}" --suite full --generation causal \
    2>&1 | tee -a "$ROOT/logs/eval-full.log"
)
```

完了済みの学習は条件とハッシュが一致すれば再利用します。評価は Base を含む33モデルについて改めて行い、`$ROOT/paper/evaluation/causal/full-bert/full/scores.json` に保存します。

### 中断時の再開とメモリ不足

- 学習中断時は同じ設定・同じ保存先の学習コマンドを再実行します。参照・継続は500更新、Base は1,000更新ごとの検証時に `resume.pt` が保存されます。評価の再実行は同じ条件の出力を更新します。
- `Different run settings` が出たらログの差分を確認します。既存の `run.json` を編集せず、設定を変える場合は `ROOT` を分け、`COMMON` と `MAIN` も作り直します。
- 本学習中に GPU メモリが不足したら [コンテナの設定](#コンテナで動作確認する)で `MICRO=2` に変更し、データ準備から同じ手順を実行します。新しい保存先は `runs/pr2_seed42_m2` です。勾配蓄積で実効バッチを保ちますが、SLM の選択単位が変わるため比較中は値を固定してください。

## Dockerを使わない場合

Python 環境を用意し、`paclic` 内で実行します。検証環境は Python 3.12、PyTorch 2.8 です。本実験では CUDA 版 PyTorch と GPU 1台を使います。初回は公開データを取得し、BERTScore を使うときに RoBERTa-large も取得します。

```bash
python -m pip install -r requirements.txt
python run.py plan --suite full
python -m unittest discover -s tests -v
python run.py pilot --suite core --with-bert
```

`plan` は設定の表示のみです。`pilot` は CPU、2層、幅64、系列長48、実効バッチ4で各段階を2回更新し、各科目の先頭1問を評価します。`--with-bert` を省けば BERTScore の取得も採点も行いません。

本実験の最小構成は次の3コマンドです。`prepare` だけなら GPU は不要です。

```bash
python run.py prepare
python run.py train --suite core
python run.py eval --suite core
```

全条件を続けて実行するには `python run.py all --suite full` を使います。完了済みで条件が一致する重みは再利用します。

## 条件の選択

表のモデル数には、SLM の参照モデルを含めていません。

| `--suite` | 評価するモデル | モデル数 |
|---|---|---:|
| `base` | Base のみ | 1 |
| `core`（既定） | Base と Multi・RDF Multi の SLM 有効、n=1 | 3 |
| `reverse` | core に同じ2系列の n=5 を追加 | 5 |
| `n1` | Base と n=1 の全8系列 | 9 |
| `full` | Base と4形式 × SLM 2通り × n 4通り | 33 |

`--suite reference` は参照モデルの学習用です。条件名を直接指定すると Base とその1条件を選べます。[conditions.csv](conditions.csv) は `python run.py plan --suite full --csv conditions.csv` で出力した一覧です。[archive_comparison.csv](archive_comparison.csv) は以前の保存設定・旧評価値との対照表です。新しい評価の計算には使いません。

## 継続事前学習の設定

- **表1** に合わせて decoder-only Transformer は12層、12ヘッド、幅768、埋め込み128、系列長1,024、実効バッチ64、AdamW、ピーク学習率 2×10⁻⁵、10,000更新とします。早期終了は使いません。
- **表3と第4.2節** に合わせ、WebNLG 1 に対する WikiText-103 のトークン倍率 n を 0、1、5、10 とします。等長系列を別々に抽出し、累積系列数の丸め誤差を 0.5 以下に抑えます。n=1 で毎更新32系列ずつ、全体で各327,680,000予測位置です。これは SLM 適用前の数です。旧コードのファイル単位の混合とは抽出順が変わります。
- **SLM** は各マイクロバッチで、対象モデルと凍結した参照モデルのトークン損失の差を評価モードで計算します。上位70%を選び、境界で同値のものを含めます。旧コードの事前計算配列に依存せず、同じ入力上で参照損失を計算します。
- **論文で指定のない設定** は共有版を参考にしました。参照モデルは WikiText-2 で4層・幅256・5,000更新、Base は WikiText-103 で12層・幅768・50,000更新、SLM 有効です。継続学習は warmup 500、cosine decay、dropout 0.1、weight decay 0.01、label smoothing 0.15、seed 42 です。全条件を [experiments.json](experiments.json) で確認できます。

## データの選び方

**既定の `--data-mode original`** では、[sources.json](sources.json) の公開ファイルを SHA-256 で検査します。WebNLG `release_v3.0_en` の train から Airport、Building、City、Monument の `modified_triple_sets` と参照文を取得します。取得順を固定して seed 42 でシャッフルし、2,744 / 343 / 343 件に分割します。dev は学習中の確認にのみ使い、test は学習しません。

| 形式 | 元データ1件から作るレコード | train レコード数 |
|---|---|---:|
| Single / A1 | 最初の参照文 | 2,744 |
| Multi / A2 | すべての参照文を1文ずつ | 7,197 |
| RDF / B（元 B1） | `<rdf>:S :p :O .</rdf>` と最初の参照文 | 2,744 |
| RDF Multi / B2 | 同じグラフを各参照文の前に繰り返す | 7,197 |

WikiText-2 の train・validation・test から SentencePiece Unigram 8,000語を作ります。語彙の作成には検証・テスト部分も使う点に注意してください。RDF 系列だけは元コードと同じ6記号を末尾に加え、8,006語にします。元の ID を維持し、Base と参照モデルの追加埋め込みをそれぞれの平均値で初期化します。旧実行時の並列処理順は不明なため、WikiText の記事結合・整形は4,096行ずつに固定し、端数も残します。

**論文のデータ記述も試す場合** は `python run.py all --suite core --data-mode paper` を使います。第3.2・4.2節と表2を参考に、WebNLG 2017 の公式 train / dev、Multi の参照文連結、構造タグ、全系列共通の BPE 8,000語を使います。BPE の学習対象を WikiText-2 train に限定すること、タグを語彙内に含めること、byte fallback を使うことは今回の実装上の選択です。複数トリプルのグラフは1件として保持します。旧コードとの一致検証は `original` を対象にしています。

## 評価の読み方

- MMLU は地理198問と一般事実100問を In-Domain、形式論理126問と天文学152問を Out-of-Domain とします。`in`、`out`、`all` は各問の等重み平均です。選択肢を判別できない設問も残し、`manifest.json` の `evaluation_audit` に記録します。
- **MCQ** は元コードの `mmlu_official` と同じ4例・`A.` 形式を使い、次トークンの A〜D のうち logit が最大のものを採用します。**Direct QA** は選択肢なしの4例付き、最大15トークン、温度0.2です。正答との BERTScore F1 に `exp(−0.05 × max(0, N−3))` を掛けます。N は EOS を除く生成トークン数です。空回答は0で、同義語の部分一致による加点はしません。RoBERTa-large の版と層は設定ファイルに固定しています。
- `bert_f1_pct` は Direct QA の減衰前の値です。補助評価の `raw` は質問のみ、最大30トークン、温度0.8です。両方とも top-k 50、top-p 0.9、presence penalty 0.6、frequency penalty 0.4 です。各回答で「1 − 異なる bigram 数 / 全 bigram 数」を単語とトークンの両方で計算し、長さ2未満は0とします。
- 既定の `--generation causal` はプロンプトも因果マスク付きで処理し、EOS の ID 3 で停止します。**元コードとの照合**には同じ `eval` コマンドで `--generation original` を指定します。旧版ではキャッシュ初期化時のマスクがなく、終了判定に使った PAD の ID 0 が無効扱いになるため、Direct は毎回15トークンに達し、式6の減衰係数が約0.549で固定されます。生成設定で学習と MCQ は変わりません。

## 出力と追試

`--root` の下に本実験は `paper/`、縮小実験は `pilot/` を作ります。`--root` の既定は `runs/` です。`--data-mode paper` では、さらに `paper-inputs/` の下に分けます。データは `data/manifest.json`、学習条件と親モデルのハッシュは各モデルの `run.json`、評価は `evaluation/causal/full-bert/core/scores.json` などに記録します。同じフォルダの JSONL に質問 ID・生成 ID・文章・終了理由・得点を保存します。同じ評価条件で再実行すると結果を更新します。`--limit 2 --skip-bert` は各科目2問の簡易評価で、Direct QA 得点は出しません。

検証間隔ごとに保存した `resume.pt` から同じコマンドで再開できます。途中の重みを残す場合は `--snapshot 2500` を付けます。設定や学習コードを変えた場合は `--root` を分けます。

追加条件は `experiments.json` の `variants` 配列に例えば `{"from":"exp_G_finetune_B2_Inclusive^1","name":"B2_n2","set":{"N":2}}` を追加し、`python run.py plan --suite variants` で確認します。標準32条件と共通の Base はそのまま使えます。
