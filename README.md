# GPT-2 Smallで比較するWebNLGの追加学習

同じ事前学習済みGPT-2から出発し、RDFを付けた効果が全パラメータ更新とLoRAでどう変わるかを測る。全条件で共通の出典7件と4-shot例を [sources.json](gpt2_study/configs/sources.json) と [shots.json](gpt2_study/configs/shots.json) に固定した。単独で取得・実行でき、別の実験のソース、トークナイザ、学習済み重み、Dockerイメージ、出力を必要としない。

| ID | `--experiment` | 更新方法 | 入力 |
|---|---|---|---|
| E0 | `base` | 追加学習なし | 評価専用 |
| E1 | `cpt_multi` | Full CPT | 全参照文を連結 |
| E2 | `cpt_rdf_multi` | Full CPT | RDFと全参照文 |
| E3 | `lora_multi` | LoRA | 全参照文を連結 |
| E4 | `lora_rdf_multi` | LoRA | RDFと全参照文 |

コマンドはBashで、取得したディレクトリ直下またはコンテナの `/glm` から実行する。初回の動作確認は手順2まで。本学習とJudgeの実評価には個別の実行指示が必要。

## 1. セットアップ

### コードの取得

研究室のサーバにログイン後、未使用のディレクトリへ取得する。`gpt2-standalone` は同じリポジトリ内に独立した履歴を持つ。通常の作業はこのブランチで行い、他の実験のブランチとマージしない。

```bash
git clone --single-branch --no-tags --branch gpt2-standalone https://github.com/soul1030/clm.git "$HOME/clm-gpt2"
cd "$HOME/clm-gpt2"
git status -sb
git rev-parse HEAD
```

### 研究室のGPU用Docker Compose

[Dockerfile](Dockerfile) と [docker-compose.yml](docker-compose.yml) は、PACLIC再現環境（mainの `paclic/dockerfile` と `paclic/docker-compose.yml`）と同じ形にしている。ベースイメージ（CUDA 12.1、Ubuntu 22.04、Python 3.10）からPyTorch 2.8.0（CUDA 12.6）を入れるまでの行は同じで、その上にこの実験の依存パッケージを入れる。同じホストでmainのイメージをビルド済みなら、共通部分のビルド結果を再利用する。LinuxホストにDocker Compose v2以降とNVIDIA Container Toolkitが必要。以下のコマンドは `docker-compose.yml` と同じディレクトリで実行する。すでに `gpt2-standalone` を取得した人は、実行中の処理がないときに `git pull --ff-only` で更新すればよい。

#### ホストでの共通準備

```bash
cd "$HOME/clm-gpt2"
docker compose version
nvidia-smi
mkdir -p runs cache
test -f .env || touch .env
export CLM_UID="$(id -u)" CLM_GID="$(id -g)"
export STUDY_GIT_SHA="$(git rev-parse HEAD)"
export STUDY_DIFF_SHA256="$(git diff HEAD -- . | sha256sum | cut -d' ' -f1)"
docker compose --profile '*' config --quiet
```

- mainと同じく、ユーザー `gp23a118` を `CLM_UID`・`CLM_GID` で作り、`.env` を読み込む。`.env` の既存設定は残す。コンテナ名とネットワーク名は `gp23a118-gpt2`（2台用のコンテナは `gp23a118-gpt2-2gpu`）なので、mainの `gp23a118` と同時に起動できる。新しいSSHセッションで再接続・停止するときも共通準備を行う。
- `docker-compose` というコマンドがなくても、`docker compose version` でバージョンが表示されれば使える。`compose` 自体を認識しない場合は、ホスト側で[Composeプラグインの導入状況](https://docs.docker.com/compose/install/linux/)を確認する。
- 初回のビルドは通信が必要。ホストで設定済みの `HTTP_PROXY`、`HTTPS_PROXY`、`NO_PROXY` をビルド時・実行時に引き継ぐ。小文字の変数にも対応する。プロキシの認証情報をリポジトリに書かない。設定を画面に出さずに検査するには `config --quiet` を使う。
- `gpt2_study/` をコンテナの `/glm/gpt2_study` に読み取り専用でマウントし、`runs/` と `cache/` はホストに保存する。コードはイメージに入れないので、コードを更新してもイメージの再ビルドは不要。`mkdir -p` はホストのユーザー権限で実行する。起動時に学習やJudgeの実行は始まらない。

#### GPUを1台使う場合

研究室で割り当てられたホスト側の番号を指定する。以下はGPU 0の例。

```bash
export GPT2_GPU=0
docker compose up -d --build gpt2
docker compose exec gpt2 bash
```

#### GPUを2台使う場合

GPU 0と1を同じコンテナに割り当てる例。異なる番号を指定する。サービス名 `gpt2-2gpu` を付けて、そのサービスだけを起動する。1台用と切り替える場合は、稼働中のジョブがないことを確認してから下記の停止手順を行う。

```bash
export GPT2_GPU=0 GPT2_GPU_2=1
docker compose --profile dual up -d --build gpt2-2gpu
docker compose --profile dual exec gpt2-2gpu bash
```

[GPUの指定方法](https://docs.docker.com/compose/how-tos/gpu-support/)に従い、割り当てたデバイスだけをコンテナに公開する。2台で並行学習するには手順4の `run_pair` で、各条件を別のGPUに割り当てる。

#### コンテナ内の確認

作業場所は `/glm`。手順2以降はこの中で実行する。表示されたGPU台数を確認し、以降はコンテナ内の論理番号（1台なら0、2台なら0と1）を使う。

```bash
pwd
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda); print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available()'
python -m gpt2_study.run plan
```

#### 再接続と停止

`exit` でホストに戻った後もコンテナは残る。再接続は起動時と同じ `exec` の行だけを実行する。長時間の作業はホスト側で `tmux` などを利用する。全ジョブが終了したら、ホストで次を実行する。

```bash
docker compose --profile '*' ps
docker compose --profile '*' down
```

#### GPUの割り当てなしで動作確認する場合

GPU用のイメージと同じ定義で、GPUデバイスの予約を行わずに実行する。共通準備の `nvidia-smi` は省略できる。

```bash
docker compose --profile cpu run --rm --build cpu python -m gpt2_study.run plan
docker compose --profile cpu run --rm cpu python -m unittest discover -s gpt2_study/tests -v
```

<details>
<summary>Composeを使わずにdocker runで起動する場合</summary>

```bash
mkdir -p runs cache
docker build --build-arg CLM_UID="$(id -u)" --build-arg CLM_GID="$(id -g)" -t gp23a118-gpt2:local .
docker run --rm -it --init --gpus '"device=0,1"' --shm-size=4g \
  --user "$(id -u):$(id -g)" \
  -e STUDY_GIT_SHA="$(git rev-parse HEAD)" \
  -e STUDY_DIFF_SHA256="$(git diff HEAD -- . | sha256sum | cut -d' ' -f1)" \
  -v "$PWD/gpt2_study:/glm/gpt2_study:ro" \
  -v "$PWD/runs:/glm/runs" \
  -v "$PWD/cache:/glm/cache" \
  -w /glm gp23a118-gpt2:local bash
```

GPU 1台なら `--gpus '"device=0"'` とする。プロキシが必要な場合は `docker build` に `--build-arg HTTP_PROXY --build-arg HTTPS_PROXY --build-arg NO_PROXY`、`docker run` に `-e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY` を追加する。

</details>

### Pythonの仮想環境で試す場合

Dockerを使わない場合は、取得したディレクトリの直下で新しい仮想環境を作る。以下はCPU用の例。GPUを使う場合はCPU版の行を研究室のCUDA対応版に置き換える。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python -m pip check
export HF_HOME="$PWD/cache/gpt2_study/hf"
```

## 2. 本学習前に通信なしで検証する

依存ライブラリを導入した後は、ここでデータ取得やAPIキーは不要。

```bash
python -m gpt2_study.run plan
python -m unittest discover -s gpt2_study/tests -v
python -m gpt2_study.run pilot --device cpu --root runs/gpt2_study/smoke
python -m gpt2_study.run judge --root runs/gpt2_study/smoke --epoch 2 --all --dry-run
```

`pilot` は合成データ、2層の極小GPT-2、2 epoch、4問で5条件を通す。F1は完全一致のmock、Judgeもmock。`PILOT_OK` とレポートのパスを確認する。続くJudgeの `remaining` は0。出力は動作確認専用で研究成績には含めない。

## 3. 実データとE0を一度だけ準備する

初回は公開データとモデルの取得に通信が必要。`prepare` が終わってから並列ジョブを起動する。以下の例ではBashの関数 `study` で全段階に同じ保存先と設定を渡す。別のシェルに移ったらこの定義を再実行する。

```bash
ROOT=runs/gpt2_study/exp01
CONFIG=gpt2_study/configs/study.yaml
study() { python -m gpt2_study.run "$@" --root "$ROOT" --config "$CONFIG"; }
study prepare
study plan
python -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["base"]["revision"]); print(m["audit"]["dev"]["overlap"])' "$ROOT/manifest.json"
```

- `prepare` はWebNLG 2017の公式train/dev、MMLU 4科目、WikiText-2 raw testの計7ファイルをSHA-256で照合する。データは `--cache`（既定 `cache/gpt2_study`）、モデルは `HF_HOME` にキャッシュする。全て取得済みなら `study prepare --offline` も使える。
- GPT-2本体と高速Tokenizerは同一のSHAで固定する。再現時に別の保存先を作る場合は、初回の `manifest.json` の `base.revision` を設定の `model.revision` に転記する。語彙は50,257、EOSは50,256。RDFタグも既存語彙で分割し、末尾のEOSを学習に含める。右側のPADだけを位置で判定して無視する。
- 地理関連4カテゴリ（airport、city、building、monument）のみを採用する。一般コーパス混合は0、SLMは無効。両形式で採用ID、提示順、更新回数をそろえる。EOS込み1,024超なら両形式から除外する。空欄、重複グラフ、除外ID、長さの分布は `manifest.json` の `audit` を確認する。

### 実装時に照合した値

手元の7ファイルとGPT-2のTokenizer `607a30d783dfa663caf39e06633721c8d4cfcd7e` による照合。これらは準備時の検算値であり、実モデルの学習結果は含まない。

| 公式分割 | 抽出件数 | 採用件数 | Multiのトークン数 | RDF Multiのトークン数 |
|---|---:|---:|---:|---:|
| train | 2,572 | 2,572 | 179,863 | 305,180 |
| dev | 322 | 318 | 23,009 | 38,755 |

train内で複数回登場するグラフは20種類。元のエントリを維持し、trainと重なるdevの4件は除外した。長さ超過は0件。採用した2,890件の両形式で規定のMulti・RDF Multiの整形文字列と一致し、EOSを外して復号すると元の文字列に戻った。1 epochの損失対象は先頭1トークンを除いた177,291対302,608。RDF側で125,317トークン増えるため、結果にはこの差も記載する。

## 4. 追加学習と再開

**この節のコマンドから実際に学習を行う。** 全条件を同じE0から毎回読み直す。既定はseed 42、5 epochのcosineスケジュール1本、実効バッチ16エントリ（micro 2 × 蓄積8）。末尾の小さいバッチも使い、上の件数なら1 epochは161更新、全805更新。損失は更新内の有効予測数で正規化する。学習率はFull CPTが `2e-5`、LoRAが `1e-4`。これらは予備実験用の初期値。

LoRAは `r=8`、`alpha=16`、dropout 0.05。各ブロックの `attn.c_attn` と `attn.c_proj` にだけ適用し、全24射影、442,368パラメータを更新する。MLPは対象外。開始時に対象名と数、初期logits、入出力埋め込みの共有を検査する。

### 2 GPUで2条件ずつ並行する場合

1プロセスにGPUを1台割り当てる。片方に失敗があっても両方の終了を待ち、次の組へ進まない。別シェルで同じ条件を二重起動するとロックで停止する。

```bash
run_pair() {
  CUDA_VISIBLE_DEVICES=0 study train --experiment "$1" >"$ROOT/$1.log" 2>&1 &
  local first=$!
  CUDA_VISIBLE_DEVICES=1 study train --experiment "$2" >"$ROOT/$2.log" 2>&1 &
  local second=$!
  local rc=0
  wait "$first" || rc=1
  wait "$second" || rc=1
  return "$rc"
}
run_pair cpt_multi cpt_rdf_multi && run_pair lora_multi lora_rdf_multi
```

### GPUが1台の場合

```bash
for exp in cpt_multi cpt_rdf_multi lora_multi lora_rdf_multi; do
  CUDA_VISIBLE_DEVICES=0 study train --experiment "$exp" || break
done
```

### 中断した場合

```bash
EXP=cpt_multi
ls "$ROOT/models/$EXP/seed_42"
CUDA_VISIBLE_DEVICES=0 study train --experiment "$EXP" --resume
```

- `resume.pt` は既定で50更新ごととepoch末に置換する。保存した勾配更新の境界から再開する。初回保存の前に止まったときは通常の `train` で起動する。完了後は `resume.pt` を削除し、同じ設定での再実行は保存重みを照合してスキップする。
- `updates.jsonl` に入力順・損失・学習率・勾配ノルム・有効トークン数、`epochs.jsonl` にdev損失・時間・最大VRAMなどが残る。`checkpoints/epoch_1/` から `epoch_5/` までは解析用に保持する。FullはHFモデル、LoRAはadapterなので、同じ `base/` も必要。追加保存間隔は `training.snapshot_every_updates` で指定できる。
- `precision: auto` はBF16対応GPUで混合精度、非対応ならFP32。RTX 3080 10 GBでの適合は未確認。OOM時は全条件のmicroと蓄積回数を同じように変更する。下記のように別の保存先に設定を置き、手順3からやり直す。既存の再開状態と混ぜない。

```bash
ROOT=runs/gpt2_study/exp02
mkdir -p "$ROOT"
CONFIG="$ROOT/study.yaml"
printf '%s\n' 'training: {micro_batch: 1, gradient_accumulation: 16}' > "$CONFIG"
study prepare
study plan
```

設定は [study.yaml](gpt2_study/configs/study.yaml) への部分上書き。変更しない場合は `ROOT` と `CONFIG` を手順3の値のまま使う。seedを変える場合も新しい保存先を推奨する。

## 5. testを使う前に共通epochを決める

```bash
for ep in 1 3 5; do
  CUDA_VISIBLE_DEVICES=0 study dev --all --epoch "$ep" || break
done
```

`dev` はWebNLG devの**同じMulti入力**で1予測あたりの負の対数尤度を測る。手作りの開発用8問にもDirectとRawで答え、空回答率、トークン反復率、長さ、上限到達率を記録する。`development/` 以下の `summary.json` と `predictions.jsonl` で回答の崩れも確認する。この小規模な確認だけで汎用性能は判断できない。学習中の形式別dev損失は予測対象が異なるため、その大小だけで条件の優劣を決めない。

同じepochで4条件を比較する。探索する場合は両手法の試行予算をそろえる。MMLU testやWikiText-2 testを開く前にepoch・学習率・seed・採点係数を確定し、選定理由を記録する。以下の **3は記入例**。E0にはepochが適用されない。

```bash
EPOCH=3
printf 'epoch=%s\nconfig=%s\n' "$EPOCH" "$CONFIG" > "$ROOT/selection.txt"
```

## 6. 保存重みから生成・自動採点・内部解析を行う

```bash
study evaluate --all --epoch "$EPOCH"
study score --all --epoch "$EPOCH"
study ppl --all --epoch "$EPOCH"
for probe in qa_prompt rdf_probe gold_prefix; do
  study extract --all --epoch "$EPOCH" --probe "$probe" || break
done
study analyze --all --epoch "$EPOCH"
study report --epoch "$EPOCH"
```

- `evaluate` はMMLU 4科目の質問本文だけを使う。In 298問、Out 278問。Directは4-shot、15トークン上限、温度0.2。Rawは0-shot、30トークン上限、温度0.8。反復補正なし。設問・モードごとに全モデルでseedを合わせる。1条件だけなら `--all` を `--experiment cpt_multi` などに置き換える。E0単独は `study evaluate --experiment base`。5条件で2,880組、計5,760生成になる。
- `score` は保存した回答を読み込む。初回は `roberta-large` の取得が必要。英語第17層の未補正F1と英語ベースライン補正後のF1を分ける。空回答は両方0、非空回答の補正後の負値は保持、生成エラーは欠測。Direct QAは `未補正F1 × exp(−γ × max(0, 出力トークン数 − τ))`。既定はτ=3、γ=0.05。
- `ppl` はWikiText-2 raw testを改行2個で連結する。窓1,024、stride 512で、系列長−1の予測を1回ずつ数える。E0からの変化率も求める。
- `extract` は同じ入力ID、マスク、位置で12ブロックの出力（最終層は `ln_f` の前）と必要なAttention行を保存する。`qa_prompt` はDirect回答直前、`rdf_probe` はdevの `<text>` 境界、`gold_prefix` は正答の先頭半分（文字数、最低1文字）を与えた末尾。RDFではquery自身を除く。
- `analyze` は抽出済みの各入力について5条件の一致を確認し、主比較4組とE0比較4組を作る。QAとRDFのIDは対応しないため設問ごとに相関させない。層別Cosine・CKA、ヘッド別JS・エントロピー、タグやトリプルへの注意量は観察された関連として解釈する。

### 生成結果を変えずに再採点する

`sensitivity.csv` にτとγの12通りを出力する。それ以外の例を試す場合も元の設定を引き継ぐ。

```bash
python - "$CONFIG" "$ROOT/rescore.yaml" <<'PY'
import sys, yaml
from pathlib import Path
c = yaml.safe_load(Path(sys.argv[1]).read_text())
c.setdefault("evaluation", {}).update(tau=4, gamma=0.03)
Path(sys.argv[2]).write_text(yaml.safe_dump(c))
PY
python -m gpt2_study.run score --root "$ROOT" --config "$ROOT/rescore.yaml" --all --epoch "$EPOCH"
python -m gpt2_study.run report --root "$ROOT" --config "$ROOT/rescore.yaml" --epoch "$EPOCH"
```

生成設定が同一なら `evaluation/qa_*/` の同じ `predictions.jsonl` を使い、`scores/` 以下に別IDで保存する。testを見て主評価の係数を変更しない。

## 7. 相対評価の見積もりとJudgeの切り替え

既定の [judge.yaml](gpt2_study/configs/judge.yaml) はテスト専用の `mock`。本評価の集計からは除外する。`--dry-run` はクライアントを起動せず、APIキーも不要。

```bash
study judge --all --epoch "$EPOCH" --dry-run
```

本評価を計画する段階では、次のどちらかの設定を `$ROOT/judge.yaml` に置く。例のモデルIDと版は実際の値に置き換える。モデル名の候補からAPIのIDを推測しない。

**ローカル例**　チャットテンプレートがあり、Transformersで読み込めるモデルとTokenizerをあらかじめ同じ `HF_HOME` に用意する。ローカルパスの場合も実際の版を記録する。リモートコード実行は無効。

```yaml
backend: local
model_id: "取得済みモデルのIDまたはコンテナ内のパス"
revision: "取得したコミットSHA"
```

**API例**　OpenAI互換のChat Completionsを使う。実行時だけ `JUDGE_API_BASE` にHTTPSのベースURL（必要なら末尾に `/v1`）、`JUDGE_API_KEY` にキーを環境変数で渡す。パス `/chat/completions` は自動で付加する。キーはファイル・コマンド履歴・リポジトリに書かない。`revision` は記録とキャッシュ識別用なので、送信する `model_id` 自体に必要なバージョンを指定する。

```yaml
backend: api
model_id: "提供元で確認したモデルID"
revision: "確認したモデルの版"
api_token_field: max_tokens
send_temperature: true
input_usd_per_million: null
output_usd_per_million: null
```

提供元に合わせて `api_token_field` を `max_completion_tokens`、`send_temperature` を `false` に変更できる。100万トークンあたりの入出力単価が不明なら費用は未算出（`null`）。見積もりは入力文字数からの概算と出力上限を使い、再試行などによる追加料金は含めない。

**ローカルサーバー例**　Ollama、llama.cpp の `llama-server`、vLLM など、OpenAI互換の推論サーバーを別プロセスで起動し、上の `backend: api` の設定で接続する。量子化したモデルも使える。httpとキーなしで接続できるのは、同じ計算機（`localhost`、`127.0.0.1`、`::1`）のサーバーだけ。キーを設定しない場合は認証ヘッダーを送らない。`model_id` にはサーバーに登録した名前、`revision` にはサーバー側で確認できるモデルの版（Ollamaなら `ollama list` のIDなど）を記録する。コンテナ内から接続する場合は、サーバーを同じコンテナで起動するか、コンテナを `--network host` で起動する。

```bash
export JUDGE_API_BASE=http://localhost:11434/v1  # Ollamaの既定のポートの例
unset JUDGE_API_KEY  # 認証不要の場合。外部APIのキーを引き継がない
```

ループバック宛ての通信では、環境変数のプロキシと `.netrc` の認証情報を使わない。認証が必要な場合はローカルサーバー専用のキーを設定する。外部APIに戻すときは接続先とキーを両方設定し直す。

### 本評価前の校正

公開可能な独立の開発用回答ペアを分野・条件が偏らないように約100件選び、`$ROOT/dev_pairs.jsonl` に1行1件で用意する。下は形式確認用の架空例。`question_id` は一意にし、`pair` は設定の4組から選ぶ。人手ラベル `human` は `A`、`B`、`tie`、`both_bad`、`invalid_question` のいずれか。省略時は人手一致率を未測定とする。

```json
{"question_id":"dev-001","public":true,"pair":["cpt_multi","cpt_rdf_multi"],"domain":"in","subject":"geo","question":"What is the capital of Japan?","reference":"Tokyo","A":"Tokyo","B":"Osaka","human":"A"}
```

```bash
JUDGE="$ROOT/judge.yaml"
study judge --all --dev-pairs "$ROOT/dev_pairs.jsonl" --judge-config "$JUDGE" --dry-run
study judge --all --epoch "$EPOCH" --judge-config "$JUDGE" --dry-run
```

実際の採点を行う段階でのみ、対象の行の `--dry-run` を `--execute` に変更する。まず開発用で `calibration.json` の人手一致率、各組の順序一致率・判定不能率、使用量を確認し、Judgeを固定してから本評価に進む。ローカル評価は学習を終了させた後、空いたGPUの別プロセスで実行できる。採点後の集計には同じ設定を指定する。

```bash
study report --epoch "$EPOCH" --judge-config "$JUDGE"
```

- Judgeへの入力は採点指示・質問・正答・匿名化したDirectの2回答。条件名や人手ラベルは送らない。外部送信前に公開可能な内容か確認する。
- 4組 × 576問 × 2順序で4,608判定。`target` は判定枠、`missing` は生成欠測、`unique` は重複排除後、`cache_hits` は成功済み、`remaining` は新たに必要な件数。両順序を元の回答者に戻して照合する。失敗した場合は原因を解消し、同じ条件で再実行する。
- Wは左の勝ち、Lは右の勝ち。勝率は `W / (W + T + L)`、分母0なら未定義。両者不正解、設問不適合、順序不一致、通信・形式エラー、生成欠測は別々に数える。

## 8. レポートと検証範囲

`report` が表示した `reports/<比較ID>/` を開く。未実行の段階があっても部分集計できるので、まず `report.json` の `qa_complete`、`ppl_complete`、`judge_complete`、`analysis_pairs` と各分母を確認する。欠測は0に置換しない。

| ファイル | 読み方 |
|---|---|
| `scores.csv`、`questions.csv` | 5条件の全体・In・Out・科目別の平均、単位、分母、欠測と設問別の終了理由・得点 |
| `contrasts.csv` | E2−E1、E4−E3、E3−E1、E4−E2、各条件−E0、交互作用 (E4−E3)−(E2−E1) |
| `sensitivity.csv` | 同じ生成結果に対する長さ減衰の感度 |
| `judge.csv`、`judge_costs.csv` | 勝敗、採用率、不一致、使用量、費用。各軸は `judge/` 以下の組別 `summary.json` も参照 |
| `costs.csv` | 更新パラメータ数、予測対象数、時間、最大VRAM、重み容量、GPU、精度 |
| `*_layers.png`、`*_heads.png`、`*_scatter.png` | 層別曲線と層間CKA、ヘッド別ヒートマップ、QAの最終層変化と反復率差 |

95%区間は同一設問IDの差を1,000回復元抽出する。学習seed間のばらつきは含まない。既定は単一seed。反復の減少は意味得点や空回答率と併読する。MMLUの結果は分野への転移を、PPLは一般文の予測性能を表す。個々の事実の新規獲得や因果関係までは示さない。

`history/` に各処理の解決済み設定、状態、環境が残る。`plan` は表示専用。モデル別の `run.json` と `environment.json` で学習設定・Git SHA・差分のハッシュ・パッケージ版を確認する。重み・回答・判定原文・ログは専用の `runs/` と `cache/` に保管し、Gitに含めない。

**実装時の検証**　Windows、Python 3.12、PyTorch 2.8.0 CPU、Transformers 4.51.3、PEFT 0.15.2、BERTScore 0.3.13で確認した。合成データの全工程、保存と再開、実データの整形・符号化、キャッシュ済みRoBERTaを使った合成文の採点を検証した。Docker Compose 2.40.3の設定検査で、GPU 1台・2台・CPU用のサービス、プロキシの引き継ぎ、保存先、UID/GIDを確認した。コンテナの実ビルドと起動、研究室のCUDA・2 GPU並行実行、事前学習済みGPT-2の実重みを使う本学習と全件評価、実Judgeの品質・実費は未検証。APIは通信を模擬したテストのみ。

**Docker構成をmainにそろえた際の検証**　コンテナ内のPythonが3.10になるため、Linux、Python 3.10.20、PyTorch 2.8.0 CPUで単体テスト、縮小実験、Judgeの見積もりを確認した。Dockerfileのベースイメージ〜PyTorchの行がmainの `paclic/dockerfile` と一致すること、Docker Compose 2.40.3の `config` で3サービスの設定が展開できることも確認した。イメージの実ビルドと起動は未検証。
