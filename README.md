# GPT-2 Small の追加学習を1工程ずつ試す

同じ WebNLG の知識を、どんな形式で、どの重みに学習させると、回答や内部表現がどう変わるかを比較する。

| 更新方法 | 言い換え文だけ | トリプルと同じ言い換え文 |
| --- | --- | --- |
| GPT-2 全体を更新 | `cpt_multi` | `cpt_rdf_multi` |
| Attention の LoRA を更新（新規タグの学習は下記） | `lora_multi` | `lora_rdf_multi` |

比較の基準は追加学習前の `base`。5条件をまとめて試すには [run.py](gpt2_study/run.py) を使う。各工程も単独で実行できる。例えば `python gpt2_study/03_train.py` は指定した1条件だけを学習する。

## 5条件を順番に実行する

ホストの [config_experiment.py](gpt2_study/config_experiment.py) で `RUN_NAME`、`SEED`、`TRAIN_EPOCHS`、`EVAL_EPOCH`、`SPLIT` を確認し、コンテナ内の `/glm` で実行する。

```bash
python gpt2_study/run.py
```

1. 既存の Base と WebNLG データを使う。未準備なら 01・02 で用意する。04 は全条件で共通のプロンプトを毎回1回だけ作る。
2. `base` → `cpt_multi` → `cpt_rdf_multi` → `lora_multi` → `lora_rdf_multi` の順に1条件ずつ実行する。`CONDITION` は自動で切り替わり、設定ファイルの内容は変わらない。各工程が設定を読み直すため、実行中の編集は後続工程にも反映される。
3. `base` は学習しない。残りの4条件は `EVAL_EPOCH` の重みがあれば再利用し、新規の条件だけ 03 で学習する。既存の学習先に指定した重みがない場合は、処理を始める前に対象のパスを表示して停止する。

| `SPLIT` | 5条件それぞれで実行 | 5条件が揃った後 |
| --- | --- | --- |
| `"dev"`（既定） | 05 で8問を生成、06 で WebNLG dev と生成結果を評価 | Multi NLL、Direct と Raw の平均生成トークン数を一覧表示 |
| `"test"` | 05 で本評価の回答を生成、07 で採点、08 で PPL を計算、09 で `PROBE` の特徴を抽出 | 10・11 で `LEFT` と `RIGHT` を比較して描画、14 で全条件を CSV に集計 |

**Judge が外部に送信するのは `SPLIT = "test"` かつ `JUDGE_SEND = True` の場合だけ。** この場合は最後に 12・13 で `LEFT` と `RIGHT` の1組を判定・集計する。初期値は `False`。

開発評価の後、同じ `RUN_NAME` と seed のまま `SPLIT = "test"` に変えてもう一度実行すれば、保存済みの重みを使って本評価できる。**再実行すると該当する生成・評価結果は更新される。** 重みの再利用は保存先と epoch で決まり、過去の学習設定とは照合しない。タグ分割や学習率などを変えて学習し直すときは新しい `RUN_NAME` を使う。

## 設定を変える場所

| ファイル | いつ編集するか | 主な変数 |
| --- | --- | --- |
| [config_experiment.py](gpt2_study/config_experiment.py) | 実験や評価の条件を変えるとき | `RUN_NAME`、`CONDITION`、`RDF_TAGS`、`SEED`、`TRAIN_EPOCHS`、`EVAL_EPOCH`、`SPLIT` |
| [config_common.py](gpt2_study/config_common.py) | 実験全体の前提を変えるとき | `BASE_MODEL`、`RUNS_DIR`、`CACHE_DIR`、対象カテゴリと科目、評価モデル、PPL の窓幅 |

普段は **ホスト側で `gpt2_study/config_experiment.py` を編集して保存し、コンテナの `/glm` で実行する**。各ファイルが起動時に設定を読み込む。Docker の再ビルドは不要。以前のコマンド引数は使わない。初回の環境構築は末尾を参照。

```python
RUN_NAME = "rdf_single_01"   # 1組の実験の保存先
CONDITION = "cpt_rdf_multi"  # 今回学習する、または評価する1条件
SEED = 42
RDF_TAGS = "single"
FREEZE_LORA_TAGS = False
TRAIN_EPOCHS = 5
EVAL_EPOCH = TRAIN_EPOCHS
SPLIT = "dev"
```

- `RUN_NAME` が同じなら、4条件で同じ Base とデータを使う。`CONDITION` を変えると、読み書きする重みと結果のフォルダが切り替わる。
- `ROOT` は `runs/gpt2_study/<RUN_NAME>/`、`EPOCH_DIR` はその中の `steps/seed_<SEED>/epoch_<EVAL_EPOCH>/`、`RESULT_DIR` はさらにその下の `<CONDITION>/`。この3つは自動で決まる。
- 学習済みの結果を見るときは、既存の `RUN_NAME`、`SEED`、`EVAL_EPOCH` に合わせて **04 以降** を使う。旧版で作った `base/`、`data/`、`models/` も読める。
- 入力の例示や生成パラメータだけを変えて同じ保存先で再実行すると、プロンプトや生成結果が置き換わる。残したい出力は先に別の場所に保管する。

## 手元の epoch 5 で、まず8問だけ見る

例として `runs/gpt2_study/exp01/` がある場合、実験設定で次の値に合わせる。

```python
RUN_NAME = "exp01"
CONDITION = "cpt_rdf_multi"
SEED = 42
EVAL_EPOCH = 5
SPLIT = "dev"
```

```bash
python gpt2_study/04_prompts.py
head -n 1 runs/gpt2_study/exp01/steps/dev_prompts.jsonl | python -m json.tool
python gpt2_study/05_generate.py
head -n 1 runs/gpt2_study/exp01/steps/seed_42/epoch_5/cpt_rdf_multi/dev.jsonl | python -m json.tool
python gpt2_study/06_dev.py
```

04 の `direct` に例示と質問、`raw` に質問だけが入る。05 の `text` は生成した文字列、`token_ids` は生成した ID 列。`finish` は EOS で止まると `eos`、上限に達すると `limit` になる。`CONDITION = "cpt_multi"` に変えて 05 と 06 を実行すると、同じ設問で次の `Question:` が続くかを比較できる。

## 何を変えたいかで選ぶ

| ファイル | 読むもの | 作るもの |
| --- | --- | --- |
| [01_base.py](gpt2_study/01_base.py) | GPT-2 Small | `base/model/`、`base/tokenizer/` とタグの分割例 |
| [02_webnlg.py](gpt2_study/02_webnlg.py) | WebNLG、語彙 | `data/train.jsonl`、`data/dev.jsonl` |
| [03_train.py](gpt2_study/03_train.py) | Base、学習・開発 ID 列 | 1条件の各 epoch の重みと損失 |
| [04_prompts.py](gpt2_study/04_prompts.py) | 手作り8問か MMLU の設問 | `steps/dev_prompts.jsonl` または `steps/test_prompts.jsonl` |
| [05_generate.py](gpt2_study/05_generate.py) | 1モデル、選んだ入力 | 条件ごとの `dev.jsonl` または `test.jsonl` |
| [06_dev.py](gpt2_study/06_dev.py) | 1モデル、WebNLG dev、8問の生成結果 | `dev_summary.json` |
| [07_score.py](gpt2_study/07_score.py) | `test.jsonl`、RoBERTa | 設問別の `scores.jsonl` |
| [08_ppl.py](gpt2_study/08_ppl.py) | 1モデル、WikiText-2 | `ppl.json` |
| [09_extract.py](gpt2_study/09_extract.py) | 1モデル、共通の入力 | 入力、隠れ状態、Attention |
| [10_compare.py](gpt2_study/10_compare.py) | 2条件の保存済み特徴 | コサイン類似度、CKA、JS、エントロピーの JSON |
| [11_plot.py](gpt2_study/11_plot.py) | 比較 JSON 1個 | 層別とヘッド別の PNG |
| [12_judge.py](gpt2_study/12_judge.py) | 2条件の Direct 回答 | 判定予定件数。送信時は判定原文も保存 |
| [13_verdicts.py](gpt2_study/13_verdicts.py) | 判定原文 | 順序を照合した判定と集計 |
| [14_report.py](gpt2_study/14_report.py) | 各条件の採点結果、PPL | 条件別平均、差と区間、感度分析、PPL の CSV |
| [20_summary.py](gpt2_study/20_summary.py) | 各条件の `scores.jsonl` | 5条件 × all・in・out の7指標を端末に表示 |

## 新しく学習する場合

新しい `RUN_NAME` を設定して 01 と 02 を1回ずつ実行する。例では `RUN_NAME = "rdf_single_01"`、`RDF_TAGS = "single"` を使う。WebNLG の airport、city、building、monument を採用し、一般コーパスは混ぜない。

```bash
python gpt2_study/01_base.py
python gpt2_study/02_webnlg.py
head -n 1 runs/gpt2_study/rdf_single_01/data/train.jsonl | python -m json.tool
```

### RDF タグの分割を選ぶ

01 の既定値 `single` は4タグを特殊トークンとして登録する。GPT-2 Small の語彙は50,257から50,261になる。各タグの初期ベクトルは、元の分割でそのタグを構成していた埋め込みの平均。Base と4条件で同じ初期値を使う。

| 02 での表記 | 従来の `split` | `single` の ID |
| --- | ---: | ---: |
| `<triples>` | 4個 | 50257 |
| `</triples>` | 4個 | 50258 |
| `<text>` | 3個 | 50259 |
| `</text>` | 3個 | 50260 |
| `<\|endoftext\|>` | 1個 | 50256 |

タグの直前の空白もタグに含めるため、02 の復号例では `</triples><text>` のように詰まって見える。JSONL の `text.rdf_multi` には元の空白を残す。両形式とも `ids` の末尾に EOS を1個付ける。`</text>` は EOS と別の ID で、生成の停止条件は従来通り EOS または長さ上限。

従来の分割を再現するには、新しい `RUN_NAME` と `RDF_TAGS = "split"` を設定して 01 を実行する。**語彙を切り替えたら 02 で ID 列を作り直し、03 で再学習する。** 古い実験の `base/`、`data/`、`models/` はそのまま残す。

同じ WebNLG の train 2,572件、dev 318件で、RDF Multi は1件あたり10トークン短くなる。train 1周の予測位置は `split` で302,608、`single` で276,888。Multi はどちらも177,291。分割間で性能を比べるときは 06 の共通の Multi 文で測る NLL や同じ QA を使う。

### 1条件ずつ学習する

実験設定で `CONDITION = "cpt_rdf_multi"` として実行する。次に `CONDITION = "lora_rdf_multi"` に変更して同じコマンドを実行すれば、同じ Base から LoRA の学習を始められる。`cpt_multi` と `lora_multi` も同じ手順。`base` は学習不要。

```bash
python gpt2_study/03_train.py
```

標準は seed 42、5 epoch。実効バッチ16件を2件ずつに分け、予測するトークン数で損失を割ってから勾配を加算する。学習率は `CPT_LR = 2e-5`、`LORA_LR = 1e-4`。ランクは `LORA_RANK = 8`。

- CPT は全層を更新する。`single` の LoRA は Multi と RDF Multi で更新対象を揃え、Attention の LoRA に加えて入力埋め込みと出力層が共有するタグ4行（4 × 768 = 3,072パラメータ）を学習する。既存語彙の行は固定する。タグ4行もアダプタに保存される。
- 追加タグを固定する対照実験では `FREEZE_LORA_TAGS = True` にする。`split` では常に Attention の LoRA だけを更新する。
- `ROOT` の下の `models/<CONDITION>/seed_<SEED>/epochs.jsonl` に学習・開発損失、`checkpoints/epoch_5/` などに各 epoch の重みを保存する。LoRA では `base/model/` も残す。
- 01 と 03 は既存の保存先に上書きしない。学習条件を変えて同じモデル名・seed でやり直すときは新しい `RUN_NAME` を使う。
- `TRAIN_EPOCHS = 20` は学習率のスケジュール全体を20周にする。既存の5周目を評価したいときは `EVAL_EPOCH = 5` にする。03 の再実行は不要。

## 本評価と比較

実験設定で `SPLIT = "test"` とし、`EVAL_EPOCH` を評価する重みに合わせる。04 は共通で1回、05・07・08 は `CONDITION` を切り替えて評価したいモデルごとに実行する。14 は同じ seed・epoch で保存済みの各条件を集計する。

```bash
python gpt2_study/04_prompts.py
python gpt2_study/05_generate.py
python gpt2_study/07_score.py
python gpt2_study/08_ppl.py
python gpt2_study/14_report.py
```

- 04 は既存の `data/questions.jsonl` があればそれを読む。新規の場合は MMLU を取得する。in は地理と一般事実の298問、out は形式論理と天文の278問。選択肢はモデルに提示しないため、問題文だけでは解けない設問もある。
- 05 の Direct は上限15トークン、温度0.2。Raw は上限30、温度0.8。例示は `SHOTS = DEFAULT_SHOTS` で4例、`SHOTS = []` で例示なしにできる。長さと温度は `DIRECT_MAX_TOKENS`、`DIRECT_TEMPERATURE`、`RAW_MAX_TOKENS`、`RAW_TEMPERATURE` で変える。例示を変えたら 04 で入力を作り直し、比較する全モデルに同じ入力を使う。
- 07 の Direct QA は BERTScore F1 に `exp(-0.05 × max(0, 生成長 − 3))` を掛ける。係数は `GAMMA` と `TAU` で変えられる。空回答率、反復率、EOS 率も見る。
- 08 は QA 生成と独立。保存済みの `data/wiki.json` か WikiText-2 test を使う。窓長1,024、移動幅512。
- 14 は `EPOCH_DIR` の下の `report/` に測定済みの項目を出す。`scores.csv` は平均、`contrasts.csv` は同一設問の差を1,000回再標本化した95%区間、`sensitivity.csv` は長さペナルティの感度、`ppl.csv` は PPL。4条件が揃うと交互作用も出す。学習 seed 間のばらつきは含まない。

## 5条件の回答をドメイン別に比較する

07 で採点した後、`config_experiment.py` の `RUN_NAME`、`SEED`、`EVAL_EPOCH` を見たい実験に合わせる。20 は単独で実行できる。`CONDITION` の切り替えや 14 の実行は不要。

```bash
python gpt2_study/20_summary.py
```

`EPOCH_DIR/<条件名>/scores.jsonl` を読み、条件ごとに `all`、`in`、`out` の順で設問数 `n` と平均値を表示する。`all` は全設問を1問ずつ同じ重みで数える。ファイルがない条件や空の条件は名前を表示して飛ばす。結果ファイルは変更しない。

| 列 | 意味 |
| --- | --- |
| `D.BERT` / `R.BERT` | Direct / Raw のベースライン補正済み BERTScore F1 |
| `D.QA` | 補正前の Direct の F1 に長さペナルティを掛けた値 |
| `D.rep` / `R.rep` | 各回答中のトークン bigram 反復率の平均 |
| `D.EOS` / `R.EOS` | EOS で終了した回答の割合（0～1） |

別の配置で `/glm/results/<条件名>/test_eval.jsonl` を読む場合は、20 の先頭で `SCORE_DIR = "/glm/results"`、`SCORE_FILE = "test_eval.jsonl"` に変更する。表示する列は `METRICS` で選べる。

## 内部表現だけを調べる

`PROBE = "qa_prompt"` では 04 の test 入力だけを使う。05 の回答生成や 07 の採点は不要。例として Base と CPT-RDF Multi を比べる場合は、次の順で実験設定を変える。

1. `CONDITION = "base"` にして `python gpt2_study/09_extract.py` を実行する。
2. `CONDITION = "cpt_rdf_multi"` にして、もう一度 09 を実行する。
3. `LEFT = "base"`、`RIGHT = "cpt_rdf_multi"` にして 10 と 11 を実行する。

```bash
python gpt2_study/10_compare.py
python gpt2_study/11_plot.py
```

| 指定 | 観測する位置 |
| --- | --- |
| `qa_prompt` | 回答前の `Answer:` の末尾 |
| `gold_prefix` | 参照正答の先頭半分を文字単位で付けた末尾 |
| `rdf_probe` | WebNLG dev のトリプルに続く `<text>` の最終 ID。`single` ではタグ全体、`split` では `>`。04 は不要 |

`rdf_probe` の Attention は観測位置自身を除く。タグ領域は `single` で2個、`split` で10個の ID になるため、09・10 の層別比較では同じ分割のモデル同士を使う。

09 の `inputs.json` で文と位置、`hidden.npz` で各ブロック出力、`0.npy` で先頭設問の Attention を確認できる。10 のコサイン類似度は同一設問に対するベクトルの向き、線形 CKA は設問同士の内積のパターンを比較する。11 は比較 JSON の横に `_layers.png` と `_heads.png` を保存する。

## Judge だけを使う場合

05 の `test.jsonl` がある2条件を選ぶ。まず次の値で `python gpt2_study/12_judge.py` を実行すると、件数と保存先だけを確認できる。2問を順序違いで判定するので計4リクエストになる。

```python
LEFT = "cpt_rdf_multi"
RIGHT = "lora_rdf_multi"
JUDGE_SEND = False
JUDGE_LIMIT = 2
JUDGE_FILENAME = "trial.jsonl"
```

OpenAI 互換の `JUDGE_API_BASE`（Ollama なら末尾が `/v1` の URL）と `JUDGE_MODEL` は環境変数に置く。HTTPS でキーが必要な場合は `JUDGE_API_KEY` も使う。HTTP ではキーを送らない。API キーは Python の設定ファイルに書かない。

実際に送信するときだけ `JUDGE_SEND = True` にして 12 を実行する。設問、参照正答、2回答を指定先に送信する。送信後は `False` に戻す。13 は同じ `LEFT`、`RIGHT`、`JUDGE_FILENAME` の判定原文を読み込む。

```bash
python gpt2_study/12_judge.py
python gpt2_study/13_verdicts.py
```

全問を判定する場合は `JUDGE_LIMIT = None`、`JUDGE_FILENAME = None` にする。保存先は `EPOCH_DIR` の下の `judge/<LEFT>--<RIGHT>.jsonl`。12 は新しいファイルだけを作る。API が返した終了理由は `finish_reason` に記録する。以前の結果もそのまま集計できる。

### 判定原文が保存済みの場合

同じ実験・比較条件・ファイル名のまま `python gpt2_study/13_verdicts.py` だけを実行する。13 は API を呼ばず、判定原文を保持して、同じフォルダに次の3ファイルを作り直す。

| ファイル | 内容 |
| --- | --- |
| `*.verdicts.jsonl` | 設問ごとに BA の左右を戻し、AB と照合した結果。片方でも JSON が不完全、形式が不正、または応答が欠けている場合は `error` とする。 |
| `*.summary.json` | `counts.error` は該当する設問数。勝率は両順序で総合判定の一致した A、B、tie を分母とし、A の件数を分子にする。分母が0なら `null`。 |
| `*.errors.jsonl` | 不正な応答ごとの記録。`line` は原文ファイルの行番号（1始まり）。`question_id` と `order` で対象を特定する。`detail` 中の行番号はその応答内の位置。 |

両順序とも読めなかった場合、エラー記録は2件、設問は1問と数える。片方の行がない場合は `missing_order` を記録する。外側の JSONL 行自体が壊れていたら `invalid_jsonl`、設問 ID や提示順を取得できなければ `invalid_row` として行番号を残す。設問数 `n` は ID と提示順を読み取れた設問の数。

## Docker で起動する

[一般の起動設定とモデル共有設定](docker-compose.yml) は同じファイルの `x-study.volumes` にある。実験用プロジェクトは `gp23a118-gpt2-experiments`。検証用の `clm-gpt2` と実験用の `clm-experiments` は同じ親ディレクトリに置く。

| 保存対象 | ホストでの保存先 |
| --- | --- |
| GPT-2 Small と RoBERTa-large のキャッシュ、および各モデルのダウンロード用ロック | `../clm-gpt2/cache/gpt2_study/hf/hub/` 配下の4ディレクトリ |
| WebNLG、MMLU、WikiText-2、その他のモデル、HF の認証情報 | 実験用の `./cache/` |
| Base の保存コピー、追加学習の重み、評価結果 | 実験用の `./runs/` |

共有する4か所は両環境から読み書きできる。共有モデルを削除すると検証用にも影響する。

### 初回の準備

ホストの実験用ディレクトリで実行する。以前の共有設定を使っていた場合は `unset COMPOSE_FILE` を実行する。以下は `-f docker-compose.yml` を明示するので、以前の override ファイルを開く必要はない。

```bash
cd ~/CPTvsLoRA/clm-experiments
mkdir -p runs cache/gpt2_study/hf/hub/.locks
touch .env
HUB=../clm-gpt2/cache/gpt2_study/hf/hub
for model in models--openai-community--gpt2 models--roberta-large; do
    mkdir -p "$HUB/$model" "$HUB/.locks/$model"
done
```

別の場所を使う場合は、実験用の `.env` に `HF_SHARED_HUB=/実際の絶対パス/cache/gpt2_study/hf/hub` を設定し、上記の `HUB` も同じパスにする。検証用がない場合も、実験用の任意のキャッシュディレクトリを指定できる。

### 起動と確認

実行中の実験があれば終了を待つ。設定変更後の `up` でコンテナが再作成される。GPU 番号は割り当てに合わせる。

```bash
export CLM_UID="$(id -u)" CLM_GID="$(id -g)"
export GPT2_GPU=0
docker compose -f docker-compose.yml config --quiet
docker compose -f docker-compose.yml up -d --build gpt2
docker inspect "$(docker compose -f docker-compose.yml ps -q gpt2)" \
  --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}'
docker compose -f docker-compose.yml exec gpt2 bash
```

マウントは実験用のコード・結果・キャッシュの3件と共有4件で計7件。コンテナ内の作業場所は `/glm`。コードはホスト側で編集する。2 GPU 用は `docker compose -f docker-compose.yml --profile dual up -d --build gpt2-2gpu`。プロセスごとに `CUDA_VISIBLE_DEVICES=0` または `1` を指定する。1つ目の 03 が学習条件と保存先を表示した後に `CONDITION` を変更して2つ目を起動すると、それぞれ起動時の設定で動く。
