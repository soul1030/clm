# GPT-2 Small の追加学習を1工程ずつ試す

同じ WebNLG の知識を、どんな形式で、どの重みに学習させると、回答や内部表現がどう変わるかを比較する。

| 更新方法 | 言い換え文だけ | トリプルと同じ言い換え文 |
| --- | --- | --- |
| GPT-2 全体を更新 | `cpt_multi` | `cpt_rdf_multi` |
| Attention の LoRA を更新（新規タグの学習は下記） | `lora_multi` | `lora_rdf_multi` |

比較の基準は追加学習前の `base`。各ファイルは単独で動く。番号は読む順番で、別の工程を自動実行することはない。各工程の先頭にある引数と、末尾の保存先を見れば、何を読んで何を作るかが分かる。

## 手元の epoch 5 で、まず8問だけ見る

以下は既存コンテナの `/glm` かリポジトリ直下で実行する。初回の環境構築は末尾を参照。学習済みの実験フォルダを `ROOT` に指定する。

```bash
ROOT=runs/gpt2_study/exp01
E="$ROOT/steps/seed_42/epoch_5"
python gpt2_study/04_prompts.py "$ROOT" dev
head -n 1 "$ROOT/steps/dev_prompts.jsonl" | python -m json.tool
```

`direct` に4組の例と質問、`raw` に質問だけが入る。まず最後の `Answer:` と例同士の区切りを見る。次に1条件だけ生成する。

```bash
python gpt2_study/05_generate.py "$ROOT" cpt_rdf_multi dev
head -n 1 "$E/cpt_rdf_multi/dev.jsonl" | python -m json.tool
python gpt2_study/06_dev.py "$ROOT" cpt_rdf_multi
```

`text` が生成した文字列、`token_ids` が生成した ID 列、`finish` が終了理由。EOS で止まると `eos`、上限に達すると `limit` になる。`cpt_multi` でも同じ設問を実行すると、回答に次の `Question:` が続くかを比較できる。

以前の `base/`、`data/`、`models/` をそのまま読める。**既存の実験では 04 以降を使う。** 新しい生成・解析結果はすべて `$ROOT/steps/` に置く。以前の集計や判定のキャッシュは読まない。同じ出力先でやり直すと結果が置き換わるため、残したい結果は別の場所に保管する。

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

## 新しく学習する場合

初回はモデルとデータを取得する。元の設定と同じく WebNLG の airport、city、building、monument を採用する。一般コーパスは混ぜない。

```bash
ROOT=runs/gpt2_study/rdf_single_01
E="$ROOT/steps/seed_42/epoch_5"
python gpt2_study/01_base.py "$ROOT" --rdf-tags single
python gpt2_study/02_webnlg.py "$ROOT"
head -n 1 "$ROOT/data/train.jsonl" | python -m json.tool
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

従来の分割を再現するには、別の新しい `ROOT` を用意して 01 に `--rdf-tags split` を指定する。**語彙を切り替えたら 02 で ID 列を作り直し、03 で再学習する。** 古い実験の `base/`、`data/`、`models/` はそのまま残す。

同じ WebNLG の train 2,572件、dev 318件で、RDF Multi は1件あたり10トークン短くなる。train 1周の予測位置は `split` で302,608、`single` で276,888。Multi はどちらも177,291。分割間で性能を比べるときは 06 の共通の Multi 文で測る NLL や同じ QA を使う。

### 1条件ずつ学習する

学習は次のうち試す条件の行だけを実行する。毎回同じ Base から始める。

```bash
python gpt2_study/03_train.py "$ROOT" cpt_multi
python gpt2_study/03_train.py "$ROOT" cpt_rdf_multi
python gpt2_study/03_train.py "$ROOT" lora_multi
python gpt2_study/03_train.py "$ROOT" lora_rdf_multi
```

標準は seed 42、5 epoch。実効バッチ16件を2件ずつに分け、予測するトークン数で損失を割ってから勾配を加算する。CPT は学習率 2e-5、LoRA は 1e-4、ランク8。設定は 03 のモデル作成と更新ループに直接書いてある。

- CPT は全層を更新する。`single` の LoRA は Multi と RDF Multi で更新対象を揃え、Attention の LoRA に加えて入力埋め込みと出力層が共有するタグ4行（4 × 768 = 3,072パラメータ）を学習する。既存語彙の行は固定する。タグ4行もアダプタに保存される。
- タグを固定した対照実験は、新しい `ROOT` で 03 の LoRA 両条件に `--freeze-lora-tags` を付ける。`split` では常に Attention の LoRA だけを更新する。
- `models/cpt_multi/seed_42/epochs.jsonl` に各 epoch の train と dev の損失を保存する。どちらも学習と同じ形式。条件間で共通の Multi 文を使った比較には 06 を使う。
- `models/cpt_multi/seed_42/checkpoints/epoch_5/` にモデルが入る。LoRA の場合はアダプタなので `base/model/` も残す。
- 01 と 03 は新規の保存先を使う。途中再開や自動スキップはない。別の条件設定で最初からやり直すときは新しい `ROOT` を使う。
- 03 の `--epochs 20` は学習率のスケジュール全体を20周にする。途中の重みを調べる場合は 05、06、08、09 の `--epoch 3` などで選ぶ。seed は各コマンドの `--seed`、結果フォルダは `$ROOT/steps/seed_42/epoch_3` などに合わせる。

## 本評価と比較

開発用の出力から比較する epoch を決めた後に実行する。例は epoch 5。04 は共通の設問作成、05 以降はモデルごとに必要な処理を選ぶ。

```bash
python gpt2_study/04_prompts.py "$ROOT" test
python gpt2_study/05_generate.py "$ROOT" cpt_rdf_multi test
python gpt2_study/07_score.py "$E/cpt_rdf_multi"
python gpt2_study/08_ppl.py "$ROOT" cpt_rdf_multi
python gpt2_study/14_report.py "$E"
```

- 04 は既存の `data/questions.jsonl` があればそれを読む。新規の場合は MMLU を取得する。in は地理と一般事実の298問、out は形式論理と天文の278問。選択肢はモデルに提示しないため、問題文だけでは解けない設問もある。
- 05 の Direct は上限15トークン、温度0.2。Raw は上限30、温度0.8。4-shot の文面は 04、生成方法は 05 で変える。入力を変えたら比較する全モデルで同じ入力を使う。
- 07 の Direct QA は BERTScore F1 に `exp(-0.05 × max(0, 生成長 − 3))` を掛ける。係数は `--gamma` と `--tau` で変えられる。空回答率、反復率、EOS 率も見る。
- 08 は QA 生成と独立。保存済みの `data/wiki.json` か WikiText-2 test を使う。窓長1,024、移動幅512。
- 14 は `$E/report/` に測定済みの項目を出す。`scores.csv` は平均、`contrasts.csv` は同一設問の差を1,000回再標本化した95%区間、`sensitivity.csv` は長さペナルティの感度、`ppl.csv` は PPL。4条件が揃うと交互作用も出す。学習 seed 間のばらつきは含まない。

## 内部表現だけを調べる

`qa_prompt` では 04 の test 入力だけを使う。05 の回答生成や 07 の採点は不要。次の例は Base と CPT-RDF Multi の比較。

```bash
python gpt2_study/09_extract.py "$ROOT" base qa_prompt
python gpt2_study/09_extract.py "$ROOT" cpt_rdf_multi qa_prompt
python gpt2_study/10_compare.py "$E/base" "$E/cpt_rdf_multi" qa_prompt
python gpt2_study/11_plot.py "$E/comparisons/qa_prompt/base--cpt_rdf_multi.json"
```

| 指定 | 観測する位置 |
| --- | --- |
| `qa_prompt` | 回答前の `Answer:` の末尾 |
| `gold_prefix` | 参照正答の先頭半分を文字単位で付けた末尾 |
| `rdf_probe` | WebNLG dev のトリプルに続く `<text>` の最終 ID。`single` ではタグ全体、`split` では `>`。04 は不要 |

`rdf_probe` の Attention は観測位置自身を除く。タグ領域は `single` で2個、`split` で10個の ID になるため、09・10 の層別比較では同じ分割のモデル同士を使う。

09 の `inputs.json` で文と位置、`hidden.npz` で各ブロック出力、`0.npy` で先頭設問の Attention を確認できる。10 のコサイン類似度は同一設問に対するベクトルの向き、線形 CKA は設問同士の内積のパターンを比較する。11 は比較 JSON の横に `_layers.png` と `_heads.png` を保存する。

## Judge だけを使う場合

2条件の 05 の test 結果があれば実行できる。まず送信件数だけ確認する。

```bash
python gpt2_study/12_judge.py "$E/cpt_multi" "$E/lora_multi"
```

OpenAI 互換の `JUDGE_API_BASE`（Ollama なら末尾が `/v1` の URL）と `JUDGE_MODEL` を環境変数に置く。HTTPS でキーが必要な場合は `JUDGE_API_KEY` も使う。HTTP ではキーを送らない。設問、参照正答、2回答を指定先に送信する。次の例は2問を順序違いで合計4回判定する。

```bash
python gpt2_study/12_judge.py "$E/cpt_multi" "$E/lora_multi" --limit 2 --send --output "$E/trial.jsonl"
python gpt2_study/13_verdicts.py "$E/trial.jsonl"
```

全問なら `--limit` を外し、別の新しいファイル名を使う。判定の再利用や自動再試行はない。13 は AB と BA の順序を戻し、両順序が一致した A、B、tie だけを勝率の分母に含める。JSON として読めない応答は原文が残り、集計時にその箇所で止まる。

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

マウントは実験用のコード・結果・キャッシュの3件と共有4件で計7件。コンテナ内の作業場所は `/glm`。コードはホスト側で編集する。2 GPU 用は `docker compose -f docker-compose.yml --profile dual up -d --build gpt2-2gpu`。プロセスごとに `CUDA_VISIBLE_DEVICES=0` または `1` を指定して別の条件を動かす。
