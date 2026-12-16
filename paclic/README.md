# PACLIC 継続事前学習の再現実験

同じ Base から始めて、学習データの形式、SLM の有無、WikiText の混合比によって MMLU の回答がどう変わるかを調べます。継続事前学習の数値と評価式は論文の表1・表3・式2〜6、既定のデータとトークナイザは共有版 `iroha-machine` に合わせています。

**元コードとの入出力比較は [CHECKS.md](CHECKS.md) にまとめました。** 全量のデータ準備と縮小モデルの動作を確認しました。論文規模での学習と掲載スコアの再現は未検証です。

## 実行手順

`paclic` 内で実行します。検証環境は Python 3.12、PyTorch 2.8 です。本実験では CUDA 版 PyTorch と GPU 1台を使います。初回は公開データを取得し、BERTScore を使うときに RoBERTa-large も取得します。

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

全条件を続けて実行するには `python run.py all --suite full` を使います。完了済みで条件が一致する重みは再利用します。表のモデル数には、SLM の参照モデルを含めていません。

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
- 既定の `--generation causal` はプロンプトも因果マスク付きで処理し、EOS の ID 3 で停止します。**元コードとの照合**には `python run.py eval --suite core --generation original` を使います。旧版ではキャッシュ初期化時のマスクがなく、終了判定に使った PAD の ID 0 が無効扱いになるため、Direct は毎回15トークンに達し、式6の減衰係数が約0.549で固定されます。生成設定で学習と MCQ は変わりません。
- **反復を抑える補正なしの評価**には `python run.py eval --suite core --no-penalty` を使います。presence penalty と frequency penalty を 0 にして、結果を `evaluation/causal-no-penalty/` に保存します。既定の評価結果は残り、学習のやり直しも不要です。補正は生成した語だけでなく、質問文や4例に出た語にもかかります。論文には補正の記述がないため、反復率は両方で比べてください。

## 出力と追試

`runs/paper/` が本実験、`runs/pilot/` が縮小実験です。`--data-mode paper` では `runs/paper-inputs/` の下に分けます。データは `data/manifest.json`、学習条件と親モデルのハッシュは各モデルの `run.json`、評価は `evaluation/causal/full-bert/core/scores.json` などに記録します。同じフォルダの JSONL に質問 ID・生成 ID・文章・終了理由・得点を保存します。同じ評価条件で再実行すると結果を更新します。`experiments.json` の `evaluation` の値を直接変えた場合も同じ場所に上書きするので、残したい結果は先にフォルダ名を変えてください。`--limit 2 --skip-bert` は各科目2問の簡易評価で、Direct QA 得点は出しません。

検証間隔ごとに保存した `resume.pt` から同じコマンドで再開できます。途中の重みを残す場合は `--snapshot 2500` を付けます。メモリが不足する場合は全段階で `--micro 2 --root runs/m2` を指定します。マイクロバッチは SLM の選択にも影響するため、比較時には固定してください。設定や学習コードを変えた場合は `--root` を分けます。

追加条件は `experiments.json` の `variants` 配列に例えば `{"from":"exp_G_finetune_B2_Inclusive^1","name":"B2_n2","set":{"N":2}}` を追加し、`python run.py plan --suite variants` で確認します。標準32条件と共通の Base はそのまま使えます。
