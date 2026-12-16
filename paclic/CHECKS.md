# 元コードとの入出力比較

同一入力で元コードと比べた結果をまとめます。[集計と SHA-256](comparison_results.json) に検証環境、各系列の件数、ハッシュ、差分を記録しました。元資料のモデル重みがないため、**生成の比較には同じ縮小 Base を使用しました**。論文規模の学習と掲載値の一致は未検証です。

## 一致した範囲

| 比較対象 | 元コードで実行した処理 | 結果 |
|---|---|---|
| WikiText-2 の Unigram | `tokenizer._build_custom_tokenizer` | 全8,000件で ID に対応する文字列とスコアが一致 |
| RDF 追加記号 | `main.py` の6記号追加処理 | 同じ基礎モデルに追加した `rdf.model` がバイト単位で一致 |
| WikiText-2 / 103 の train・validation | `dataset._worker_process_split` | 4系列すべてでトークン数と ID 列の SHA-256 が一致 |
| WebNLG の4形式 × train・dev・test | `prepare_finetune_data.main` と `dataset.tokenize_to_chunks` | 12系列で行の内容・順序、EOS を含む全 ID が一致 |
| 12層・幅768・seed 42 の初期モデル | `model.LanguageModel` の順伝播 | A2、B2 の train 先頭各1,024トークンで全 logit の最大絶対差 0 |
| 縮小モデルでの更新 | `trainer.train_model` | Multi と RDF Multi の SLM 有効・無効、n=1 の計4条件で、各12更新後の全パラメータと最終マイクロバッチの logit の最大絶対差 0 |
| MMLU の入力 | `prepare_mmlu_dataset` と `build_few_shot_prompt` | 576問の本文、選択肢、正答、分野、4例付きのプロンプトが一致 |
| 選択式評価 | `evaluate_mmlu_official_logits` | `A.` 形式の4例付き入力で、576問すべての選択結果と正誤判定が一致 |

一致数は新旧の出力が同じだった件数です。MMLU の正答数を表すものではありません。旧版の自由生成から正規表現で記号を抽出する方法は式5の比較に使っていません。

### 前処理と学習の比較条件

- 共有版のデータ取得を固定済み Parquet に置き換え、並列処理の完了順を入力順に固定しました。WikiText は両方を4,096行ずつに分け、最終端数も処理しました。元の実行では CPU 数によって分割位置や端数が変わるため、過去に保存された並びまで特定できません。
- WikiText-2 train は2,636,876トークン、WikiText-103 train は131,749,364トークン、両 validation は各102,671トークンです。ID 列はリトルエンディアンの符号なし16ビット整数に揃えました。旧版の `.pt` と今回の `.bin` は保存形式が異なります。
- 順伝播の比較は学習前の CPU・FP32 です。出力形状は A2 が `[1,1024,8000]`、B2 が `[1,1024,8006]` です。
- 更新比較では、2層・幅64、系列長48、マイクロバッチ2、勾配蓄積2、warmup 2、dropout 有効としました。新実装の実バッチを24回分記録し、初期重み・乱数状態とともに旧版に渡しました。SLM 有効時は同じ参照損失を旧版の読み込み位置に与えました。ここで検証したのは同じ入力からの更新です。混合の抽出方法と旧版のオフライン参照損失作成は比較の対象外です。

## 生成と採点で変わる部分

縮小 Base に同じ重みを読み込み、問番号 i（0始まり）について Raw は `42 + 2i`、Direct はその次の seed に両実装の乱数を揃えました。旧版の `generate_text` に対する完全一致数は以下の通りです。いずれも全576問で、生成 ID 列とデコード後の文章の一致数は同じでした。

| 生成条件 | 質問のみの Raw | 4例付き Direct QA |
|---|---:|---:|
| `--generation original` | 576 / 576 | 576 / 576 |
| `--generation causal`（既定） | 5 / 576 | 117 / 576 |

旧版はキャッシュ作成時に因果マスクがなく、終了判定が無効です。既定ではマスクを有効にし、EOS で止めます。この2点を合わせて変えた場合の結果です。学習済みモデルでの一致率や性能差は推定できません。

単語数と単語 bigram 反復率は、各モードで新旧両方の生成文を旧関数と新関数に通して一致しました。一方、同一の Direct 出力でも、旧版の単語数から式6のトークン数に変えると **534 / 576問で減衰係数が変わりました**。今回の Direct QA は正答との BERTScore F1 を使い、旧版の同義語や部分一致の特別扱いを行いません。`--generation original` でも採点は論文式のままです。

## データ上の注意

- 元の語彙では B2 train の 973,317トークン中62,214個（6.39%）が UNK です。A2 は239,201個中145個です。RDF 内のアンダースコアなどが失われます。
- MMLU の設問本文に UNK があるのは62問です。形式論理126問のうち28問では、文字列の異なる選択肢の位置を入れ替えても入力 ID 列が変わりません。25問では正答を含みます。除外せず全576問を集計し、該当 ID と選択肢の組を `data/manifest.json` に記録します。
- 元コードの整形処理は複数行の結合後に `<[^>]+>` などを取り除くため、離れた記号の間も消えることがあります。WikiText validation は空行を除いて結合すると1,144,610文字、整形後は417,442文字です。元データ準拠のため同じ処理を残しました。
- WebNLG v3 の train と dev には共通のグラフが2件、train と test には3件あります。レコード単位で分割した結果です。モデルの最終評価には MMLU を使います。
- 比較用の `--data-mode paper` では WebNLG 2017 の train 2,572件・参照文6,601件、dev 322件・参照文812件でした。BPE の系列内 UNK と MMLU の選択肢衝突はいずれも0件でした。データの版・形式・語彙を同時に変えるため、結果の差をトークナイザだけの効果とは解釈できません。

## 再実行

Windows、Python 3.12.14、PyTorch 2.8.0 の CPU 環境で確認しました。`paclic` で実行し、`--original` には `main.py` や `dataset.py` を含む、信頼できる共有版のディレクトリを指定してください。比較用スクリプトはその Python コードを実行します。CPU 版 PyTorch を使うか、CUDA のある環境では `CUDA_VISIBLE_DEVICES=-1` を設定します。

```bash
python -m pip install -r requirements-compare.txt
python -m unittest discover -s tests -v
python run.py prepare
python run.py pilot --suite full --with-bert
python run.py pilot --suite full --with-bert --generation original
python compare_wiki.py --original /path/to/iroha-machine --report runs/wiki.json
python compare_forward.py --original /path/to/iroha-machine --report runs/forward.json
python compare_original.py --original /path/to/iroha-machine --report runs/io.json
python run.py prepare --data-mode paper
python run.py pilot --data-mode paper --suite core --with-bert
```

単体テストは16件すべて成功しました。縮小実験では、元データの両生成設定で各33モデル、比較用のデータで3モデルを各4問ずつ BERTScore まで実行し、保存された長さと Direct QA の計算式を照合しました。全576問の新旧比較は別途、縮小 Base で行いました。GPU での学習、Docker 上の動作、全33モデルの全問採点は未検証です。
