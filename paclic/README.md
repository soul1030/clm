# PACLIC ｜ 継続事前学習の実験設定

論文「Structured and Natural Language Data in Continued Pre-Training: Towards Understanding Knowledge Representation and Accessibility in Language Models」の継続事前学習を、1つのGPUで動かせるように整理した実験用フォルダです。層数、学習率、更新回数、混合比などの設定値は論文の表1〜3と式2〜6に、文章データの作り方とトークナイザーは元のコード（共有版の iroha-machine）に合わせます。Config、LanguageModel、層定義、テキスト整形、4-shot 例は共有版のものを使い、元のフォルダは変更しません。

**目的**　同じBaseから分岐させ、MultiとRDF Multiで反復率が変わるかを調べます。原著の実行ログや重みがなくても学習を開始できます。これは記載条件の再構成であり、保存済みスコアの一致を保証しません。

## 最初の操作

`paclic` ディレクトリ内で実行します。Python 3.12、PyTorch 2.8の環境でテストしました。GPU本実験は、研究室のCUDA版PyTorchが入った環境で実行してください。最初に公開データのダウンロードが必要です。

```bash
python -m pip install -r requirements.txt
python run.py plan
python run.py pilot
```

- **plan** は設定確認のみ。データを取得せず学習も開始しません。
- **pilot** は既定でCPU、2層、幅64、学習長48、各段階2更新、4科目各1問で動作確認します。結果は runs/pilot に保存します。BERTScoreも試す場合は `python run.py pilot --with-bert`。初回は追加でRoBERTa-largeの重みを取得します。
- **本実験** は1 GPUを想定。以下は処理を分けて実行する例です。最初の学習は参照モデルとBaseの構築を含み、時間がかかります。準備済みデータと完了済みの重みは同じ条件なら再利用します。

```bash
python run.py prepare
python run.py train --suite core
python run.py eval --suite core
```

まとめて実行する場合は `python run.py all --suite core`。CUDA機器を選ぶ場合はシェルの CUDA_VISIBLE_DEVICES で指定します。メモリに余裕がなければ最初から全コマンドに `--micro 2 --root runs_m2` を付けます。比較中は同じ値に揃えてください。実効バッチは勾配蓄積で維持します。モデルの保存先を変えたい場合も --root を使えます。

## 条件選択

| --suite | 学習・評価対象 | 主な使い方 |
|---|---|---|
| core（既定） | Base、Multi ONとRDF Multi ONのn=1 | まず行う3モデル比較 |
| reverse | coreと同じ2系列のn=5を追加 | 混合倍率を変えたときの反復率の逆転を検証 |
| n1 | Baseとn=1の8条件 | 構造とSLMの比較 |
| full | Baseと全32条件 | 4形式 × SLM 2通り × n 4通り |
| base | Baseのみ | 事前学習まで |
| variants | Baseと、値を変えて追加した条件 | 下の「値を変えた条件を足す」 |
| 個別の実験ID | Baseと指定の継続学習1条件 | 例は下記 |

いずれもSLM用の小型参照モデルを最初に用意します。これは評価対象のBaseに含めません。全条件を一覧表示するコマンドと、1条件だけ追加で学習するコマンドです。

```bash
python run.py plan --suite full --csv my_conditions.csv
python run.py train --suite 'exp_G_finetune_B2_Inclusive^5'
```

### 値を変えた条件を足す

論文の32条件はそのままにして、`experiments.json` の `variants` に追加します。次の例は、混合倍率2の条件と、seedだけを変えた条件です。

```json
"variants": [
  {"from": "exp_G_finetune_B2_Inclusive^1", "name": "B2_n2", "set": {"N": 2}},
  {"from": "exp_G_finetune_A2_Inclusive^1", "name": "A2_seed43", "set": {"SEED": 43}}
]
```

- **from** は元にする論文の条件、**name** は新しい条件名（保存先のフォルダ名になります）、**set** は変える値です。
- 変えられる値は N（混合倍率、0以上の整数）、FINETUNE_LR、MAX_STEPS、SLM_KEEP_RATIO、USE_SLM、WARMUP_STEPS、DROPOUT、WEIGHT_DECAY、SEED です。
- 変えた値は継続事前学習だけに効きます。参照モデルとBaseは学習済みのものを使い回すので、後から条件を足しても学習し直しません。

```bash
python run.py plan --suite variants
python run.py train --suite variants
python run.py eval --suite variants
```

1条件だけなら `--suite B2_n2` のように条件名を指定します。

## データの作り方

共有版の prepare_finetune_data.py、text_cleaner.py、dataset.py、tokenizer.py、main.py と同じ手順です。`python run.py prepare` がまとめて行い、系列の切り出しは学習中に行います。

1. **トークナイザー**　WikiText-2の学習・検証・テスト用の全文を `clean_text` で整え、SentencePiece Unigramで8,000語を学習します。RDFを含む2形式だけは、`<rdf>` `</rdf>` など6記号を後から足した8,006語の版を使います。
2. **WikiText**　1行ずつ `clean_text` で整え、つなげて1本のトークン列にします。終了記号は最後に1つだけです。
3. **WebNLG**　v3.0の学習用から空港、都市、建物、記念碑を取り出し、seed 42で並べ替えて8:1:1に分けます。1件は三つ組のまとまりと、それを説明する1つ以上の英文です。ここから4形式のレコードを作り、レコードごとに終了記号を付けます。学習用と検証用だけを使い、残りの1割は使いません。
4. **系列**　トークン列のランダムな位置から1,024トークンを切り出し、WebNLG 1 に対して WikiText を n の割合で混ぜます。

三つ組 `Agra_Airport | runwayLength | 1818.0` に英文が2つある場合は、次のようになります。

| 形式 | レコード |
|---|---|
| Single | `1818 is the length of the runway of Agra Airport.` |
| Multi | Singleの1件と `The length of the runway at Agra Airport is 1818.0.` の計2件 |
| RDF | `<rdf>:Agra_Airport :runwayLength :1818.0 .</rdf> 1818 is the length of the runway of Agra Airport.` |
| RDF Multi | 英文ごとに同じ `<rdf>…</rdf>` を前に付けた計2件 |

論文の本文にはBPE、WebNLG 2017、`<subj>` などのタグが書かれていますが、共有版はUnigram、WebNLG v3.0、`<rdf>` を使います。ここでは共有版に合わせました。RDFの単語をつなぐ `_` などは、WikiText-2での出現が少なく未知語になることがあります。prepare は未知語の数を最後に表示し、manifest.json の unknown に記録します。

## 設定の根拠と補完した部分

| 段階 | データ | 層 / 幅 | 学習系列長 | 実効バッチ | ピーク学習率 | 更新回数 |
|---|---|---|---:|---:|---:|---:|
| 固定参照モデル作成 | WikiText-2 | 4 / 256 | 256 | 32 | 5e-4 | 5,000 |
| Base作成、SLM ON | WikiText-103 | 12 / 768 | 512 | 128 | 5e-4 | 50,000 |
| 継続事前学習 | WebNLG v3.0 + WikiText-103 | 12 / 768 | 1,024 | 64 | 2e-5 | 10,000 |

- 表1の更新条件は継続事前学習に適用。Base構築の長さ、バッチ、学習率、更新回数は共有設定の exp_G_slm_target_768、参照モデルは ref_wikitext2 の設定を参考に補完しました。参照モデルは小型で、Baseと別に学習して固定します。
- 12ヘッド、埋め込み128、語彙8,000。RDFとRDF Multiは、Baseの重みを読み込んだ後に6記号を足して8,006語にし、足した記号の埋め込みは既存の埋め込みの平均から始めます。SLMの参照モデルにも同じように足します。
- AdamW、継続時のβは0.9と0.999、weight decay 0.01、dropout 0.1。学習率は共有版に合わせてコサイン減衰。継続時のwarmupは0、参照モデルは500、Baseは2,000。早期終了は無効、最後の更新を比較します。seedは42。SLMでは平滑化前の通常の交差エントロピーを用い、非SLMもラベル平滑化を0に統一します。
- 1条件の継続学習は64 × 1,024 × 10,000 = 655,360,000予測位置。初回のcoreは参照モデル約4,096万、Base約32.8億、継続2条件約13.1億の計約46.3億予測位置。重複した学習例を含み、SLM選別前の値です。
- 参照モデルと学習対象に同じ入力と次トークンを渡し、マイクロバッチ内で「対象の損失 − 参照の損失」の上位70%（端数は最も近い整数）を採用。事前計算した参照損失の欠落によるSLM無効化を避けるため、その場で計算します。マイクロバッチの大きさは選別に影響します。
- 複数トリプルからなるグラフは分けずに使います。RDF Multiは英文の数だけ同じグラフを繰り返すため、Multiよりトークン数が多くなります。同じ更新回数でもWebNLGを読む回数は形式ごとに違うので、RDFの意味内容だけの効果とは断定できません。
- n は WebNLG 1 に対する WikiText のトークン倍率。固定長の系列をソース単位でサンプリングします。n=1は毎更新32系列ずつ。n=5と10は累積で半系列以内の丸め誤差になるよう割り当てます。n=0はWebNLGのみ。ソース別の学習対象トークン数を記録します。

## 再現性を確認する箇所

1. `experiments.json` が入力設定、`conditions.csv` が解決後の一覧です。元の run_optimization_v2.1.py に直接貼る形式ではありません。元のパイプラインは系列のファイル数で混合し、別の評価処理を呼ぶため、今回は付属の run.py で実行します。
2. `archive_comparison.csv` に 保存設定 と 旧評価結果 の値を並べました。旧反復率やDirect QAは参考値で、今回の実行結果とは別です。旧B2^1などは設定内の倍率が0。新設定では1としました。保存されたA2^10の設定は確認できませんでした。
3. データの版とハッシュは sources.json に記録。初回取得先は Hugging Face の [WebNLG](https://huggingface.co/datasets/webnlg-challenge/web_nlg)、[WikiText](https://huggingface.co/datasets/Salesforce/wikitext)、[MMLU](https://huggingface.co/datasets/cais/mmlu) です。WebNLGは共有版の前処理と同じ版の release_v3.0_en の学習用を使います。
4. Airport、Building、City、Monumentの4カテゴリの件数、トリプル数、参照文数は、prepare の後に manifest.json の web で確認できます。論文の約3,000トリプル・約8,000文と数え方が一致するかは不明です。devは学習中の参考値にだけ使い、モデル選択や最終評価に使いません。
5. 論文図に近い傾向の確認には、In-Domainの raw_repeat_words_pct（質問のみの生成での単語bigram反復率）を参照。旧評価でBase 23.36%、Multi 53.95%、RDF Multi 20.42%。この割合はループした質問数の割合ではありません。各回答の「1 − 異なるbigram数 / 全bigram数」を平均しています。
6. 主分析には同じDirect QA出力上で計測した direct_repeat_tokens_pct、direct_length_tokens、direct_eos_pct、bert_f1_pct、direct_qa_pct を並べます。質問ごとの生成文・トークンID・終了理由もJSONLに保存します。生成が短くなっただけで反復率が下がった可能性を確認できます。WikiTextには終了記号がほぼないため、Baseは自分から生成を止めにくく、終了記号付きのWebNLGで学習したモデルは止めやすくなります。Baseとの比較では direct_eos_pct もあわせて見てください。
7. 評価は地理198＋一般事実100、形式論理126＋天文学152の計576問。Direct QAは4-shot、最大15トークン、温度0.2。参照正答へのBERTScore F1に exp(−0.05 × max(0, N−3)) を掛け、NはEOSを除く生成トークン数。空回答は0。RoBERTa-large、本番時は英語のbaseline再スケールなし。MCQは4-shot、次の1トークンのA〜Dで最大確率の記号を選びます。質問のみの補助生成は最大30、温度0.8。top-k 50、top-p 0.9、追加の反復抑制は無効です。
8. 共有コードとの差分は、混合比を系列数で正確に揃える、SLMの参照損失をその場で計算する、WikiTextを1行ずつ整える（共有版は多数の行をつないでから整えるため、行をまたいで記号や空白を消すことがある）、EOSをID 3で判定、プロンプトをキャッシュに入れる際の因果マスクを有効化、同義語一致の満点処理を使わず正答と直接比較、生成モード別に長さを記録、などです。図の固定値は集計に使いません。旧スコアとの大小から学習の効果を直接結論づけず、同じ実装・同じseed内のモデル間差を見てください。

## 保存、再開、追試

- runs/paper/data に shared.model（8,000語）、rdf.model（8,006語）、バイナリ化した系列、questions.jsonl、manifest.json を保存。runs/pilot は別です。既存の .pt は使いません。
- 各モデルのディレクトリには config.json、run.json、metrics_*.json、checkpoint_final.pt、complete.json を保存します。run.json の parents で2つの継続モデルが同じBaseのハッシュを持つことを確認できます。重みのキーは model_state です。
- 検証時の resume.pt にオプティマイザと乱数状態を保存し、完了時に削除します。同じコマンドで再開。設定・学習コード・デバイスを変更するときは --root を変えます。個別の中間状態も残すなら学習開始前に --snapshot 2500 を追加。12層の重みだけで1個約458 MB、全32条件の最終重みだけで約15 GB必要です。
- 既定のcoreは runs/paper/evaluation/full-bert/core/scores.json と同じフォルダの各モデルのJSONLが成果です。評価のみ簡単に試す場合は `python run.py eval --limit 2 --skip-bert`。BERTScoreがないときはDirect QA得点を出しません。同じ評価条件の再実行でその出力を更新します。生成時の乱数は全モデルで共通です。
- 別seedで学習から追試する例は `python run.py all --suite core --root runs43 --seed 43`。学習seedごとの傾向と、同一質問に対応づけた差を分けて評価します。
- `python -m unittest discover -s tests -v` でネットワーク不要のテストを実行できます。検証記録は CHECKS.md を参照してください。
