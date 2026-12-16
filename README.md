# CLM

WebNLG と WikiText を用いた継続事前学習で、学習データの形式と生成時の反復の関係を調べます。

- [実験手順と論文から補った条件](paclic/README.md)
- [実験設定](paclic/experiments.json) と [全条件の一覧](paclic/conditions.csv)
- [動作確認の記録](paclic/CHECKS.md)

## 研究室のGPUで実行する

[Docker の準備から学習・評価までの手順](paclic/README.md#研究室のgpuで実行する)を参照してください。まず縮小実験で GPU と採点処理を確認し、元データのハッシュを照合してから本学習を始めます。

- **GPU 1台**なら `core` で Base、Multi、RDF Multi を順に学習・評価します。
- **GPU 2台**なら [同じ Base から A2 と B2 を並行して学習](paclic/README.md#gpuを2台使う場合)できます。1モデルを複数台に分割する分散学習には対応していません。

## CPUでの動作確認

```bash
cd paclic
python -m pip install -r requirements.txt
python run.py plan
python run.py pilot
```

`plan` は設定の表示のみ、`pilot` は公開データを取得してCPUで縮小実験を行います。論文のスコアの再現は未検証です。
