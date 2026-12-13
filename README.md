# CLM

WebNLG と WikiText を用いた継続事前学習で、学習データの形式と生成時の反復の関係を調べます。

- [実験手順と論文から補った条件](paclic/README.md)
- [実験設定](paclic/experiments.json) と [全条件の一覧](paclic/conditions.csv)
- [動作確認の記録](paclic/CHECKS.md)

## 動作確認

```bash
cd paclic
python -m pip install -r requirements.txt
python run.py plan
python run.py pilot
```

`plan` は設定の表示のみ、`pilot` は公開データを取得してCPUで縮小実験を行います。論文のスコアの再現は未検証です。
