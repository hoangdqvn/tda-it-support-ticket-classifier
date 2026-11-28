# AIによるIT問い合わせ分類・振り分け支援アプリ

日本語のITサポート問い合わせ（チケット）を機械学習で7つのカテゴリに分類し、担当チームの候補を提案する Streamlit アプリです。教育用のデモであり、実際のチケットの自動割り当てや本番運用は想定していません。

## 概要

- 入力: 日本語の問い合わせ本文
- 出力: 予測カテゴリ、予測確率の上位3件、推奨チーム
- 外部のAI・APIは使用していません。学習済みモデルをローカルで読み込んで予測します。

## 公開URL

https://tda-it-support-ticket-classifier.streamlit.app/

- Streamlit Community Cloud で公開しています（ログイン不要）。
- 一定期間アクセスがないとアプリがスリープし、表示までに時間がかかる場合があります。
- 教育用のデモです。実際の問い合わせ内容や機密情報は入力しないでください。

## アプリの機能

1. 問い合わせ内容をテキストエリアに入力し、「分類する」を押す
2. 予測カテゴリと、予測確率が高い上位3カテゴリ（%表示）を表示
3. 予測カテゴリに対応する推奨チームを表示（ルールベースのマッピング）
4. 予測確率が低め（最上位が 0.25 未満）の場合は「確認をおすすめします」という注記を表示

注記は参考表示であり、予測結果を止めたり、分類を拒否したりするものではありません。表示される確率はモデルの出力値で、実際の正解率を表すものではありません。

### カテゴリと推奨チーム

| カテゴリ | 推奨チーム |
|---|---|
| Network | ネットワークサポート |
| Hardware | ハードウェアサポート |
| Software | ソフトウェアサポート |
| Access | アカウント・アクセス管理 |
| Storage | ストレージサポート |
| Printing | プリンターサポート |
| Administrative Rights | 権限管理チーム |

## モデル構成

scikit-learn の `Pipeline` 1つにまとめています。学習時と予測時で前処理が必ず一致します。

- 特徴量: `TfidfVectorizer(analyzer="char", ngram_range=(1, 3))`（日本語は単語区切りがないため文字n-gram）
- 分類器: `LogisticRegression`（`predict_proba()` で予測確率を出せるためアプリで使用）
- 比較対象: `LinearSVC`（確率を直接出せないため、アプリでは使用しない）
- 入力に使う列は `ticket_text` のみ。`ticket_id` などは特徴量に使いません。

## データセット

- 350件の**合成（synthetic）データ**、7カテゴリ × 各50件
- 列: `ticket_id`, `ticket_text`, `category`, `language`, `source_type`, `review_status`
- 全件 `language=ja`、`source_type=synthetic`。作成者が内容を確認し、`review_status=reviewed` としています。
- 障害（インシデント）とサービス申請の両方を含みます。
- 仕様は `data/README.md` を参照してください。
- `data/` は Git 管理の対象外です（実データや個人情報は含みません）。

## 学習と評価

学習・評価は `src/train.py` で行います。アプリ起動時には再学習しません。

- 使用データ: `review_status == "reviewed"` の行のみ
- 分割: `train_test_split(test_size=0.2, random_state=42, stratify=y)`（学習280件 / テスト70件）。2モデルで同じ分割を使用
- 評価指標: Accuracy、Macro F1、カテゴリ別の precision / recall / F1、混同行列
- 保存するモデル: Macro F1 の差が 0.01 未満なら実質同等とみなし、確率を出せる LogisticRegression を選択

### 評価結果（テスト70件）

| モデル | Accuracy | Macro F1 |
|---|---|---|
| LogisticRegression | 0.8714 | 0.8707 |
| LinearSVC | 0.8714 | 0.8707 |

2モデルの差は 0.00004 で、70件では偶然の範囲です。カテゴリ別では Access（F1 0.80）と Storage（F1 0.82）が低めでした。詳細は `reports/evaluation_results.json` と混同行列の画像（`reports/`）にあります。

## ローカルでの実行方法

Python 3.11 以上が必要です。動作確認は Python 3.11.8 / streamlit 1.67.0 / scikit-learn 1.9.1 で行っています（版は `requirements.txt` で固定）。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# アプリの起動
streamlit run app.py
```

### テスト

```bash
pip install -r requirements-dev.txt
pytest
```

### モデルの再学習（必要な場合のみ）

混同行列の画像出力に matplotlib が必要なため、開発用パッケージを入れてから実行します。

```bash
pip install -r requirements-dev.txt
python src/train.py
```

`models/ticket_classifier.joblib` と `reports/` の内容が上書きされます。データを検査したいときは `python src/inspect_data.py` を使います。

## ディレクトリ構成

```
app.py                   Streamlit アプリ（UI）
src/
  predict.py             モデルの読み込みと Top3 予測
  routing.py             カテゴリ → 担当チームのマッピング
  train.py               学習・評価・モデルと結果の保存
  inspect_data.py        データセット検査スクリプト
  preprocessing.py       （未使用）
data/                    データセットと仕様書（Git 管理外）
models/                  学習済みモデル（ticket_classifier.joblib）
reports/                 評価結果（JSON、混同行列PNG）
tests/                   pytest（予測・ルーティング・Streamlit AppTest）
requirements.txt         アプリの実行に必要なパッケージ（動作確認済みの版に固定）
requirements-dev.txt     開発用（実行用パッケージ + pytest + matplotlib）
```

## 制限事項

- 学習データはすべて合成データです。実際の問い合わせ（表記ゆれ、長文、複数の問題が混在する内容など）では精度が下がる可能性があります。
- 評価は70件のテストデータによるもので、独立した検証ではありません。カテゴリごとのテスト件数は10件で、1件の誤りで F1 が大きく変動します。
- 予測確率は全体に低めに出る傾向があります（テストデータでは最上位確率の中央値が約0.24）。確率の値を正解率として解釈しないでください。
- 「確認をおすすめします」の閾値 0.25 は、同じ70件のテストデータで観察した値（0.25未満の正解率は約78%、0.25以上は約97%）から決めた目安です。独立した検証は行っていません。
- Network と Printing、Network と Storage、Access と Administrative Rights の境界は曖昧になりやすく、最終的な振り分けは担当者の確認が必要です。
- 学習済みモデルは scikit-learn 1.9.1 で作成しています。別のバージョンでは読み込めない、または警告が出る場合があります。
- 公開環境は無料枠の Streamlit Community Cloud です。可用性や応答速度は保証されません。
