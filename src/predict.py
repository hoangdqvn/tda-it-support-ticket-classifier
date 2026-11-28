"""学習済みモデルの読み込みと予測。

モデルの学習は src/train.py で行う。ここでは保存済みの Pipeline
（TF-IDF + LogisticRegression）を読み込んで予測するだけで、再学習はしない。
"""

from pathlib import Path

import joblib

# 実行場所（カレントディレクトリ）に依存しないよう、このファイルを基準にパスを決める
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ticket_classifier.joblib"

TOP_K = 3

# 最上位の予測確率がこの値未満のとき、再確認を促す注記を出すための目安（表示用のみ）。
# 分類を拒否・ブロックするための閾値ではなく、確率を正解率として解釈するものでもない。
# このモデルの確率は全体に低めに出る（評価用データでは最上位確率の中央値が約0.24）ため、
# 0.5 のような値は目安にならない。
# 参考: 評価用データ70件では、0.25未満の正解率は約78%、0.25以上は約97%だった。
# これは学習時と同じ70件のテスト分割で観察した値であり、独立した検証結果ではない。
LOW_CONFIDENCE_NOTE_THRESHOLD = 0.25


def needs_confirmation(top_probability):
    """最上位の予測確率が低めで、再確認の注記を出すべきなら True。"""
    return top_probability < LOW_CONFIDENCE_NOTE_THRESHOLD


def load_model(path=MODEL_PATH):
    """保存済みモデルを読み込む。確率を出せないモデルは受け付けない。

    Raises:
        FileNotFoundError: モデルファイルが存在しない場合
        ValueError: predict_proba を持たないモデルだった場合
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"モデルファイルが見つかりません: {path}")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise ValueError("このモデルは predict_proba に対応していないため、予測確率を表示できません。")
    return model


def predict_top_k(model, text, k=TOP_K):
    """問い合わせ文から上位k件の (カテゴリ, 予測確率) を返す。

    確率はモデルが出力する値（predict_proba）で、実際の正解率ではない。
    リストは確率の高い順。

    Raises:
        ValueError: text が空（空白のみを含む）の場合
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("問い合わせ内容が空です。")

    # Pipeline なので、学習時と同じTF-IDF変換が自動で適用される
    probabilities = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, probabilities), key=lambda pair: pair[1], reverse=True)
    return [(str(category), float(prob)) for category, prob in ranked[:k]]
