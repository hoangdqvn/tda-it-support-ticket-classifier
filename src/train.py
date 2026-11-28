"""ITサポートチケット分類モデルの学習スクリプト。

使い方:
    python src/train.py

流れ:
    CSV読み込み -> 列の検証 -> reviewed行のみ抽出 -> クラス数の検証
    -> 層化分割(train/test) -> 2モデルを学習 -> 同じテストデータで評価
    -> Macro F1 で最終モデルを選択して保存 -> 評価結果(JSON/PNG)を保存

入力特徴量は ticket_text のみ、予測ラベルは category です。
ticket_id / source_type / review_status などは特徴量に使いません
（review_status は「学習に使う行を選ぶ」ためだけに使います）。
"""

import json
import math
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # 画面なしでPNGを保存するための設定
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# --- 設定 -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "ticket_classifier.joblib"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORT_DIR / "evaluation_results.json"

TEXT_COLUMN = "ticket_text"  # 入力特徴量
LABEL_COLUMN = "category"  # 予測ターゲット
REVIEW_COLUMN = "review_status"  # 学習に使う行を選ぶためだけに使う（特徴量ではない）
REVIEWED_VALUE = "reviewed"

RANDOM_STATE = 42  # 再現性のための固定シード
TEST_SIZE = 0.2  # 全体の20%をテストに使う
MIN_SAMPLES_PER_CLASS = 10  # 1カテゴリあたりの最低件数（これ未満なら学習しない）
MACRO_F1_TOLERANCE = 0.01  # この差未満なら2モデルは実質同等とみなす


# --- データ読み込みと検証 ----------------------------------------------
def load_data(path):
    """CSVを読み込む。"""
    return pd.read_csv(path)


def validate_columns(df):
    """学習に必要な列があるか確認する。無ければ停止する。"""
    required = (TEXT_COLUMN, LABEL_COLUMN, REVIEW_COLUMN)
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(f"[エラー] 必要な列がありません: {missing}（実際の列: {list(df.columns)}）")


def clean_data(df):
    """学習に使う行だけを残す。

    - ticket_text / category が欠損・空の行は除外
    - review_status が "reviewed" 以外の行は除外
    メモリ上のDataFrameだけを加工し、CSVファイル自体は書き換えない。
    """
    text_ok = df[TEXT_COLUMN].notna() & (df[TEXT_COLUMN].astype(str).str.strip() != "")
    label_ok = df[LABEL_COLUMN].notna() & (df[LABEL_COLUMN].astype(str).str.strip() != "")
    reviewed_ok = df[REVIEW_COLUMN].astype(str).str.strip() == REVIEWED_VALUE
    cleaned = df[text_ok & label_ok & reviewed_ok]
    print(f"読み込み行数: {len(df)}")
    print(f"  欠損・空で除外: {int((~(text_ok & label_ok)).sum())}")
    print(f"  {REVIEW_COLUMN} が {REVIEWED_VALUE} 以外で除外: {int((~reviewed_ok).sum())}")
    print(f"  使用行数: {len(cleaned)}")
    return cleaned


def check_classes(labels):
    """分類・層化分割ができる最低条件を確認する。"""
    counts = labels.value_counts()
    print("カテゴリ別件数:")
    for name, n in counts.items():
        print(f"  - {name}: {n}")
    if len(counts) < 2:
        sys.exit("[エラー] カテゴリが1種類しかないため分類モデルを学習できません。他カテゴリのデータを追加してください。")
    too_small = counts[counts < MIN_SAMPLES_PER_CLASS]
    if not too_small.empty:
        sys.exit(
            f"[エラー] 件数が{MIN_SAMPLES_PER_CLASS}件未満のカテゴリがあり、信頼できる評価ができません: "
            f"{dict(too_small)}"
        )
    # 層化分割では、テストデータの件数が「カテゴリ数」以上である必要がある
    n_test = math.ceil(len(labels) * TEST_SIZE)
    if n_test < len(counts):
        sys.exit(f"[エラー] テスト件数({n_test})がカテゴリ数({len(counts)})より少なく、層化分割できません。")


# --- モデル -----------------------------------------------------------
def build_pipeline(classifier):
    """文字単位のTF-IDF + 分類器を1つのPipelineにまとめる。

    ベクトル化と分類を1つにまとめるので、
    - 学習時は「学習データだけ」で語彙とIDFを計算する（データリーク防止）
    - 推論時も同じ前処理が自動的に適用される（学習/推論の不一致を防ぐ）
    日本語は単語の区切りが無いので、1〜3文字の文字n-gramを使う。
    """
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3))),
            ("clf", classifier),
        ]
    )


def plot_confusion_matrix(cm, labels, title, path):
    """混同行列をPNG画像として保存する。"""
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(name, model, x_test, y_test, labels):
    """テストデータで評価し、結果を表示して辞書で返す。

    カテゴリ別の precision / recall / f1 は classification_report(output_dict=True) に含まれる。
    """
    pred = model.predict(x_test)
    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    report_text = classification_report(y_test, pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=labels)

    print()
    print("=" * 60)
    print(f"モデル: {name}")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("Classification report:")
    print(report_text)
    print(f"Confusion matrix（行=正解, 列=予測, 並び順={labels}）:")
    print(cm)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "classification_report": classification_report(
            y_test, pred, labels=labels, zero_division=0, output_dict=True
        ),
        "confusion_matrix": cm.tolist(),
        "supports_predict_proba": hasattr(model, "predict_proba"),
    }


def select_model(results):
    """保存するモデルを選ぶ。Accuracy ではなく Macro F1（全カテゴリを均等に評価）を基準にする。

    Macro F1 の差が MACRO_F1_TOLERANCE 未満なら「実質同等」とみなし、
    predict_proba で確信度を出せる LogisticRegression を優先する。
    （テストデータが少ないため、ごく小さな差は偶然の範囲と考えられる）
    """
    f1_lr = results["LogisticRegression"]["macro_f1"]
    f1_svc = results["LinearSVC"]["macro_f1"]
    if f1_svc - f1_lr >= MACRO_F1_TOLERANCE:
        return "LinearSVC"
    return "LogisticRegression"


def main():
    # 1-3. 読み込み・列の検証・reviewed行の抽出
    df = load_data(DATA_PATH)
    validate_columns(df)
    df = clean_data(df)
    x = df[TEXT_COLUMN].astype(str)  # 入力は本文のみ
    y = df[LABEL_COLUMN].astype(str)
    check_classes(y)

    # 4-5. 層化分割（クラス比率を保つ）+ 固定シード。2モデルで同じ分割を使う
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\n学習データ: {len(x_train)} 件 / テストデータ: {len(x_test)} 件")

    # 7-8. 2つのモデル（ベクトル化の設定は同じ。分類器だけ違う）
    models = {
        "LogisticRegression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
        ),
        "LinearSVC": build_pipeline(LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
    }
    labels = sorted(y.unique())

    # 9-10. 学習データだけで学習し、同じテストデータで評価
    results = {}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.fit(x_train, y_train)
        results[name] = evaluate(name, model, x_test, y_test, labels)
        png_path = REPORT_DIR / f"confusion_matrix_{name.lower()}.png"
        plot_confusion_matrix(
            confusion_matrix(y_test, model.predict(x_test), labels=labels),
            labels,
            f"{name} (Macro F1={results[name]['macro_f1']:.3f})",
            png_path,
        )
        results[name]["confusion_matrix_png"] = str(png_path.relative_to(PROJECT_ROOT))

    # モデル比較: Macro F1 を基準に選ぶ
    selected = select_model(results)
    f1_lr = results["LogisticRegression"]["macro_f1"]
    f1_svc = results["LinearSVC"]["macro_f1"]
    if f1_lr == f1_svc:
        higher = "tie"
    else:
        higher = "LogisticRegression" if f1_lr > f1_svc else "LinearSVC"
    diff = abs(f1_lr - f1_svc)
    print()
    print("=" * 60)
    print("モデル比較（Macro F1 基準）")
    print("=" * 60)
    print(f"LogisticRegression Macro F1: {f1_lr:.4f}")
    print(f"LinearSVC          Macro F1: {f1_svc:.4f}")
    print(f"Macro F1 が高いモデル: {higher}（差 {diff:.5f}）")
    if diff < MACRO_F1_TOLERANCE:
        print(f"差が {MACRO_F1_TOLERANCE} 未満のため実質同等とみなします。")
    print(f"保存するモデル: {selected}")

    # 保存: 選ばれたモデルのPipeline（ベクトル化+分類器）
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[selected], MODEL_PATH)

    # 評価結果の保存
    output = {
        "data_path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "filter": {REVIEW_COLUMN: REVIEWED_VALUE},
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_samples": len(x),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "class_counts": y.value_counts().to_dict(),
        "labels": labels,
        "comparison": {
            "higher_macro_f1_model": higher,
            "macro_f1_difference": diff,
            "macro_f1_tolerance": MACRO_F1_TOLERANCE,
            "selected_model": selected,
            "selection_rule": (
                "Macro F1 の差が許容値未満なら実質同等とみなし、"
                "predict_proba が使える LogisticRegression を選ぶ。許容値以上 LinearSVC が高い場合のみ LinearSVC"
            ),
            "saved_model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        },
        "models": results,
    }
    REPORT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nモデルを保存しました: {MODEL_PATH}")
    print(f"評価結果を保存しました: {REPORT_PATH}")
    print(f"混同行列(PNG)を保存しました: {REPORT_DIR}")


if __name__ == "__main__":
    main()
