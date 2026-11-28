"""データセット検査スクリプト（読み取り専用）。

使い方:
    python src/inspect_data.py [CSVパス]

CSVの内容は一切変更・削除しません。結果を日本語で表示するだけです。
"""

import sys
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"

# data/README.md で定義されている有効なカテゴリ
VALID_CATEGORIES = [
    "Network",
    "Hardware",
    "Software",
    "Access",
    "Storage",
    "Printing",
    "Administrative Rights",
]

# README.md 記載の列（実際のCSVに無い列は「欠落」として報告する）
EXPECTED_COLUMNS = [
    "ticket_id",
    "ticket_text",
    "category",
    "language",
    "source_type",
    "review_status",
]

VALID_SOURCE_TYPES = ["synthetic", "real"]
VALID_REVIEW_STATUSES = ["reviewed", "unreviewed", "needs_review"]

# ラベル曖昧性チェック用の簡易キーワード（目安であり、確定判定ではない）
CATEGORY_KEYWORDS = {
    "Network": ["Wi-Fi", "WiFi", "無線", "VPN", "LAN", "ネットワーク", "インターネット", "回線", "DNS", "プロキシ"],
    "Hardware": ["故障", "キーボード", "マウス", "モニター", "ディスプレイ", "電源が入らない", "バッテリー"],
    "Software": ["インストール", "アプリ", "ソフトウェア", "Excel", "Outlook", "アップデート", "クラッシュ"],
    "Access": ["ログイン", "パスワード", "アカウント", "ロック", "アクセス権", "多要素", "認証"],
    "Storage": ["ファイルサーバー", "クラウドストレージ", "容量", "共有フォルダ", "ドライブ"],
    "Printing": ["プリンタ", "印刷", "複合機", "トナー", "用紙"],
    "Administrative Rights": ["管理者権限", "管理者", "権限昇格", "権限付与", "権限申請"],
}

# 定型文チェックの設定
PREFIX_LENGTH = 8  # 文頭の何文字を比較するか
SIMILARITY_THRESHOLD = 0.8  # この値以上の類似度なら「ほぼ同じ文」とみなす


def print_section(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def show_basic_info(df):
    print_section("1. 基本情報（列・データ型・行数）")
    print(f"総行数: {len(df)} 行")
    print(f"実際の列: {list(df.columns)}")
    print("データ型:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        print(f"[問題] data/README.md に定義されているが CSV に存在しない列: {missing_cols}")
    if extra_cols:
        print(f"[注意] README に定義されていない余分な列: {extra_cols}")


def show_category_counts(df):
    print_section("2. カテゴリ別サンプル数")
    if "category" not in df.columns:
        print("[問題] category 列がありません。")
        return
    counts = df["category"].value_counts(dropna=False)
    for cat, n in counts.items():
        print(f"  - {cat}: {n} 件 ({n / len(df):.1%})")
    for cat in VALID_CATEGORIES:
        if cat not in counts.index:
            print(f"  - {cat}: 0 件  [問題] サンプルが存在しません")


def show_missing_text(df):
    print_section("3. ticket_text の欠損・空文字")
    if "ticket_text" not in df.columns:
        print("[問題] ticket_text 列がありません。")
        return
    text = df["ticket_text"]
    empty_mask = text.isna() | (text.astype(str).str.strip() == "")
    print(f"欠損または空の件数: {int(empty_mask.sum())}")
    if empty_mask.any():
        print(f"  該当行（CSVの行インデックス）: {list(df.index[empty_mask])}")
    lengths = text.dropna().astype(str).str.len()
    if not lengths.empty:
        print(f"文字数: 最小 {lengths.min()} / 中央値 {lengths.median():.0f} / 最大 {lengths.max()}")


def show_duplicates(df):
    print_section("4. 重複チェック（ticket_text / ticket_id）")
    if "ticket_text" in df.columns:
        dup_text = df[df["ticket_text"].notna() & df.duplicated("ticket_text", keep=False)]
        print(f"ticket_text が完全に重複している行数: {len(dup_text)}")
        if not dup_text.empty:
            print(dup_text[["ticket_id", "ticket_text"]].to_string())
    if "ticket_id" in df.columns:
        dup_id = df[df.duplicated("ticket_id", keep=False)]
        print(f"ticket_id が重複している行数: {len(dup_id)}")
        if not dup_id.empty:
            print(dup_id.to_string())


def show_invalid_categories(df):
    print_section("5. 無効なカテゴリラベル")
    if "category" not in df.columns:
        return
    invalid = df[~df["category"].isin(VALID_CATEGORIES)]
    print(f"有効カテゴリ: {VALID_CATEGORIES}")
    print(f"無効なカテゴリの行数: {len(invalid)}")
    if not invalid.empty:
        print(invalid[["ticket_id", "category"]].to_string())
    # 前後の空白や大文字小文字の違いなど、よくある表記ゆれのヒント
    if "category" in df.columns:
        stripped = df["category"].dropna().astype(str)
        spaced = stripped[stripped != stripped.str.strip()]
        if not spaced.empty:
            print(f"[注意] 前後に空白を含むラベルが {len(spaced)} 件あります。")


def show_source_review_consistency(df):
    print_section("6. source_type と review_status の整合性")
    missing = [c for c in ("source_type", "review_status") if c not in df.columns]
    if missing:
        print(f"[問題] 列がないため整合性を確認できません: {missing}")
        return
    print("source_type × review_status の件数:")
    print(pd.crosstab(df["source_type"].fillna("(欠損)"), df["review_status"].fillna("(欠損)")).to_string())
    bad_source = df[~df["source_type"].isin(VALID_SOURCE_TYPES)]
    bad_review = df[~df["review_status"].isin(VALID_REVIEW_STATUSES)]
    print(f"無効な source_type の行数: {len(bad_source)}")
    print(f"無効な review_status の行数: {len(bad_review)}")
    # 実データなのに未レビューのものは、個人情報の確認漏れの恐れがある
    risky = df[(df["source_type"] == "real") & (df["review_status"] != "reviewed")]
    print(f"実データ(real)なのに未レビュー(reviewed以外)の行数: {len(risky)}")


def show_repetitive_templates(df):
    print_section("7. 繰り返し・定型文の疑い")
    if "ticket_text" not in df.columns:
        return
    texts = df["ticket_text"].dropna().astype(str)

    print(f"(a) 文頭{PREFIX_LENGTH}文字が同じチケット（2件以上）:")
    prefixes = texts.str[:PREFIX_LENGTH].value_counts()
    prefixes = prefixes[prefixes >= 2]
    if prefixes.empty:
        print("  なし")
    for prefix, n in prefixes.items():
        print(f"  - 「{prefix}」: {n} 件")

    print(f"(b) 類似度 {SIMILARITY_THRESHOLD} 以上の文のペア:")
    items = list(texts.items())
    found = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            ratio = SequenceMatcher(None, items[i][1], items[j][1]).ratio()
            if ratio >= SIMILARITY_THRESHOLD:
                found += 1
                print(f"  - 行{items[i][0]} と 行{items[j][0]}: 類似度 {ratio:.2f}")
    if found == 0:
        print("  なし")

    print("(c) 書き出しの定型パターン（挨拶表現など）の件数:")
    patterns = ["お疲れ様です", "お世話になっております", "恐れ入りますが", "お手数ですが", "【"]
    for p in patterns:
        n = int(texts.str.contains(p, regex=False).sum())
        print(f"  - 「{p}」を含む: {n} 件")

    print("(d) 文体の偏り（件数）:")
    print(f"  - 「です」「ます」を含む丁寧文: {int(texts.str.contains('です|ます').sum())} 件")
    print(f"  - 項目列挙形式（「：」を含む）: {int(texts.str.contains('：').sum())} 件")


def show_label_ambiguity(df):
    print_section("8. ラベル曖昧性の疑い（キーワードによる簡易チェック）")
    if not {"ticket_text", "category"}.issubset(df.columns):
        return
    found = 0
    for idx, row in df.iterrows():
        text = str(row["ticket_text"])
        label = row["category"]
        hits = {}
        for cat, words in CATEGORY_KEYWORDS.items():
            matched = [w for w in words if w in text]
            if matched:
                hits[cat] = matched
        others = {c: w for c, w in hits.items() if c != label}
        if others:
            found += 1
            detail = " / ".join(f"{c}: {', '.join(w)}" for c, w in others.items())
            print(f"  - 行{idx} {row['ticket_id']} (ラベル={label}) 他カテゴリのキーワード -> {detail}")
    if found == 0:
        print("  該当なし")
    else:
        print(f"合計 {found} 件。目視で本当にラベルが正しいか確認してください（キーワード一致のみの目安です）。")

    print()
    print("README上の境界が曖昧になりやすい組み合わせ:")
    print("  - Network ↔ Printing（プリンタ通信不可）")
    print("  - Network ↔ Storage（ファイルサーバー・クラウドの速度低下）")
    print("  - Access ↔ Administrative Rights（権限・ログイン）")
    print("  - Network（新規接続設定の依頼）= インシデントではなくサービスリクエスト")


def show_class_imbalance(df):
    print_section("9. クラス不均衡")
    if "category" not in df.columns:
        return
    counts = df["category"].value_counts()
    counts = counts.reindex(VALID_CATEGORIES, fill_value=0)
    present = counts[counts > 0]
    print(f"有効カテゴリ数: {len(VALID_CATEGORIES)} / データに存在するカテゴリ数: {len(present)}")
    if len(present) < 2:
        print("[重大] 1クラスしか存在しないため、分類モデルの学習・評価はできません。")
    else:
        print(f"最大/最小 比率: {present.max() / present.min():.1f} 倍")
    absent = [c for c, n in counts.items() if n == 0]
    if absent:
        print(f"サンプルが0件のカテゴリ: {absent}")
    small = [c for c, n in present.items() if n < 20]
    if small:
        print(f"サンプルが20件未満のカテゴリ: {small}")


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    print(f"データセット検査: {csv_path}")
    print("（このスクリプトはデータを変更しません）")

    # 空文字を欠損に変換されないよう、すべて文字列で読み込む
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_values=[])
    df = df.replace("", pd.NA)

    show_basic_info(df)
    show_category_counts(df)
    show_missing_text(df)
    show_duplicates(df)
    show_invalid_categories(df)
    show_source_review_consistency(df)
    show_repetitive_templates(df)
    show_label_ambiguity(df)
    show_class_imbalance(df)

    print()
    print("検査完了。修正が必要な項目は人手で確認してください。")


if __name__ == "__main__":
    main()
