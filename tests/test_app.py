"""app.py の Streamlit AppTest。

実際のモデルを使う基本フローと、predict_top_k / load_model を差し替えた
業務ロジック（確認注記・エラー表示）を確認する。
"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
SECRET_PATH = "/Users/secret/models/ticket_classifier.joblib"


@pytest.fixture(autouse=True)
def clear_model_cache():
    # get_model() は st.cache_resource でキャッシュされるため、テスト間で持ち越さない
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def new_app():
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def classify(at, text):
    at.text_area[0].set_value(text).run()
    at.button[0].click().run()
    return at


def all_visible_text(at):
    parts = []
    for elements in (at.error, at.warning, at.caption, at.markdown, at.title):
        parts += [e.value for e in elements]
    parts += [str(m.value) for m in at.metric]
    return "\n".join(parts)


def test_initial_screen():
    at = new_app()
    assert not at.exception
    assert at.title[0].value == "AIによるIT問い合わせ分類・振り分け支援アプリ"
    assert at.button[0].label == "分類する"
    assert not at.error and not at.metric


@pytest.mark.parametrize("text", ["", "   ", "\u3000\u3000"])
def test_empty_input_does_not_predict(text, monkeypatch):
    calls = []
    import src.predict as predict

    monkeypatch.setattr(predict, "predict_top_k", lambda *a, **k: calls.append(1))
    at = classify(new_app(), text)
    assert not at.exception
    assert at.error[0].value == "問い合わせ内容を入力してください。"
    assert not at.metric
    assert calls == []


def test_valid_input_shows_result_with_real_model():
    at = classify(new_app(), "プリンターで印刷しようとすると紙詰まりのエラーが出ます。")
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert set(metrics) == {"予測カテゴリ", "推奨チーム"}
    assert len(at.table[0].value) == 3
    assert any("正解率" in c.value for c in at.caption)  # 確率は正解率ではない旨の注記


def test_top3_and_team_are_displayed_from_prediction(monkeypatch):
    import src.predict as predict

    monkeypatch.setattr(
        predict,
        "predict_top_k",
        lambda model, text, k=3: [("Storage", 0.646), ("Hardware", 0.064), ("Software", 0.061)],
    )
    at = classify(new_app(), "共有フォルダの容量がいっぱいです")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["予測カテゴリ"] == "Storage"
    assert metrics["推奨チーム"] == "ストレージサポート"

    table = at.table[0].value
    assert list(table["順位"]) == [1, 2, 3]
    assert list(table["カテゴリ"]) == ["Storage", "Hardware", "Software"]
    assert list(table["予測確率"]) == ["64.6%", "6.4%", "6.1%"]
    assert not at.warning  # 確率が閾値以上なら注記なし


def test_low_confidence_shows_note_but_keeps_result(monkeypatch):
    import src.predict as predict

    monkeypatch.setattr(
        predict,
        "predict_top_k",
        lambda model, text, k=3: [("Network", 0.172), ("Hardware", 0.165), ("Software", 0.162)],
    )
    at = classify(new_app(), "よろしくお願いします")
    assert not at.exception
    assert len(at.warning) == 1
    assert at.warning[0].proto.title == "確認をおすすめします"
    # 注記は結果をブロックしない
    assert {m.label: m.value for m in at.metric}["予測カテゴリ"] == "Network"
    assert len(at.table[0].value) == 3
    # 確率を「正解率」と断定する表現になっていない
    assert "正解率や絶対的な確実性を示すものではありません" in all_visible_text(at)


def test_model_load_failure_shows_friendly_error(monkeypatch):
    import src.predict as predict

    def broken_load():
        raise FileNotFoundError(f"モデルファイルが見つかりません: {SECRET_PATH}")

    monkeypatch.setattr(predict, "load_model", broken_load)
    at = new_app()

    assert not at.exception  # Streamlit のトレースバック表示ではない
    assert at.error[0].proto.title == "モデルを利用できません"
    text = all_visible_text(at)
    assert SECRET_PATH not in text
    assert "/Users" not in text and "Traceback" not in text
    assert not at.text_area and not at.button  # モデルが無ければ入力欄は出さない


def test_prediction_failure_hides_internal_details(monkeypatch):
    import src.predict as predict

    def broken_predict(*args, **kwargs):
        raise RuntimeError(f"boom at {SECRET_PATH}")

    monkeypatch.setattr(predict, "predict_top_k", broken_predict)
    at = classify(new_app(), "VPNが切れる")

    assert not at.exception
    assert at.error[0].value.startswith("分類中にエラーが発生しました")
    text = all_visible_text(at)
    assert SECRET_PATH not in text and "boom" not in text
    assert not at.metric
