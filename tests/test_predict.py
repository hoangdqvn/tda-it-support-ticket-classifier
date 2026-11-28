"""src/predict.py のテスト。

保存済みモデル（models/ticket_classifier.joblib）を実際に読み込む。
個々の文に対する確率の具体値は検証せず、出力の妥当性と業務上の条件だけを確認する。
"""

import warnings

import pytest
from sklearn.exceptions import InconsistentVersionWarning

from src.predict import (
    LOW_CONFIDENCE_NOTE_THRESHOLD,
    MODEL_PATH,
    TOP_K,
    load_model,
    needs_confirmation,
    predict_top_k,
)

SAMPLE_TICKETS = [
    "在宅勤務中にVPNが30分ほどで切断されてしまいます。",
    "VPNが切れる",
    "共有フォルダの容量がいっぱいで、ファイルが保存できません。",
    "パスワードを忘れてしまい、ログインできません。",
]


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_model_loads_from_default_path(model):
    assert MODEL_PATH.is_absolute()
    assert MODEL_PATH.exists()
    assert hasattr(model, "predict_proba")
    assert len(model.classes_) == 7


def test_model_path_does_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_model() is not None


def test_loading_model_emits_no_sklearn_version_warning():
    # scikit-learn のバージョンが学習時とずれると警告が出る（デプロイ時の不一致検知）
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        load_model()


@pytest.mark.parametrize("text", SAMPLE_TICKETS)
def test_prediction_output_is_valid(model, text):
    result = predict_top_k(model, text)
    valid_categories = set(model.classes_)

    assert len(result) == TOP_K
    categories = [c for c, _ in result]
    assert len(set(categories)) == TOP_K  # 重複なし
    assert set(categories) <= valid_categories
    assert all(isinstance(c, str) for c in categories)
    assert all(0.0 <= p <= 1.0 for _, p in result)


@pytest.mark.parametrize("text", SAMPLE_TICKETS)
def test_top_k_is_sorted_descending(model, text):
    probabilities = [p for _, p in predict_top_k(model, text)]
    assert probabilities == sorted(probabilities, reverse=True)


def test_probabilities_over_all_classes_sum_to_one(model):
    probabilities = model.predict_proba([SAMPLE_TICKETS[0]])[0]
    assert probabilities.sum() == pytest.approx(1.0)
    # Top 3 の合計は 1 以下
    assert sum(p for _, p in predict_top_k(model, SAMPLE_TICKETS[0])) <= 1.0


def test_k_can_be_changed(model):
    assert len(predict_top_k(model, SAMPLE_TICKETS[0], k=1)) == 1
    assert len(predict_top_k(model, SAMPLE_TICKETS[0], k=7)) == 7


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "\u3000\u3000", None])
def test_empty_input_is_rejected(model, text):
    with pytest.raises(ValueError):
        predict_top_k(model, text)


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "no_such_model.joblib")


def test_corrupted_model_file_raises(tmp_path):
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"this is not a joblib file")
    with pytest.raises(Exception):
        load_model(broken)


def test_model_without_predict_proba_is_rejected(tmp_path):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    svc = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC())])
    svc.fit(["alpha beta", "gamma delta", "alpha gamma", "beta delta"], ["x", "y", "x", "y"])
    path = tmp_path / "svc.joblib"
    joblib.dump(svc, path)
    with pytest.raises(ValueError):
        load_model(path)


def test_needs_confirmation_threshold_boundary():
    assert needs_confirmation(LOW_CONFIDENCE_NOTE_THRESHOLD - 0.001) is True
    assert needs_confirmation(LOW_CONFIDENCE_NOTE_THRESHOLD) is False
    assert needs_confirmation(0.9) is False
