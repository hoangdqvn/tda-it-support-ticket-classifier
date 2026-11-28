"""src/routing.py のテスト。"""

import pytest

from src.predict import load_model
from src.routing import TEAM_BY_CATEGORY, UNKNOWN_TEAM, get_team

EXPECTED_TEAMS = {
    "Network": "ネットワークサポート",
    "Hardware": "ハードウェアサポート",
    "Software": "ソフトウェアサポート",
    "Access": "アカウント・アクセス管理",
    "Storage": "ストレージサポート",
    "Printing": "プリンターサポート",
    "Administrative Rights": "権限管理チーム",
}


def test_all_seven_categories_are_mapped():
    assert len(TEAM_BY_CATEGORY) == 7
    assert set(TEAM_BY_CATEGORY) == set(EXPECTED_TEAMS)


@pytest.mark.parametrize("category,team", EXPECTED_TEAMS.items())
def test_category_maps_to_expected_team(category, team):
    assert get_team(category) == team


def test_every_model_class_has_a_team():
    model = load_model()
    for category in model.classes_:
        assert get_team(category) != UNKNOWN_TEAM


@pytest.mark.parametrize("category", ["Unknown", "", None, "network"])
def test_unknown_category_returns_fallback(category):
    assert get_team(category) == "担当チーム未定（要確認）"
