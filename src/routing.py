"""カテゴリから担当チームを決めるルーティング（ルールベース）。

予測されたカテゴリ名だけを使い、外部のAIやAPIは使わない。
"""

TEAM_BY_CATEGORY = {
    "Network": "ネットワークサポート",
    "Hardware": "ハードウェアサポート",
    "Software": "ソフトウェアサポート",
    "Access": "アカウント・アクセス管理",
    "Storage": "ストレージサポート",
    "Printing": "プリンターサポート",
    "Administrative Rights": "権限管理チーム",
}

# 未知のカテゴリが来たときの表示（誤った担当を断定しない）
UNKNOWN_TEAM = "担当チーム未定（要確認）"


def get_team(category):
    """カテゴリ名に対応する担当チーム名を返す。未登録なら UNKNOWN_TEAM。"""
    return TEAM_BY_CATEGORY.get(category, UNKNOWN_TEAM)
