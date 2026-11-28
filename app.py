"""AIによるIT問い合わせ分類・振り分け支援アプリ（デモ）。

モデルの学習は行わず、src/train.py で保存済みのモデルを読み込んで予測する。
"""

import logging

import pandas as pd
import streamlit as st

from src.predict import load_model, needs_confirmation, predict_top_k
from src.routing import get_team

logger = logging.getLogger(__name__)

APP_TITLE = "AIによるIT問い合わせ分類・振り分け支援アプリ"

st.set_page_config(page_title=APP_TITLE)


@st.cache_resource
def get_model():
    """モデルは1回だけ読み込んで使い回す（リクエストごとに再学習・再読込しない）。"""
    return load_model()


st.title(APP_TITLE)
st.write(
    "ITサポートへの問い合わせ内容を入力すると、AIが問い合わせカテゴリを予測し、"
    "担当チームの候補を提案します。"
)
st.caption("教育用のデモアプリです。実際のチケットの自動割り当ては行いません。")

# 利用者にはエラーの詳細（パスや例外内容）を見せず、詳細は開発者向けログに残す
try:
    model = get_model()
except Exception:
    logger.exception("モデルの読み込みに失敗しました")
    st.error(
        "モデルの読み込みに失敗しました。管理者に連絡するか、しばらくしてからもう一度お試しください。",
        title="モデルを利用できません",
    )
    st.stop()

ticket_text = st.text_area(
    "問い合わせ内容",
    height=160,
    max_chars=2000,
    placeholder="例：在宅勤務中にVPNが30分ほどで切断されてしまいます。",
)

if st.button("分類する", type="primary"):
    if not ticket_text.strip():
        st.error("問い合わせ内容を入力してください。")
    else:
        try:
            top3 = predict_top_k(model, ticket_text)
        except Exception:
            logger.exception("分類中にエラーが発生しました")
            st.error("分類中にエラーが発生しました。時間をおいて再度お試しください。")
        else:
            best_category, best_prob = top3[0]
            with st.container(border=True):
                st.subheader("分類結果")
                col_category, col_team = st.columns(2)
                col_category.metric("予測カテゴリ", best_category)
                col_team.metric("推奨チーム", get_team(best_category))

                st.write("予測確率の上位3件")
                st.table(
                    pd.DataFrame(
                        {
                            "順位": range(1, len(top3) + 1),
                            "カテゴリ": [c for c, _ in top3],
                            "予測確率": [f"{p * 100:.1f}%" for _, p in top3],
                        }
                    ),
                    hide_index=True,
                    alt="予測確率が高い順のカテゴリ上位3件",
                )

                if needs_confirmation(best_prob):
                    st.warning(
                        "最上位の予測確率が低めです。内容を確認し、必要に応じて担当者が分類を見直してください。",
                        title="確認をおすすめします",
                    )
                st.caption(
                    "予測確率はモデルが出力した値であり、実際の正解率や絶対的な確実性を示すものではありません。"
                    "最終的な振り分けは担当者が確認してください。"
                )
