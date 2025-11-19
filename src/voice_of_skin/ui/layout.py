"""
Streamlit rendering helpers.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from voice_of_skin.analytics.concept_cards import ConceptCard
from voice_of_skin.analytics.trends import TrendResult


def render_trend_radar(trends: list[TrendResult]) -> None:
    if not trends:
        st.info("No trend data available yet. Add demo data or connect APIs.")
        return
    df = pd.DataFrame(
        [
            {
                "Term": t.term,
                "Mentions (7d)": t.current_mentions,
                "WoW %": round(t.wow_change * 100, 1),
                "Avg Sentiment": round(t.avg_sentiment, 3),
                "Burst": "Yes" if t.burst else "No",
            }
            for t in trends
        ]
    )
    st.dataframe(df, use_container_width=True)


def render_trend_chart(trend: TrendResult) -> None:
    if not trend.forecast:
        return
    future = pd.DataFrame(
        {
            "Day": list(range(1, len(trend.forecast) + 1)),
            "Forecasted Mentions": trend.forecast,
        }
    )
    chart = (
        alt.Chart(future)
        .mark_line()
        .encode(x="Day", y="Forecasted Mentions")
        .properties(height=200)
    )
    st.altair_chart(chart, use_container_width=True)


def render_heatmap(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("No posts to visualize.")
        return
    pivot = (
        df.groupby(["topic", "emotion"])
        .size()
        .reset_index(name="count")
        .rename(columns={"topic": "Topic"})
    )
    chart = (
        alt.Chart(pivot)
        .mark_rect()
        .encode(
            x="emotion:N",
            y="Topic:N",
            color="count:Q",
            tooltip=["Topic", "emotion", "count"],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)


def render_concept_cards(cards: list[ConceptCard]) -> None:
    if not cards:
        st.info("Concept cards will appear once topics are detected.")
        return
    for card in cards:
        with st.container(border=True):
            st.subheader(f"{card.headline} - Score {card.innovation_score}")
            cols = st.columns(4)
            for idx, (label, val) in enumerate(card.metrics.items()):
                cols[idx % 4].metric(label.capitalize(), val)
            st.write(f"**Need:** {card.need}")
            st.write(f"**Insight:** {card.insight}")
            st.write(f"**Proto Formula:** {card.proto_formula}")
            st.write(f"**Comms Angles:** {', '.join(card.comms_angles)}")
            st.caption("Key Quotes")
            for quote in card.representative_quotes:
                st.write(f"- {quote}")
