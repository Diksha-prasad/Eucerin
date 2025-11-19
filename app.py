"""
Streamlit entry point for The Voice of Skin dashboard.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voice_of_skin.analytics.concept_cards import build_concept_cards
from voice_of_skin.analytics.exporter import (
    export_concept_cards_csv,
    export_concept_cards_pdf,
)
from voice_of_skin.analytics.trends import summarize_trends
from voice_of_skin.ingestion.loader import load_dataset
from voice_of_skin.nlp.pipeline import run_pipeline
from voice_of_skin.ui.layout import (
    render_concept_cards,
    render_heatmap,
    render_trend_chart,
    render_trend_radar,
)
from voice_of_skin.utils import config


st.set_page_config(page_title="The Voice of Skin", layout="wide")
st.title("The Voice of Skin - Trend Radar")


@st.cache_data(show_spinner=True)
def _load_data(use_live: bool, watch_terms: tuple[str, ...]) -> pd.DataFrame:
    return load_dataset(use_live_sources=use_live, queries=list(watch_terms))


def _export_cards(cards) -> tuple[bytes, bytes]:
    export_dir = ROOT / "assets" / "exports"
    csv_path = export_concept_cards_csv(cards, export_dir / "concept_cards.csv")
    pdf_path = export_concept_cards_pdf(cards, export_dir / "concept_cards.pdf")
    return csv_path.read_bytes(), pdf_path.read_bytes()


with st.sidebar:
    st.header("Controls")
    use_live = st.toggle("Use Live APIs (requires keys)", value=False)
    watch_input = st.text_area(
        "Watch terms (comma separated)",
        value=", ".join(config.default_watch_terms()),
    )
    watch_terms = tuple(term.strip() for term in watch_input.split(",") if term.strip())
    st.caption("Switch to demo mode if the APIs are unavailable.")
    if st.button("Clear cache"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

raw_df = _load_data(use_live, watch_terms)
if raw_df.empty:
    st.warning("No data available. Check your API keys or keep demo CSVs in data/demo.")
    st.stop()

artifacts = run_pipeline(raw_df)
processed = artifacts.enriched

if processed.empty:
    st.warning("No English posts detected for the selected filters.")
    st.stop()

trends = summarize_trends(processed, watch_terms or config.default_watch_terms())
cards = build_concept_cards(processed)

tab_radar, tab_heatmap, tab_ideas, tab_export = st.tabs(
    ["Trend Radar", "Frustrations Heatmap", "Idea Studio", "Exports"]
)

with tab_radar:
    render_trend_radar(trends)
    if trends:
        st.caption("Forecast preview for the top mover.")
        render_trend_chart(trends[0])

with tab_heatmap:
    render_heatmap(processed)
    st.caption("Emotion vs. topic distribution across the latest posts.")

with tab_ideas:
    render_concept_cards(cards)

with tab_export:
    if cards:
        csv_bytes, pdf_bytes = _export_cards(cards)
        st.download_button(
            "Download Concept Cards CSV",
            data=csv_bytes,
            file_name="concept_cards.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Concept Cards PDF",
            data=pdf_bytes,
            file_name="concept_cards.pdf",
            mime="application/pdf",
        )
    else:
        st.info("Generate cards first via the Idea Studio tab.")
