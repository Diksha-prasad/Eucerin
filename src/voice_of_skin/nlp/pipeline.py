"""
Coarse NLP pipeline for cleaning, sentiment, keywords, and clustering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yake

from voice_of_skin.utils.text import dedupe_texts, is_english, normalize_text

_SENTIMENT = SentimentIntensityAnalyzer()
_EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
_YAKE = yake.KeywordExtractor(top=3, n=2)
_STIGMA_WORDS = {
    "ashamed",
    "embarrassed",
    "gross",
    "hiding",
    "anxious",
    "annoyed",
    "itchy",
    "burning",
}


@dataclass
class PipelineArtifacts:
    enriched: pd.DataFrame
    embeddings: np.ndarray


def _sentiment_score(text: str) -> float:
    return float(_SENTIMENT.polarity_scores(text or "")["compound"])


def _emotion_bucket(score: float) -> str:
    if score >= 0.25:
        return "positive"
    if score <= -0.25:
        return "negative"
    return "neutral"


def _stigma_score(text: str) -> float:
    tokens = text.split()
    hits = sum(1 for token in tokens if token in _STIGMA_WORDS)
    return hits / max(len(tokens), 1)


def _keyword_string(text: str) -> str:
    if not text:
        return ""
    try:
        keywords = [kw for kw, _ in _YAKE.extract_keywords(text)]
        return "; ".join(dict.fromkeys(keywords))
    except ValueError:
        return ""


def run_pipeline(df: pd.DataFrame) -> PipelineArtifacts:
    working = df.copy()
    working["created_at"] = pd.to_datetime(working["created_at"], utc=True, errors="coerce")
    working["content"] = (
        working.get("title", "").fillna("") + ". " + working.get("text", "").fillna("")
    ).str.strip()
    working["clean_text"] = working["content"].apply(normalize_text)
    working = working[working["clean_text"].apply(is_english)]
    working = working.drop_duplicates(subset=["identifier", "clean_text"])
    if working.empty:
        return PipelineArtifacts(working, np.array([]))

    uniq_texts = dedupe_texts(working["clean_text"].tolist())
    working = working[working["clean_text"].isin(uniq_texts)]

    working["sentiment"] = working["clean_text"].apply(_sentiment_score)
    working["emotion"] = working["sentiment"].apply(_emotion_bucket)
    working["stigma_score"] = working["clean_text"].apply(_stigma_score)
    working["keywords"] = working["clean_text"].apply(_keyword_string)

    embeddings = _EMBEDDER.encode(
        working["clean_text"].tolist(), batch_size=32, show_progress_bar=False
    )

    n_topics = min(
        max(2, len(working) // 25 or 2),
        len(working),
        12,
    )
    model = KMeans(n_clusters=n_topics or 1, n_init="auto", random_state=42)
    labels = model.fit_predict(embeddings)
    working["topic"] = labels

    return PipelineArtifacts(working.reset_index(drop=True), embeddings)
