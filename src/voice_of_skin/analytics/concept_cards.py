"""
Concept card generator that turns clusters into actionable ideas.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from voice_of_skin.utils import config


@dataclass
class ConceptCard:
    topic_id: int
    headline: str
    innovation_score: float
    metrics: Dict[str, float]
    need: str
    insight: str
    proto_formula: str
    comms_angles: List[str]
    representative_quotes: List[str]


def _normalize(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _topic_name(keywords: str, topic_id: int) -> str:
    parts = [p.strip() for p in keywords.split(";") if p.strip()]
    if parts:
        return ", ".join(parts[:3]).title()
    return f"Topic {topic_id}"


def _proto_formula(keywords: List[str], playbook: Dict[str, List[str]]) -> str:
    for label, ingredients in playbook.items():
        if any(word.lower() in " ".join(keywords).lower() for word in ingredients):
            return f"{label.replace('_', ' ').title()}: {', '.join(ingredients[:3])}"
    return "Barrier repair blend: ceramides + urea + niacinamide"


def _brand_fit_score(keywords: List[str], guardrails: List[str]) -> float:
    if not guardrails:
        return 0.6
    hits = sum(
        1
        for guardrail in guardrails
        if any(word.lower() in guardrail.lower() for word in keywords)
    )
    return _normalize(hits / len(guardrails))


def _negativity_score(sentiments: pd.Series) -> float:
    score = (-sentiments.mean()) / 1.0
    return _normalize(score)


def _momentum_calc(topic_df: pd.DataFrame) -> float:
    today = topic_df["created_at"].max()
    recent = topic_df[topic_df["created_at"] >= (today - timedelta(days=7))]
    prior = topic_df[
        (topic_df["created_at"] < (today - timedelta(days=7)))
        & (topic_df["created_at"] >= (today - timedelta(days=14)))
    ]
    if prior.empty:
        return 1.0 if not recent.empty else 0.0
    delta = (len(recent) - len(prior)) / max(len(prior), 1)
    return _normalize(delta)


def build_concept_cards(df: pd.DataFrame) -> List[ConceptCard]:
    if df.empty:
        return []
    guardrails = config.load_guardrails()
    cards: List[ConceptCard] = []
    total_rows = len(df)
    playbook = guardrails.get("ingredient_playbook", {})
    comms = guardrails.get("comms_angles", [])
    guardrail_text = guardrails.get("guardrails", [])

    for topic_id, topic_df in df.groupby("topic"):
        topic_df = topic_df.sort_values("sentiment")
        keywords = (
            "; ".join(topic_df["keywords"].head(5).dropna().tolist()).split(";")
            if "keywords" in topic_df
            else []
        )
        keywords = [kw.strip() for kw in keywords if kw.strip()]
        topic_name = _topic_name("; ".join(keywords), int(topic_id))
        volume = _normalize(len(topic_df) / total_rows)
        momentum = _momentum_calc(topic_df)
        negativity = _negativity_score(topic_df["sentiment"])
        brand_fit = _brand_fit_score(keywords, guardrail_text)
        innovation = (
            0.35 * volume + 0.35 * momentum + 0.2 * negativity + 0.1 * brand_fit
        )

        need_text = topic_df["content"].iloc[0]
        insight_text = "Key pain points: " + ", ".join(keywords[:4]) if keywords else "Emerging concern"
        formula = _proto_formula(keywords, playbook)
        comms_section = comms[:2] if comms else ["Derm-tested relief", "Visible barrier repair"]
        quotes = topic_df["content"].head(3).tolist()

        cards.append(
            ConceptCard(
                topic_id=int(topic_id),
                headline=topic_name,
                innovation_score=round(float(innovation), 3),
                metrics={
                    "volume": round(float(volume), 3),
                    "momentum": round(float(momentum), 3),
                    "negativity": round(float(negativity), 3),
                    "brand_fit": round(float(brand_fit), 3),
                },
                need=need_text,
                insight=insight_text,
                proto_formula=formula,
                comms_angles=comms_section,
                representative_quotes=quotes,
            )
        )

    cards.sort(key=lambda card: card.innovation_score, reverse=True)
    return cards
