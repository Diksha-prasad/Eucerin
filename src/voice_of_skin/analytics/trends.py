"""
Trend analytics: WoW deltas, burst flag, and short forecasts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable, List

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass
class TrendResult:
    term: str
    current_mentions: int
    wow_change: float
    avg_sentiment: float
    burst: bool
    forecast: List[float]


def explode_terms(df: pd.DataFrame, watch_terms: Iterable[str]) -> pd.DataFrame:
    terms = [t.lower() for t in watch_terms]
    records = []
    for _, row in df.iterrows():
        text = (row.get("clean_text") or "").lower()
        hits = [term for term in terms if term in text]
        hits = hits or ["other"]
        for term in hits:
            records.append(
                {
                    "term": term,
                    "date": row["created_at"].date(),
                    "sentiment": row.get("sentiment", 0.0),
                    "emotion": row.get("emotion", "neutral"),
                    "topic": row.get("topic"),
                }
            )
    exploded = pd.DataFrame(records)
    return exploded


def _series_for_term(df: pd.DataFrame, term: str) -> pd.Series:
    filtered = df[df["term"] == term]
    daily = (
        filtered.groupby("date")
        .size()
        .reindex(pd.date_range(df["date"].min(), df["date"].max(), freq="D"), fill_value=0)
    )
    daily.index.name = "date"
    return daily


def _forecast_counts(series: pd.Series, periods: int = 14) -> List[float]:
    if series.sum() == 0 or len(series) < 4:
        return []
    try:
        model = ExponentialSmoothing(series, trend="add", seasonal=None)
        forecast = model.fit().forecast(periods)
        return [max(0.0, float(val)) for val in forecast]
    except Exception:
        return []


def summarize_trends(df: pd.DataFrame, watch_terms: Iterable[str]) -> List[TrendResult]:
    exploded = explode_terms(df, watch_terms)
    if exploded.empty:
        return []
    exploded["date"] = pd.to_datetime(exploded["date"])
    today = exploded["date"].max()
    last_week = today - timedelta(days=6)
    prev_week = last_week - timedelta(days=7)

    summary = []
    for term in exploded["term"].unique():
        series = _series_for_term(exploded, term)
        current = int(series[series.index >= last_week].sum())
        previous = int(series[(series.index >= prev_week) & (series.index < last_week)].sum())
        wow_change = (
            (current - previous) / max(previous, 1) if (current + previous) > 0 else 0.0
        )
        latest_day = float(series.iloc[-1])
        mean = float(series.mean())
        std = float(series.std() or 1.0)
        burst_flag = latest_day > mean + 2 * std
        avg_sentiment = float(
            exploded[exploded["term"] == term]["sentiment"].mean(skipna=True) or 0.0
        )
        summary.append(
            TrendResult(
                term=term,
                current_mentions=current,
                wow_change=wow_change,
                avg_sentiment=avg_sentiment,
                burst=burst_flag,
                forecast=_forecast_counts(series),
            )
        )

    summary.sort(key=lambda item: (item.burst, item.wow_change, item.current_mentions), reverse=True)
    return summary
