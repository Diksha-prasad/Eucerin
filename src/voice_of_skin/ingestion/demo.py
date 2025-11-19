"""
Helpers for loading offline demo CSVs bundled with the repo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd

from voice_of_skin.utils import config


def _read_csvs(files: Iterable[Path]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for file in files:
        if file.exists():
            frames.append(pd.read_csv(file))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_demo_files() -> pd.DataFrame:
    reddit = config.DEMO_DIR / "reddit_sample.csv"
    youtube = config.DEMO_DIR / "youtube_comments_sample.csv"
    tiktok = config.DEMO_DIR / "tiktok_sample.csv"

    frames = []
    for file in (reddit, youtube, tiktok):
        frame = _read_csvs([file])
        if frame.empty:
            continue
        if "created_utc" in frame.columns:
            frame.rename(columns={"created_utc": "created_at"}, inplace=True)
        if "published_at" in frame.columns:
            frame.rename(columns={"published_at": "created_at"}, inplace=True)
        if "id" in frame.columns and "identifier" not in frame.columns:
            frame.rename(columns={"id": "identifier"}, inplace=True)
        frame["created_at"] = pd.to_datetime(frame.get("created_at"), utc=True, errors="coerce")
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    normalized = pd.concat(frames, ignore_index=True, sort=False).fillna("")
    normalized["platform"] = normalized.get("platform", "demo")
    normalized["text"] = normalized.get("text", "")
    normalized["title"] = normalized.get("title", "")
    normalized["url"] = normalized.get("url", "")
    normalized["source"] = normalized.get("source", normalized.get("subreddit", "demo"))
    normalized["score"] = normalized.get("score", 0).fillna(0)
    normalized["identifier"] = normalized.get("identifier", normalized.index.astype(str))
    return normalized[
        [
            "platform",
            "source",
            "identifier",
            "title",
            "text",
            "created_at",
            "url",
            "score",
        ]
    ]
