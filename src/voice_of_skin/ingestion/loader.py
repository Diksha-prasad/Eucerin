"""
Convenience wrappers that return a single dataframe for the app.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from voice_of_skin.ingestion import demo, reddit, youtube
from voice_of_skin.utils import config


DEFAULT_SUBREDDITS = [
    "SkincareAddiction",
    "eczema",
    "Rosacea",
    "Acne",
    "sebderm",
]


def load_dataset(
    use_live_sources: bool = False,
    subreddits: Sequence[str] | None = None,
    queries: Sequence[str] | None = None,
) -> pd.DataFrame:
    watch_terms = queries or config.default_watch_terms()
    if not use_live_sources:
        frame = demo.load_demo_files()
        frame["source_type"] = "demo"
        return frame

    frames: list[pd.DataFrame] = []
    reddit_cfg = config.reddit_config()
    youtube_cfg = config.youtube_config()

    if reddit_cfg:
        frames.append(
            reddit.fetch_reddit(
                reddit_cfg,
                subreddits=subreddits or DEFAULT_SUBREDDITS,
                queries=watch_terms,
                limit=400,
            )
        )
    if youtube_cfg:
        frames.append(
            youtube.fetch_youtube_comments(
                youtube_cfg,
                queries=watch_terms,
                max_videos=6,
                max_comments=150,
            )
        )
    if not frames:
        return demo.load_demo_files()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["source_type"] = "live"
    return combined.fillna("")
