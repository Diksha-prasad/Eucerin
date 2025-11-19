"""
Reddit ingestion utilities built around the official PRAW client.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Iterable, List, Sequence

import pandas as pd

try:
    import praw
except ImportError:  # pragma: no cover - optional dependency during linting
    praw = None  # type: ignore

from voice_of_skin.utils import config


@dataclass
class RedditPost:
    platform: str
    source: str
    identifier: str
    title: str
    text: str
    created_at: datetime
    url: str
    score: int


def _create_client(cfg: config.RedditConfig):
    if praw is None:
        raise RuntimeError("praw is not installed inside the virtual environment.")
    return praw.Reddit(
        client_id=cfg.client_id,
        client_secret=cfg.client_secret,
        user_agent=cfg.user_agent,
        check_for_async=False,
    )


def fetch_reddit(
    cfg: config.RedditConfig,
    subreddits: Sequence[str],
    queries: Sequence[str],
    limit: int = 200,
) -> pd.DataFrame:
    client = _create_client(cfg)
    rows: List[RedditPost] = []
    for subreddit in subreddits:
        sr = client.subreddit(subreddit)
        if queries:
            for query in queries:
                for post in sr.search(query, sort="new", limit=limit):
                    rows.append(
                        RedditPost(
                            platform="reddit",
                            source=subreddit,
                            identifier=post.id,
                            title=post.title or "",
                            text=f"{post.selftext or ''}".strip(),
                            created_at=datetime.utcfromtimestamp(post.created_utc),
                            url=post.url,
                            score=int(post.score or 0),
                        )
                    )
        else:
            for post in sr.new(limit=limit):
                rows.append(
                    RedditPost(
                        platform="reddit",
                        source=subreddit,
                        identifier=post.id,
                        title=post.title or "",
                        text=f"{post.selftext or ''}".strip(),
                        created_at=datetime.utcfromtimestamp(post.created_utc),
                        url=post.url,
                        score=int(post.score or 0),
                    )
                )
    data = pd.DataFrame([asdict(row) for row in rows])
    if data.empty:
        return data
    data["created_at"] = pd.to_datetime(data["created_at"], utc=True)
    return data


def load_demo_reddit(paths: Iterable[str] | None = None) -> pd.DataFrame:
    files = list(paths) if paths else [str(config.DEMO_DIR / "reddit_sample.csv")]
    frames = []
    for file in files:
        try:
            frame = pd.read_csv(file)
            frames.append(frame)
        except FileNotFoundError:
            continue
    if not frames:
        return pd.DataFrame(
            columns=[
                "platform",
                "source",
                "identifier",
                "title",
                "text",
                "created_at",
                "url",
                "score",
            ]
        )
    df = pd.concat(frames, ignore_index=True)
    if "created_utc" in df.columns:
        df.rename(columns={"created_utc": "created_at", "id": "identifier"}, inplace=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df
