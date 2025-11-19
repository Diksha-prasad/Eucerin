"""
YouTube ingestion helpers built on googleapiclient.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, List, Sequence

import pandas as pd

try:
    from googleapiclient.discovery import build
except ImportError:  # pragma: no cover
    build = None  # type: ignore

from voice_of_skin.utils import config


def _client(cfg: config.YouTubeConfig):
    if build is None:
        raise RuntimeError("google-api-python-client is not available.")
    return build("youtube", "v3", developerKey=cfg.api_key)


def fetch_youtube_comments(
    cfg: config.YouTubeConfig,
    queries: Sequence[str],
    max_videos: int = 5,
    max_comments: int = 200,
) -> pd.DataFrame:
    service = _client(cfg)
    rows: List[dict] = []
    for query in queries:
        search_response = (
            service.search()
            .list(q=query, type="video", part="id,snippet", maxResults=max_videos)
            .execute()
        )
        for item in search_response.get("items", []):
            video_id = item["id"]["videoId"]
            comment_response = (
                service.commentThreads()
                .list(
                    part="snippet",
                    videoId=video_id,
                    textFormat="plainText",
                    maxResults=max_comments,
                )
                .execute()
            )
            for thread in comment_response.get("items", []):
                snippet = thread["snippet"]["topLevelComment"]["snippet"]
                rows.append(
                    {
                        "platform": "youtube",
                        "source": snippet.get("authorDisplayName", ""),
                        "identifier": thread["id"],
                        "title": item["snippet"].get("title", ""),
                        "text": snippet.get("textDisplay", ""),
                        "created_at": snippet.get("publishedAt"),
                        "url": f"https://youtube.com/watch?v={video_id}",
                        "score": int(snippet.get("likeCount", 0)),
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df


def load_demo_youtube(paths: Iterable[str] | None = None) -> pd.DataFrame:
    files = list(paths) if paths else [str(config.DEMO_DIR / "youtube_comments_sample.csv")]
    frames = []
    for file in files:
        try:
            frames.append(pd.read_csv(file))
        except FileNotFoundError:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.rename(columns={"published_at": "created_at", "video_id": "source", "id": "identifier"}, inplace=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df
