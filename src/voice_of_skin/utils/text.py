"""
Shared helpers for text cleaning, language filtering, and deduplication.
"""
from __future__ import annotations

import re
from typing import Iterable, List

from langdetect import DetectorFactory, detect
from textdistance import Sorensen

DetectorFactory.seed = 42

_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+")
_SOR = Sorensen()


def normalize_text(value: str) -> str:
    """Lowercase, strip URLs, collapse whitespace."""
    text = value or ""
    text = _URL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def is_english(value: str, threshold: float = 0.65) -> bool:
    sample = (value or "").strip()
    if len(sample) < 20:
        return True
    try:
        return detect(sample) == "en"
    except Exception:
        return False


def dedupe_texts(texts: Iterable[str], similarity: float = 0.92) -> List[str]:
    """Remove near-duplicate sentences using Sorensen similarity."""
    uniques: List[str] = []
    for text in texts:
        norm = normalize_text(text)
        if not norm:
            continue
        if any(_SOR.normalized_similarity(norm, seen) >= similarity for seen in uniques):
            continue
        uniques.append(norm)
    return uniques
