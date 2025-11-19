"""
Utility helpers for loading configuration, secrets, and guardrails data.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import yaml
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"
DEMO_DIR = DATA_DIR / "demo"
CONFIG_DIR = BASE_DIR / "config"


def _load_dotenv() -> None:
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)


_load_dotenv()


@dataclass
class RedditConfig:
    client_id: str
    client_secret: str
    user_agent: str


@dataclass
class YouTubeConfig:
    api_key: str


def reddit_config() -> RedditConfig | None:
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT")
    if not (client_id and client_secret and user_agent):
        return None
    return RedditConfig(
        client_id=client_id.strip(),
        client_secret=client_secret.strip(),
        user_agent=user_agent.strip(),
    )


def youtube_config() -> YouTubeConfig | None:
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        return None
    return YouTubeConfig(api_key=api_key.strip())


def default_watch_terms() -> List[str]:
    terms = os.getenv(
        "WATCHLIST_TERMS",
        "skin barrier,eczema,itch relief,thiamidol,hyperpigmentation,fragrance-free",
    )
    return [t.strip() for t in terms.split(",") if t.strip()]


def load_guardrails() -> Dict[str, Sequence[str]]:
    guardrail_path = CONFIG_DIR / "guardrails.yml"
    if not guardrail_path.exists():
        return {
            "guardrails": [],
            "ingredient_playbook": {},
            "comms_angles": [],
        }
    with guardrail_path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    return {
        "guardrails": content.get("guardrails", []),
        "ingredient_playbook": content.get("ingredient_playbook", {}),
        "comms_angles": content.get("comms_angles", []),
    }
