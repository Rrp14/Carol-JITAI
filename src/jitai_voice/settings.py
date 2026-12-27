"""Small typed settings loader for the example YAML configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    api_key: str
    database: Path
    memory_turns: int
    connect_timeout: float
    response_timeout: float
    think: bool | None
    fallback_enabled: bool
    fallback_base_url: str | None
    fallback_model: str | None
    fallback_api_key: str
    fallback_api_key_env: str | None
    fallback_timeout: float
    fallback_cooldown: float

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Settings":
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        llm = config["llm"]
        fallback = llm.get("fallback", {}) or {}
        fallback_key_env = fallback.get("api_key_env", "GROQ_API_KEY")
        fallback_enabled = bool(fallback.get("enabled", False))
        return cls(
            base_url=llm["base_url"].rstrip("/"),
            model=llm["model"],
            api_key=os.getenv(llm.get("api_key_env", "JITAI_LLM_API_KEY"), "ollama"),
            database=Path(config.get("storage", {}).get("sqlite_path", "data/jitai.sqlite3")),
            memory_turns=int(config.get("conversation", {}).get("memory_turns", 5)),
            connect_timeout=float(llm.get("connect_timeout_seconds", 5)),
            response_timeout=float(llm.get("first_token_timeout_seconds", 8)),
            think=llm.get("think", False),
            fallback_enabled=fallback_enabled,
            fallback_base_url=(fallback.get("base_url") if fallback_enabled else None),
            fallback_model=(fallback.get("model") if fallback_enabled else None),
            fallback_api_key=(os.getenv(fallback_key_env, "") if fallback_enabled else ""),
            fallback_api_key_env=(fallback_key_env if fallback_enabled else None),
            fallback_timeout=float(fallback.get("timeout_seconds", 20)),
            fallback_cooldown=float(fallback.get("cooldown_seconds", 60)),
        )
