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

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Settings":
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        llm = config["llm"]
        return cls(
            base_url=llm["base_url"].rstrip("/"),
            model=llm["model"],
            api_key=os.getenv(llm.get("api_key_env", "JITAI_LLM_API_KEY"), "ollama"),
            database=Path(config.get("storage", {}).get("sqlite_path", "data/jitai.sqlite3")),
            memory_turns=int(config.get("conversation", {}).get("memory_turns", 5)),
            connect_timeout=float(llm.get("connect_timeout_seconds", 5)),
            response_timeout=float(llm.get("first_token_timeout_seconds", 8)),
        )
