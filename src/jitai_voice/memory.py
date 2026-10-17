"""Device-owned episodic conversation memory."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class ConversationMemory:
    def __init__(self, path: Path, turns: int = 5) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS episodic_memory
            (turn_id INTEGER PRIMARY KEY, role TEXT NOT NULL, content TEXT NOT NULL,
             ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_state
            (key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
        self.db.commit()
        self.turns = turns

    def recent(self) -> list[dict[str, str]]:
        rows = self.db.execute(
            "SELECT role, content FROM episodic_memory ORDER BY turn_id DESC LIMIT ?",
            (self.turns * 2,),
        ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def add_turn(self, user: str, assistant: str) -> None:
        with self.db:
            self.db.executemany(
                "INSERT INTO episodic_memory(role, content) VALUES (?, ?)",
                (("user", user), ("assistant", assistant)),
            )
            self.db.execute(
                "DELETE FROM episodic_memory WHERE turn_id NOT IN "
                "(SELECT turn_id FROM episodic_memory ORDER BY turn_id DESC LIMIT ?)",
                (self.turns * 2,),
            )

    def get_state(self, key: str, default: str = "") -> str:
        row = self.db.execute(
            "SELECT value FROM memory_state WHERE key = ?", (key,),
        ).fetchone()
        return row[0] if row else default

    def set_state(self, key: str, value: str) -> None:
        with self.db:
            if value:
                self.db.execute(
                    "INSERT INTO memory_state(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
            else:
                self.db.execute("DELETE FROM memory_state WHERE key = ?", (key,))

    def close(self) -> None:
        self.db.close()
