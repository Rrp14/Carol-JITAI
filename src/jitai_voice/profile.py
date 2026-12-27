"""Small, device-owned user profile with optional first-run onboarding."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path


def explicit_profile_fields(text: str) -> dict:
    """Extract volunteered facts from compound replies and spoken corrections."""
    fields = {}
    names = [match for match in re.finditer(
        r"\b(?:my name is|you can call me|please call me|call me)\s+"
        r"([a-z][a-z '-]{0,59}?)(?=\s*(?:[,!.?]|\band\b|$))", text, re.I)
        if not re.search(r"\b(?:don't|do not|never)\s*$", text[max(0, match.start() - 15):match.start()], re.I)]
    name = names[-1] if names else None
    if name:
        fields["name"] = name[1].strip()
    age = re.search(r"\b(?:i am|i'm|my age is)\s+(\d{1,3})(?:\s+years? old\b|(?=\s*[,!.?]|$))", text, re.I)
    if age:
        fields["age"] = int(age[1])
    occupation = re.search(r"\b(?:i am|i'm)\s+(?:a|an)\s+([^.!?\n]{1,120})", text, re.I)
    if occupation and re.search(r"\b(?:student|engineer|engineering|developer|teacher|doctor|designer|"
                                r"nurse|accountant|lawyer|manager|researcher|programmer|retired|unemployed)\b",
                                occupation[1], re.I):
        fields["occupation"] = occupation[1].strip(" ,")
    return fields


class ProfileStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS user_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                name TEXT, age INTEGER,
                onboarding_step TEXT NOT NULL DEFAULT 'name',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            self.db.execute("INSERT OR IGNORE INTO user_profile(id) VALUES (1)")
            if "occupation" not in {row[1] for row in self.db.execute("PRAGMA table_info(user_profile)")}:
                self.db.execute("ALTER TABLE user_profile ADD COLUMN occupation TEXT")

    def close(self) -> None:
        self.db.close()

    def snapshot(self) -> dict[str, str | int | None]:
        row = self.db.execute(
            "SELECT name, age, onboarding_step, occupation FROM user_profile WHERE id = 1"
        ).fetchone()
        return {"name": row[0], "age": row[1], "onboarding_step": row[2], "occupation": row[3]}

    def context(self) -> str:
        profile = self.snapshot()
        details = []
        if profile["name"]:
            details.append(f"preferred name: {profile['name']}")
        if profile["age"] is not None:
            details.append(f"age: {profile['age']}")
        if profile["occupation"]:
            details.append(f"occupation or studies: {profile['occupation']}")
        return ("User-provided profile: " + "; ".join(details) +
                ". Do not infer missing profile fields or mention these details unless relevant.") if details else ""

    def set_fields(self, *, name: str | None = None, age: int | None = None,
                   occupation: str | None = None) -> str:
        if name is None and age is None and occupation is None:
            return "Please give a name, age, or occupation to save."
        if name is not None:
            name = " ".join(name.split()).strip(" .!?,")
            if not name or len(name) > 60 or not re.fullmatch(r"[^\d\n\r]+", name):
                return "Please give me a short name without numbers."
        if age is not None and not 1 <= age <= 120:
            return "Please give an age between 1 and 120, or say skip."
        if occupation is not None:
            occupation = " ".join(occupation.split()).strip(" .!,")
            if not occupation or len(occupation) > 120:
                return "Please give a short description of your work or studies."
        with self.db:
            if name is not None:
                self.db.execute("UPDATE user_profile SET name = ?, updated_at = CURRENT_TIMESTAMP WHERE id = 1", (name,))
            if age is not None:
                self.db.execute("UPDATE user_profile SET age = ?, updated_at = CURRENT_TIMESTAMP WHERE id = 1", (age,))
            if occupation is not None:
                self.db.execute("UPDATE user_profile SET occupation = ?, updated_at = CURRENT_TIMESTAMP WHERE id = 1", (occupation,))
        return "Saved your profile. " + self.describe()

    def advance(self, step: str) -> None:
        if step not in {"name", "age", "done"}:
            raise ValueError("Invalid onboarding step")
        with self.db:
            self.db.execute(
                "UPDATE user_profile SET onboarding_step = ?, updated_at = CURRENT_TIMESTAMP WHERE id = 1",
                (step,),
            )

    def clear(self, field: str = "all") -> str:
        if field not in {"name", "age", "occupation", "all"}:
            return "Choose name, age, occupation, or all profile details."
        with self.db:
            if field in {"name", "all"}:
                self.db.execute("UPDATE user_profile SET name = NULL WHERE id = 1")
            if field in {"age", "all"}:
                self.db.execute("UPDATE user_profile SET age = NULL WHERE id = 1")
            if field in {"occupation", "all"}:
                self.db.execute("UPDATE user_profile SET occupation = NULL WHERE id = 1")
            self.db.execute(
                "UPDATE user_profile SET onboarding_step = 'done', updated_at = CURRENT_TIMESTAMP WHERE id = 1"
            )
        return "Forgot your " + ("profile details" if field == "all" else field) + "."

    def describe(self) -> str:
        profile = self.snapshot()
        parts = []
        if profile["name"]:
            parts.append(f"Your name is {profile['name']}.")
        if profile["age"] is not None:
            parts.append(f"You are {profile['age']} years old.")
        if profile["occupation"]:
            parts.append(f"You described your work or studies as {profile['occupation']}.")
        return " ".join(parts) if parts else "I don't have any profile details yet."
