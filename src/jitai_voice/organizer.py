"""Persistent local tasks, timers, and alarms for Phase 2."""

from __future__ import annotations

import re
import sqlite3
import time
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path


def _key(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _when(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%A at %I:%M %p")


def _remaining(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = []
    for value, unit in ((hours, "hour"), (minutes, "minute"), (seconds, "second")):
        if value:
            parts.append(f"{value} {unit}{'s' if value != 1 else ''}")
    return " ".join(parts) or "less than a second"


class OrganizerStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY, description TEXT NOT NULL,
                created_at REAL NOT NULL, due_at REAL, reminded_at REAL
            );
            CREATE TABLE IF NOT EXISTS timers (
                id INTEGER PRIMARY KEY, label TEXT NOT NULL,
                due_at REAL NOT NULL, created_at REAL NOT NULL,
                fired_at REAL
            );
            CREATE TABLE IF NOT EXISTS alarms (
                id INTEGER PRIMARY KEY, label TEXT NOT NULL,
                due_at REAL NOT NULL, created_at REAL NOT NULL,
                last_alert_at REAL
            );
        """)
        task_columns = {row[1] for row in self.db.execute("PRAGMA table_info(tasks)")}
        with self.db:
            if "due_at" not in task_columns:
                self.db.execute("ALTER TABLE tasks ADD COLUMN due_at REAL")
            if "reminded_at" not in task_columns:
                self.db.execute("ALTER TABLE tasks ADD COLUMN reminded_at REAL")

    def close(self) -> None:
        self.db.close()

    def create_task(self, description: str, remind_time_hhmm: str | None = None,
                    day: str = "today") -> str:
        description = " ".join(description.split()).strip()
        if not description:
            return "Please give the task a description."
        due = None
        if remind_time_hhmm is not None:
            due, error = self._alarm_due(remind_time_hhmm, day)
            if due is None:
                return error
        for row in self.db.execute("SELECT id, description, due_at FROM tasks"):
            if _key(row["description"]) == _key(description):
                if due is not None and row["due_at"] is None:
                    with self.db:
                        self.db.execute("UPDATE tasks SET due_at = ? WHERE id = ?", (due, row["id"]))
                    return f"Added a reminder to task {row['id']} for {_when(due)}: {description}."
                return f"That task already exists as task {row['id']}: {row['description']}."
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO tasks(description, created_at, due_at) VALUES (?, ?, ?)",
                (description, time.time(), due),
            )
        return (f"Created task {cursor.lastrowid}: {description}. " +
                (f"Reminder set for {_when(due)}." if due is not None else
                 "No reminder scheduled."))

    def list_task(self) -> str:
        rows = self.db.execute("SELECT id, description, due_at, reminded_at FROM tasks ORDER BY id").fetchall()
        if not rows:
            return "You have no tasks."
        return "Tasks: " + "; ".join(
            f"{row['id']}: {row['description']}"
            + (f", reminder {_when(row['due_at'])}"
               + (", already announced" if row["reminded_at"] is not None else "")
               if row["due_at"] is not None else ", no reminder scheduled")
            for row in rows
        ) + "."

    def set_task_reminder(self, task_id: int, time_hhmm: str, day: str = "today") -> str:
        row = self.db.execute("SELECT description FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return f"Task {task_id} does not exist. {self.list_task()}"
        due, error = self._alarm_due(time_hhmm, day)
        if due is None:
            return error
        with self.db:
            self.db.execute(
                "UPDATE tasks SET due_at = ?, reminded_at = NULL WHERE id = ?",
                (due, task_id),
            )
        return f"Set a reminder for task {task_id}, {row['description']}, on {_when(due)}."

    def _task(self, task_id: int | None, description: str | None) -> tuple[sqlite3.Row | None, str]:
        if task_id is not None:
            row = self.db.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return (row, "") if row else (None, f"Task {task_id} does not exist. {self.list_task()}")
        if not description:
            return None, "Which task do you mean? " + self.list_task()
        rows = self.db.execute("SELECT * FROM tasks").fetchall()
        if not rows:
            return None, "You have no tasks."
        query = _key(description)
        if query in {"this task", "that task", "the task", "it"}:
            if len(rows) == 1:
                return rows[0], ""
            return None, "Which task ID do you mean? " + self.list_task()
        exact = [row for row in rows if _key(row["description"]) == query]
        if len(exact) == 1:
            return exact[0], ""
        scores = sorted(((SequenceMatcher(None, query, _key(row["description"])).ratio(), row)
                         for row in rows), key=lambda item: item[0], reverse=True)
        best = scores[0][0]
        if best >= 0.76 and (len(scores) == 1 or best - scores[1][0] >= 0.12):
            row = scores[0][1]
            return None, (f"Did you mean task {row['id']}: {row['description']}? "
                          "Please confirm its ID before I change it.")
        options = "; ".join(f"{row['id']}: {row['description']}" for _, row in scores[:3])
        return None, f"I could not identify one task. Did you mean {options}? Please say its ID."

    def update_task(self, new_desc: str, task_id: int | None = None,
                    description: str | None = None) -> str:
        row, error = self._task(task_id, description)
        if row is None:
            return error
        new_desc = " ".join(new_desc.split()).strip()
        if not new_desc:
            return "Please give the updated task a description."
        with self.db:
            self.db.execute("UPDATE tasks SET description = ? WHERE id = ?", (new_desc, row["id"]))
        return f"Updated task {row['id']} to: {new_desc}."

    def delete_task(self, task_id: int | None = None, description: str | None = None) -> str:
        row, error = self._task(task_id, description)
        if row is None:
            return error
        with self.db:
            self.db.execute("DELETE FROM tasks WHERE id = ?", (row["id"],))
        return f"Completed task {row['id']}: {row['description']}."

    def delete_tasks(self, task_ids: list[int] | None = None, all_tasks: bool = False) -> str:
        if all_tasks and task_ids:
            return "Specify task IDs or all tasks, not both. Nothing changed."
        if task_ids is not None and (not isinstance(task_ids, list) or not task_ids
                or len(task_ids) > 100 or any(type(value) is not int or value < 1 for value in task_ids)):
            return "Please give valid numeric task IDs. Nothing changed."
        with self.db:
            rows = self.db.execute("SELECT id FROM tasks ORDER BY id").fetchall()
            existing = {row['id'] for row in rows}
            selected = existing if all_tasks else set(task_ids or [])
            missing = selected - existing
            if missing:
                return "Task IDs not found: " + ", ".join(map(str, sorted(missing))) + ". Nothing changed."
            if not selected:
                return "You have no tasks to delete." if all_tasks else "Which task IDs should I delete?"
            self.db.executemany("DELETE FROM tasks WHERE id=?", ((value,) for value in selected))
        return "Deleted tasks " + ", ".join(map(str, sorted(selected))) + "."

    def set_timer(self, duration_seconds: int, label: str = "timer") -> str:
        if not 1 <= duration_seconds <= 604800:
            return "Timer duration must be between one second and seven days."
        label = " ".join(label.split()).strip() or "timer"
        due = time.time() + duration_seconds
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO timers(label, due_at, created_at) VALUES (?, ?, ?)",
                (label, due, time.time()),
            )
        return f"Set timer {cursor.lastrowid} for {_remaining(duration_seconds)}: {label}."

    def get_all_timers(self) -> str:
        rows = self.db.execute(
            "SELECT id, label, due_at FROM timers WHERE fired_at IS NULL ORDER BY due_at"
        ).fetchall()
        if not rows:
            return "There are no active timers."
        now = time.time()
        return "Timers: " + "; ".join(
            f"{row['id']}: {row['label']}, {_remaining(row['due_at'] - now)} remaining"
            for row in rows
        ) + "."

    def delete_timer(self) -> str:
        row = self.db.execute(
            "SELECT id, label FROM timers WHERE fired_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return "There are no active timers to cancel."
        with self.db:
            self.db.execute("DELETE FROM timers WHERE id = ?", (row["id"],))
        return f"Cancelled the most recent timer, {row['id']}: {row['label']}."

    def _alarm_due(self, clock: str, day: str) -> tuple[float | None, str]:
        match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", clock.strip())
        if not match:
            return None, "Give the alarm time as HH:MM on a 24-hour clock."
        if day not in {"today", "tomorrow"}:
            return None, "Specify today or tomorrow for the alarm."
        now = datetime.now().astimezone()
        due = now.replace(hour=int(match[1]), minute=int(match[2]), second=0, microsecond=0)
        if day == "tomorrow":
            due += timedelta(days=1)
        elif due <= now:
            return None, "That time has passed today. Did you mean tomorrow?"
        return due.timestamp(), ""

    def set_alarm(self, time_hhmm: str, label: str = "alarm", day: str = "today") -> str:
        due, error = self._alarm_due(time_hhmm, day)
        if due is None:
            return error
        label = " ".join(label.split()).strip() or "alarm"
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO alarms(label, due_at, created_at) VALUES (?, ?, ?)",
                (label, due, time.time()),
            )
        return f"Set alarm {cursor.lastrowid} for {_when(due)}: {label}."

    def get_all_alarms(self) -> str:
        rows = self.db.execute("SELECT id, label, due_at FROM alarms ORDER BY due_at").fetchall()
        if not rows:
            return "There are no alarms."
        now = time.time()
        return "Alarms: " + "; ".join(
            f"{row['id']}: {row['label']}, {_when(row['due_at'])}"
            + (", due and ringing" if row["due_at"] <= now else "")
            for row in rows
        ) + "."

    def _alarm(self, alarm_id: int | None) -> tuple[sqlite3.Row | None, str]:
        if alarm_id is not None:
            row = self.db.execute("SELECT * FROM alarms WHERE id = ?", (alarm_id,)).fetchone()
            return (row, "") if row else (None, f"Alarm {alarm_id} does not exist. {self.get_all_alarms()}")
        rows = self.db.execute("SELECT * FROM alarms ORDER BY id").fetchall()
        if len(rows) == 1:
            return rows[0], ""
        return None, "Which alarm ID do you mean? " + self.get_all_alarms()

    def update_alarm(self, alarm_id: int | None = None, time_hhmm: str | None = None,
                     label: str | None = None, day: str = "today") -> str:
        row, error = self._alarm(alarm_id)
        if row is None:
            return error
        if time_hhmm is None and label is None:
            return "Give a new time or label for the alarm."
        due = row["due_at"]
        if time_hhmm is not None:
            due, error = self._alarm_due(time_hhmm, day)
            if due is None:
                return error
        new_label = " ".join(label.split()).strip() if label is not None else row["label"]
        if not new_label:
            return "Give the alarm a label."
        with self.db:
            self.db.execute(
                "UPDATE alarms SET label = ?, due_at = ?, last_alert_at = NULL WHERE id = ?",
                (new_label, due, row["id"]),
            )
        return f"Updated alarm {row['id']} for {_when(due)}: {new_label}."

    def delete_alarm(self, alarm_id: int | None = None) -> str:
        row, error = self._alarm(alarm_id)
        if row is None:
            return error
        with self.db:
            self.db.execute("DELETE FROM alarms WHERE id = ?", (row["id"],))
        return f"Dismissed alarm {row['id']}: {row['label']}."

    def ringing_alarm_id(self) -> int | None:
        row = self.db.execute(
            "SELECT id FROM alarms WHERE last_alert_at IS NOT NULL "
            "ORDER BY last_alert_at DESC LIMIT 1"
        ).fetchone()
        return row["id"] if row else None

    def rearm_due_alarms(self) -> None:
        """Ring persisted overdue alarms promptly after a process restart."""
        with self.db:
            self.db.execute(
                "UPDATE alarms SET last_alert_at = NULL WHERE due_at <= ?",
                (time.time(),),
            )

    def mark_task_announced(self, task_id: int) -> None:
        with self.db:
            self.db.execute(
                "UPDATE tasks SET reminded_at = ? WHERE id = ? AND reminded_at IS NULL",
                (time.time(), task_id),
            )

    def due_events(self, now: float | None = None) -> list[tuple[str, int, str]]:
        """Atomically claim due timers and one alarm ring per 30-second window."""
        now = time.time() if now is None else now
        events: list[tuple[str, int, str]] = []
        with self.db:
            alarms = self.db.execute(
                "SELECT id, label FROM alarms WHERE due_at <= ? AND "
                "(last_alert_at IS NULL OR last_alert_at <= ?) ORDER BY due_at",
                (now, now - 30),
            ).fetchall()
            for row in alarms:
                self.db.execute("UPDATE alarms SET last_alert_at = ? WHERE id = ?", (now, row["id"]))
                events.append(("alarm", row["id"], row["label"]))
            timers = self.db.execute(
                "SELECT id, label FROM timers WHERE due_at <= ? AND fired_at IS NULL ORDER BY due_at",
                (now,),
            ).fetchall()
            for row in timers:
                self.db.execute("UPDATE timers SET fired_at = ? WHERE id = ?", (now, row["id"]))
                events.append(("timer", row["id"], row["label"]))
            tasks = self.db.execute(
                "SELECT id, description FROM tasks WHERE due_at <= ? AND reminded_at IS NULL ORDER BY due_at",
                (now,),
            ).fetchall()
            for row in tasks:
                events.append(("task", row["id"], row["description"]))
        return events
