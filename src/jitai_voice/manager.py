"""Deterministic mode gate and persistent announcement backlog."""

import time

from .organizer import OrganizerStore


class AgentManager:
    def __init__(self, organizer: OrganizerStore):
        self.store = organizer
        self.db = organizer.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS mode_state (
                id INTEGER PRIMARY KEY CHECK(id=1), mode TEXT NOT NULL);
            INSERT OR IGNORE INTO mode_state VALUES (1, 'normal');
            CREATE TABLE IF NOT EXISTS event_backlog (
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL, event_id INTEGER NOT NULL,
                label TEXT NOT NULL, due_at REAL NOT NULL, created_at REAL NOT NULL,
                delivered INTEGER NOT NULL DEFAULT 0,
                UNIQUE(kind, event_id, due_at, created_at));
            CREATE TABLE IF NOT EXISTS task_followups (
                task_id INTEGER, created_at REAL, due_at REAL, count INTEGER DEFAULT 0,
                last_at REAL DEFAULT 0, soon INTEGER DEFAULT 0,
                PRIMARY KEY(task_id,created_at,due_at));
            CREATE TABLE IF NOT EXISTS supervisor_state (
                id INTEGER PRIMARY KEY CHECK(id=1), last_prompt REAL NOT NULL);
            INSERT OR IGNORE INTO supervisor_state VALUES(1,0);
        """)

    @property
    def mode(self):
        return self.db.execute("SELECT mode FROM mode_state WHERE id=1").fetchone()[0]

    def set_mode(self, mode: str) -> str:
        if mode not in {'normal', 'dnd'}:
            return "Choose normal or dnd."
        with self.db:
            self.db.execute("UPDATE mode_state SET mode=? WHERE id=1", (mode,))
        return ("Do Not Disturb is on. Alarms still ring."
                if mode == 'dnd' else "Normal mode is on.")

    def hold(self, event):
        kind, event_id, label = event
        if kind not in {'task', 'timer'}:
            return False
        table = 'tasks' if kind == 'task' else 'timers'
        row = self.db.execute(f"SELECT due_at, created_at FROM {table} WHERE id=?", (event_id,)).fetchone()
        if row is None:
            return True
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO event_backlog(kind,event_id,label,due_at,created_at) VALUES (?,?,?,?,?)",
                            (kind, event_id, label, row['due_at'], row['created_at']))
            if kind == 'task':
                self.db.execute("UPDATE tasks SET reminded_at=? WHERE id=?", (time.time(), event_id))
        return True

    def task_followups(self, now=None, available=True):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        now = time.time() if now is None else now
        if self.mode == 'dnd' or not available or not 6 <= datetime.fromtimestamp(now,ZoneInfo('Asia/Kolkata')).hour < 22:
            return []
        last = self.db.execute('SELECT last_prompt FROM supervisor_state WHERE id=1').fetchone()[0]
        if now-last < 120:
            return []
        messages = []
        with self.db:
            for row in self.db.execute('SELECT * FROM tasks WHERE due_at IS NOT NULL AND due_at<=?',(now+900,)).fetchall():
                key = (row['id'],row['created_at'],row['due_at'])
                self.db.execute('INSERT OR IGNORE INTO task_followups(task_id,created_at,due_at) VALUES(?,?,?)',key)
                state = self.db.execute('SELECT * FROM task_followups WHERE task_id=? AND created_at=? AND due_at=?',key).fetchone()
                soon = now < row['due_at']
                if soon:
                    if state['soon']: continue
                elif row['reminded_at'] is None or now-max(row['due_at'],row['reminded_at']) < 120 or state['count'] >= 2 or now-state['last_at'] < 120:
                    continue
                if len(messages)>=3: break
                messages.append(f"Task {row['id']} {row['description']}: {'due within fifteen minutes' if soon else 'past due; say finished task '+str(row['id'])+' or snooze task '+str(row['id'])}.")
                self.db.execute('UPDATE task_followups SET soon=?,count=?,last_at=? WHERE task_id=? AND created_at=? AND due_at=?',
                    (1 if soon else state['soon'],state['count']+(0 if soon else 1),now,*key))
            if messages:
                self.db.execute('UPDATE supervisor_state SET last_prompt=? WHERE id=1',(now,))
        return messages

    def snooze_task(self, task_id, minutes=30):
        if type(minutes) is not int or not 1 <= minutes <= 1440:
            return 'Choose a snooze from one minute to one day.'
        with self.db:
            changed = self.db.execute('UPDATE tasks SET due_at=?,reminded_at=NULL WHERE id=?',(time.time()+minutes*60,task_id)).rowcount
        return f'Snoozed task {task_id} for {minutes} minutes.' if changed else 'No task has that ID.'

    def catch_up(self) -> str:
        rows = self.db.execute("SELECT * FROM event_backlog WHERE delivered=0 ORDER BY id").fetchall()
        valid = []
        with self.db:
            for row in rows:
                table = 'tasks' if row['kind'] == 'task' else 'timers'
                current = self.db.execute(f"SELECT * FROM {table} WHERE id=?", (row['event_id'],)).fetchone()
                if current and current['due_at'] == row['due_at'] and current['created_at'] == row['created_at']:
                    if len(valid) >= 5:
                        continue
                    label = current['description'] if row['kind'] == 'task' else current['label']
                    valid.append(f"{row['kind']} {row['event_id']}: {label}")
                self.db.execute("UPDATE event_backlog SET delivered=1 WHERE id=?", (row['id'],))
        if not valid:
            return "There are no held reminders."
        summary = "; ".join(valid[:5])
        count = self.db.execute("SELECT count(*) FROM event_backlog WHERE delivered=0").fetchone()[0]
        extra = f" {count} more held events remain; say check backlog to hear the next batch." if count else ""
        return "While Do Not Disturb was on: " + summary + "." + extra
