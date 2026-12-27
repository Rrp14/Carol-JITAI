"""User-confirmed recurring plans and observed outcomes; no learned policy."""
import json
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .local_intent import _alarm_clock


class RoutineStore:
    def __init__(self, organizer):
        self.db = organizer.db
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS schedule_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL,
                local_start TEXT NOT NULL, local_end TEXT, weekdays TEXT NOT NULL,
                timezone TEXT NOT NULL, policy TEXT NOT NULL, grace_minutes INTEGER NOT NULL DEFAULT 15,
                enabled INTEGER NOT NULL DEFAULT 1, effective_from REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS routine_occurrences (
                id INTEGER PRIMARY KEY AUTOINCREMENT, schedule_item_id INTEGER NOT NULL,
                local_date TEXT NOT NULL, planned_at REAL NOT NULL, end_at REAL,
                status TEXT NOT NULL DEFAULT 'planned', prompted_at REAL, reported_at REAL,
                reported_time TEXT, alarm_id INTEGER, checkin_at REAL,
                UNIQUE(schedule_item_id,local_date));
            CREATE TABLE IF NOT EXISTS routine_setup (
                id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL);
        ''')
        if 'alarm_due' not in {row[1] for row in self.db.execute('PRAGMA table_info(routine_occurrences)')}:
            with self.db:
                self.db.execute('ALTER TABLE routine_occurrences ADD COLUMN alarm_due REAL')

    def state(self):
        row = self.db.execute('SELECT state FROM routine_setup WHERE id=1').fetchone()
        return json.loads(row[0]) if row else {}

    def save_state(self, state):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO routine_setup VALUES(1,?)', (json.dumps(state),))

    def listing(self):
        rows = self.db.execute('SELECT * FROM schedule_items WHERE enabled=1').fetchall()
        return 'Your routine: ' + '; '.join(self.summary(dict(row)) for row in rows) if rows else 'No recurring routines are enabled.'

    @staticmethod
    def summary(item):
        names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        days = item['weekdays']
        if isinstance(days, str):
            days = json.loads(days)
        return (f"{str(item['id']) + ': ' if 'id' in item else ''}{item['label']} at {item['local_start']}"
                + (f" to {item['local_end']}" if item.get('local_end') else '')
                + ', ' + ', '.join(names[d] for d in days) + f", {item['timezone']}, {item['policy']}")

    def propose(self, label, local_start, weekdays='daily', policy='silent', local_end=None, timezone='Asia/Kolkata'):
        if not label.strip() or len(label) > 120:
            return 'Please give a short routine name.'
        if policy not in {'silent', 'remind', 'wake'}:
            return 'Choose silent, remind, or wake.'
        try:
            ZoneInfo(timezone)
            for clock in [local_start, local_end] if local_end else [local_start]:
                if not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d', clock):
                    raise ValueError()
            days = {'daily': list(range(7)), 'weekdays': list(range(5)), 'weekends': [5, 6]}[weekdays]
        except (ValueError, KeyError, TypeError):
            return 'Use valid HH:MM times, a valid timezone, and daily, weekdays, or weekends.'
        draft = dict(label=label.strip(), local_start=local_start, local_end=local_end,
                     weekdays=days, timezone=timezone, policy=policy)
        state = self.state()
        state['draft'] = draft
        self.save_state(state)
        return 'Proposed: ' + self.summary(draft) + '. Say confirm routine to save, or cancel routine setup.'

    def confirm(self):
        state = self.state()
        draft = state.get('draft')
        if not draft:
            return 'There is no routine proposal to confirm.'
        for row in self.db.execute('SELECT * FROM schedule_items WHERE enabled=1'):
            old = dict(row)
            if old['id'] == draft.get('edit_id'):
                continue
            if old['label'].casefold() == draft['label'].casefold():
                return 'That routine already exists. Remove it by ID before replacing it.'
            if draft['local_end'] and old['local_end'] and set(json.loads(old['weekdays'])) & set(draft['weekdays']):
                def spans(start, end):
                    a, b = [int(t[:2])*60 + int(t[3:]) for t in (start, end)]
                    return [(a, b)] if b > a else [(a, 1440), (0, b)]
                if any(max(a,c) < min(b,d) for a,b in spans(draft['local_start'], draft['local_end'])
                       for c,d in spans(old['local_start'],old['local_end'])):
                    return 'That block overlaps an existing routine. Change the proposal before confirming.'
        with self.db:
            if draft.get('edit_id'):
                self.db.execute('UPDATE schedule_items SET label=?,local_start=?,local_end=?,weekdays=?,timezone=?,policy=?,effective_from=? WHERE id=?',
                    (draft['label'],draft['local_start'],draft['local_end'],json.dumps(draft['weekdays']),draft['timezone'],draft['policy'],time.time(),draft['edit_id']))
                self.db.execute("DELETE FROM routine_occurrences WHERE schedule_item_id=? AND planned_at>? AND status='planned'",(draft['edit_id'],time.time()))
            else:
                self.db.execute('''INSERT INTO schedule_items(label,local_start,local_end,weekdays,timezone,policy,effective_from)
                VALUES(?,?,?,?,?,?,?)''', (draft['label'],draft['local_start'],draft['local_end'],json.dumps(draft['weekdays']),
                                          draft['timezone'],draft['policy'],time.time()))
        state.pop('draft', None)
        self.save_state(state)
        return 'Saved routine. ' + self.next_question(state)

    def remove(self, routine_id):
        with self.db:
            changed = self.db.execute('UPDATE schedule_items SET enabled=0 WHERE id=? AND enabled=1', (routine_id,)).rowcount
            if changed:
                alarms = self.db.execute('SELECT alarm_id,COALESCE(alarm_due,planned_at) FROM routine_occurrences WHERE schedule_item_id=?', (routine_id,)).fetchall()
                self.db.executemany('DELETE FROM alarms WHERE id=? AND due_at=?', ((r[0],r[1]) for r in alarms if r[0]))
                self.db.execute("UPDATE routine_occurrences SET status='unknown' WHERE schedule_item_id=? AND status IN ('planned','reminded')",(routine_id,))
        return f'Removed routine {routine_id}; history is retained.' if changed else 'No enabled routine has that ID.'

    def next_question(self, state):
        labels = state.get('guided', [])
        if not labels:
            return 'You can list your routine to review it.'
        return f"What time for {labels[0]}? Include AM or PM and daily, weekdays, or weekends. Say skip. Reminders are silent unless you say remind me; waking uses an alarm."

    def dialog(self, utterance):
        text = utterance.casefold().strip(' .!?')
        state = self.state()
        snooze = re.fullmatch(r'snooze occurrence (\d+)(?: for (\d+) minutes?)?',text)
        if snooze:
            row = self.db.execute("SELECT o.* FROM routine_occurrences o JOIN schedule_items s ON s.id=o.schedule_item_id WHERE o.id=? AND s.enabled=1 AND s.policy='wake' AND o.status='reminded'",(int(snooze[1]),)).fetchone()
            minutes = int(snooze[2] or 10)
            if row is None: return 'No active wake occurrence has that ID.'
            if not 1 <= minutes <= 120: return 'Choose one to 120 minutes.'
            due = time.time()+minutes*60
            with self.db:
                self.db.execute('DELETE FROM alarms WHERE id=? AND due_at=?',(row['alarm_id'],row['alarm_due'] or row['planned_at']))
                alarm = self.db.execute('INSERT INTO alarms(label,due_at,created_at) VALUES(?,?,?)',('snoozed wake routine',due,time.time()))
                self.db.execute('UPDATE routine_occurrences SET alarm_id=?,alarm_due=? WHERE id=?',(alarm.lastrowid,due,row['id']))
            return f'Snoozed wake alert for {minutes} minutes.'
        editing = re.fullmatch(r'change routine (\d+) to (.+)',text)
        if editing:
            item = self.db.execute('SELECT * FROM schedule_items WHERE id=? AND enabled=1',(int(editing[1]),)).fetchone()
            clock = _alarm_clock(editing[2])
            if item is None: return 'No enabled routine has that ID.'
            if clock is None: return 'Include a clear new time with AM or PM.'
            state['draft'] = {key:item[key] for key in ('label','local_start','local_end','weekdays','timezone','policy')}
            state['draft'].update(local_start=clock,weekdays=json.loads(item['weekdays']),edit_id=item['id'])
            self.save_state(state)
            return 'Proposed change: '+self.summary(state['draft'])+'. Say confirm routine to save.'
        if text in {'set up my routine', 'setup my routine', 'plan my day', 'set up my timetable'}:
            state = {'guided': ['waking up', 'brushing', 'breakfast', 'lunch', 'dinner', 'work or study', 'bedtime']}
            self.save_state(state)
            return self.next_question(state)
        if text in {'cancel routine setup', 'cancel timetable setup'}:
            self.save_state({})
            return 'Routine setup cancelled. Already confirmed routines are retained.'
        if text in {'confirm routine', 'confirm', 'yes'} and state.get('draft'):
            result = self.confirm()
            if result.startswith('Saved') and state.get('guided'):
                new = self.state(); new['guided'] = state['guided'][1:]; self.save_state(new)
                return 'Saved routine. ' + self.next_question(new)
            return result
        if (text in {
                'list my routine', 'list routines', 'show my timetable', 'my daily schedule',
                'show me my schedule', 'show my schedule', 'list my schedule', 'list my routines',
                'what is my schedule', "what's my schedule", 'check my schedule',
            } or re.fullmatch(r'(?:show|list|check) (?:me )?(?:my )?(?:daily )?(?:schedule|routine|timetable)', text)):
            return self.listing()
        match = re.fullmatch(r'(?:delete|remove) routine (\d+)', text)
        if match:
            return self.remove(int(match[1]))
        if text == 'skip' and state.get('guided'):
            state.pop('draft', None); state['guided'] = state['guided'][1:]; self.save_state(state)
            return self.next_question(state)
        explicit = re.match(r'(?:add|create|set|change) (?:a )?routine (.+?) at (.+)', text)
        if explicit or (state.get('guided') and _alarm_clock(text)):
            label = explicit[1] if explicit else state['guided'][0]
            clock = _alarm_clock(text)
            if clock is None:
                return 'Please include a clear time with AM or PM. Nothing saved.'
            end = None
            if ' to ' in text:
                end = _alarm_clock(text.split(' to ',1)[1])
                if end is None:
                    return 'Please include AM or PM for the end time too.'
            days = 'weekdays' if 'weekdays' in text else 'weekends' if 'weekends' in text else 'daily' if 'daily' in text or 'every day' in text else None
            if not days:
                return 'Repeat the routine with daily, weekdays, or weekends.'
            policy = 'wake' if label in {'wake', 'waking up', 'wake up'} else 'remind' if 'remind me' in text else 'silent'
            return self.propose(label,clock,days,policy,end)
        if text in {'routine history', 'show routine history'}:
            rows = self.db.execute('SELECT o.id,s.label,o.local_date,o.status,o.reported_time FROM routine_occurrences o JOIN schedule_items s ON s.id=o.schedule_item_id ORDER BY o.planned_at DESC LIMIT 10').fetchall()
            return '; '.join(f"{r['id']}: {r['label']} {r['local_date']}, {r['status']}, reported time {r['reported_time'] or 'unknown'}" for r in rows) or 'No routine history yet.'
        if state.get('pending_occurrence') and text in {'yes','done','i am up','skipped','skip this'}:
            row = self.db.execute("SELECT id FROM routine_occurrences WHERE id=? AND status='reminded' AND prompted_at>?",(state['pending_occurrence'],time.time()-1800)).fetchone()
            if row:
                text = f"occurrence {row['id']} {'skipped' if text in {'skipped','skip this'} else 'done'}"
        report = re.fullmatch(r'(?:routine |occurrence )(\d+) (done|skipped)(?: at (.+))?', text)
        if report:
            reported = _alarm_clock(report[3]) if report[3] else None
            if report[3] and not reported:
                return 'Please include AM or PM for the reported time.'
            with self.db:
                row = self.db.execute('SELECT * FROM routine_occurrences WHERE id=?',(int(report[1]),)).fetchone()
                if row and row['alarm_id']:
                    self.db.execute('DELETE FROM alarms WHERE id=? AND due_at=?',(row['alarm_id'],row['alarm_due'] or row['planned_at']))
                changed = self.db.execute('UPDATE routine_occurrences SET status=?,reported_at=?,reported_time=? WHERE id=?',
                    ('confirmed' if report[2]=='done' else 'skipped',time.time(),reported,int(report[1]))).rowcount
            return 'Recorded your report.' if changed else 'No occurrence has that ID.'
        return None

    def tick(self, now=None, available=True, dnd=False):
        now = time.time() if now is None else now
        messages = []
        last_prompt = self.db.execute('SELECT last_prompt FROM supervisor_state WHERE id=1').fetchone()[0]
        with self.db:
            for item in self.db.execute('SELECT * FROM schedule_items WHERE enabled=1').fetchall():
                local = datetime.fromtimestamp(now,ZoneInfo(item['timezone']))
                for offset in (1,0):
                    date = local.date()-timedelta(days=offset)
                    if date.weekday() not in json.loads(item['weekdays']):
                        continue
                    planned = datetime.combine(date,datetime.strptime(item['local_start'],'%H:%M').time(),local.tzinfo)
                    if planned.timestamp() < item['effective_from']:
                        continue
                    end = None
                    if item['local_end']:
                        end = datetime.combine(date,datetime.strptime(item['local_end'],'%H:%M').time(),local.tzinfo)
                        if end <= planned: end += timedelta(days=1)
                    self.db.execute('INSERT OR IGNORE INTO routine_occurrences(schedule_item_id,local_date,planned_at,end_at) VALUES(?,?,?,?)',
                        (item['id'],date.isoformat(),planned.timestamp(),end.timestamp() if end else None))
                rows = self.db.execute("SELECT * FROM routine_occurrences WHERE schedule_item_id=? AND status IN ('planned','reminded') AND planned_at<=?",(item['id'],now)).fetchall()
                for row in rows:
                    age = now-row['planned_at']
                    if age > 1800 and row['status']=='planned':
                        self.db.execute("UPDATE routine_occurrences SET status='unknown' WHERE id=?",(row['id'],)); continue
                    if item['policy']=='wake' and row['alarm_id'] is None:
                        alarm = self.db.execute('INSERT INTO alarms(label,due_at,created_at) VALUES(?,?,?)',(item['label'],row['planned_at'],now))
                        self.db.execute("UPDATE routine_occurrences SET alarm_id=?,alarm_due=?,status='reminded' WHERE id=?",(alarm.lastrowid,row['planned_at'],row['id']))
                    can_prompt = available and not dnd and 6 <= local.hour < 22 and now-last_prompt >= 120 and len(messages)<3
                    due_check = item['policy']=='wake' and age >= item['grace_minutes']*60 and row['checkin_at'] is None
                    due_remind = item['policy']=='remind' and row['prompted_at'] is None
                    if can_prompt and (due_check or due_remind) and age <= 1800:
                        messages.append(f"Routine occurrence {row['id']}: {item['label']}. Say occurrence {row['id']} done or skipped; you can include the actual time.")
                        self.db.execute("UPDATE routine_occurrences SET prompted_at=?,checkin_at=?,status='reminded' WHERE id=?",(now,now,row['id']))
                        state = self.state()
                        state['pending_occurrence'] = row['id'] if len(messages)==1 else None
                        self.save_state(state)
                    elif age > 1800:
                        self.db.execute("UPDATE routine_occurrences SET status='unknown' WHERE id=?",(row['id'],))
            if messages:
                self.db.execute('UPDATE supervisor_state SET last_prompt=? WHERE id=1',(now,))
        return messages
