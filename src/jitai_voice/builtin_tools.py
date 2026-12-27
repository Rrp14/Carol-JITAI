"""Local clock and Phase 2 organizer/search tools exposed to the LLM."""

from __future__ import annotations

from datetime import datetime

from .organizer import OrganizerStore
from .manager import AgentManager
from .routines import RoutineStore
from .profile import ProfileStore
from .tools import ToolRegistry
from .web_search import search_web


_SMALL = ("zero", "one", "two", "three", "four", "five", "six", "seven",
          "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
          "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty")
_ORDINALS = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth",
             9: "ninth", 12: "twelfth", 20: "twentieth", 30: "thirtieth"}


def number_words(value: int) -> str:
    if value < 20:
        return _SMALL[value]
    tens, ones = divmod(value, 10)
    return _TENS[tens] + (f"-{_SMALL[ones]}" if ones else "")


def spoken_time(now: datetime) -> str:
    hour = now.hour % 12 or 12
    minute = now.minute
    if now.hour == 0 and minute == 0:
        return "midnight"
    if now.hour == 12 and minute == 0:
        return "noon"
    hour_text = number_words(hour)
    if minute == 0:
        clock = f"{hour_text} o'clock"
    elif minute < 10:
        clock = f"{hour_text} oh {number_words(minute)}"
    else:
        clock = f"{hour_text} {number_words(minute)}"
    period = "in the morning" if now.hour < 12 else (
        "in the afternoon" if now.hour < 18 else "in the evening"
    )
    return f"{clock} {period}"


def spoken_date(now: datetime) -> str:
    day = now.day
    if day in _ORDINALS:
        ordinal = _ORDINALS[day]
    elif day < 20:
        ordinal = number_words(day) + "th"
    elif day % 10 in _ORDINALS:
        ordinal = _TENS[day // 10] + "-" + _ORDINALS[day % 10]
    else:
        ordinal = number_words(day) + "th"
    year = now.year
    year_text = (f"{number_words(year // 100)} {number_words(year % 100)}"
                 if 2000 <= year < 2100 and year % 100 else str(year))
    return f"{now:%A, %B} {ordinal}, {year_text}"


def build_registry(store: OrganizerStore | None = None,
                   profile: ProfileStore | None = None) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.register("get_local_time", "Get the current local date and time.", {
        "type": "object",
        "properties": {
            "format": {"type": "string", "enum": ["datetime", "date", "time",
                                               "spoken_time", "spoken_date", "spoken_datetime"]},
        },
        "required": [], "additionalProperties": False,
    })
    def get_local_time(format: str = "datetime") -> str:
        now = datetime.now().astimezone()
        hour = int(now.strftime("%I"))
        date_text = f"{now:%A, %B} {now.day}, {now.year}"
        time_text = f"{hour}:{now:%M %p %Z}"
        if format == "spoken_time":
            return spoken_time(now)
        if format == "spoken_date":
            return spoken_date(now)
        if format == "spoken_datetime":
            return f"{spoken_date(now)} at {spoken_time(now)}"
        if format == "date":
            return date_text
        if format == "time":
            return time_text
        return f"{date_text} at {time_text}"

    if store is None:
        return registry

    manager = AgentManager(store)

    @registry.register('snooze_task','Snooze a task reminder by ID; default thirty minutes.',{
        'type':'object','properties':{'task_id':{'type':'integer','minimum':1},'minutes':{'type':'integer','minimum':1,'maximum':1440}},
        'required':['task_id'],'additionalProperties':False})
    def snooze_task(task_id,minutes=30):
        return manager.snooze_task(task_id,minutes)
    registry.routines = RoutineStore(store)

    @registry.register('propose_routine', 'Propose a recurring routine for user confirmation; never saves immediately.', {
        'type':'object', 'properties': {
            'label':{'type':'string'}, 'local_start':{'type':'string'}, 'local_end':{'type':'string'},
            'weekdays':{'type':'string','enum':['daily','weekdays','weekends']},
            'policy':{'type':'string','enum':['silent','remind','wake']}},
        'required':['label','local_start','weekdays'], 'additionalProperties':False})
    def propose_routine(label,local_start,weekdays,policy='silent',local_end=None):
        return registry.routines.propose(label,local_start,weekdays,policy,local_end)

    @registry.register('list_routines','List confirmed recurring routines.',{'type':'object','properties':{},'additionalProperties':False})
    def list_routines():
        return registry.routines.listing()

    @registry.register("delete_tasks", "Delete explicitly requested task IDs, or all tasks when requested.", {
        "type": "object", "properties": {
            "task_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "maxItems": 100},
            "all_tasks": {"type": "boolean"}}, "additionalProperties": False})
    def delete_tasks(task_ids: list[int] | None = None, all_tasks: bool = False) -> str:
        return store.delete_tasks(task_ids, all_tasks)

    @registry.register("set_mode", "Set normal or Do Not Disturb mode.", {
        "type": "object", "properties": {"mode": {"type": "string", "enum": ["normal", "dnd"]}},
        "required": ["mode"], "additionalProperties": False})
    def set_mode(mode: str) -> str:
        result = manager.set_mode(mode)
        return result + (" " + manager.catch_up() if mode == "normal" else "")

    @registry.register("get_mode", "Read the current mode.", {"type": "object", "properties": {}, "additionalProperties": False})
    def get_mode() -> str:
        return "Current mode: " + manager.mode + "."

    @registry.register("get_backlog", "Read held reminders, marking this batch delivered.", {"type": "object", "properties": {}, "additionalProperties": False})
    def get_backlog() -> str:
        return manager.catch_up()

    def schema(properties: dict, required: list[str] | None = None) -> dict:
        return {"type": "object", "properties": properties,
                "required": required or [], "additionalProperties": False}

    text = {"type": "string", "minLength": 1, "maxLength": 300}
    identifier = {"type": "integer", "minimum": 1}
    clock = {"type": "string", "minLength": 4, "maxLength": 5,
             "description": "24-hour local time HH:MM, for example 07:30 or 19:30"}
    day = {"type": "string", "enum": ["today", "tomorrow"]}

    if profile is not None:
        @registry.register("get_user_profile", "Read the user's explicitly saved name, age, and work or studies.", schema({}))
        def get_user_profile() -> str:
            return profile.describe()

        @registry.register("update_user_profile", "Save profile fields only when the user states them explicitly.",
                           schema({"name": {"type": "string", "minLength": 1, "maxLength": 60},
                                   "age": {"type": "integer", "minimum": 1, "maximum": 120},
                                   "occupation": {"type": "string", "minLength": 1, "maxLength": 120}}))
        def update_user_profile(name: str | None = None, age: int | None = None,
                                occupation: str | None = None) -> str:
            return profile.set_fields(name=name, age=age, occupation=occupation)

        @registry.register("clear_user_profile", "Forget explicitly saved profile details when the user asks.",
                           schema({"field": {"type": "string", "enum": ["name", "age", "occupation", "all"]}}))
        def clear_user_profile(field: str = "all") -> str:
            return profile.clear(field)

    @registry.register("create_task", "Create a task. If an exact reminder time was given, include remind_time_hhmm and day; otherwise it is a checklist entry only. Duplicate tasks are rejected.",
                       schema({"description": text, "remind_time_hhmm": clock, "day": day}, ["description"]))
    def create_task(description: str, remind_time_hhmm: str | None = None,
                    day: str = "today") -> str:
        return store.create_task(description, remind_time_hhmm, day)

    @registry.register("list_task", "List tasks and their numeric IDs; use before ambiguous updates or deletion.",
                       schema({}))
    def list_task() -> str:
        return store.list_task()

    @registry.register("set_task_reminder", "Set or change a one-time reminder for an existing task by ID.",
                       schema({"task_id": identifier, "time_hhmm": clock, "day": day},
                              ["task_id", "time_hhmm"]))
    def set_task_reminder(task_id: int, time_hhmm: str, day: str = "today") -> str:
        return store.set_task_reminder(task_id, time_hhmm, day)

    @registry.register("update_task", "Update a task by ID or uniquely matching old description; ask if ambiguous.",
                       schema({"task_id": identifier, "description": text, "new_desc": text}, ["new_desc"]))
    def update_task(new_desc: str, task_id: int | None = None,
                    description: str | None = None) -> str:
        return store.update_task(new_desc, task_id, description)

    @registry.register("delete_task", "Mark a completed task done by ID or uniquely matching description.",
                       schema({"task_id": identifier, "description": text}))
    def delete_task(task_id: int | None = None, description: str | None = None) -> str:
        return store.delete_task(task_id, description)

    @registry.register("set_timer", "Start a timer. Convert the requested duration to seconds first.",
                       schema({"duration_seconds": {"type": "integer", "minimum": 1,
                                                    "maximum": 604800}, "label": text},
                              ["duration_seconds"]))
    def set_timer(duration_seconds: int, label: str = "timer") -> str:
        return store.set_timer(duration_seconds, label)

    @registry.register("get_all_timers", "List active timers with time remaining.", schema({}))
    def get_all_timers() -> str:
        return store.get_all_timers()

    @registry.register("delete_timer", "Cancel the most recently created active timer.", schema({}))
    def delete_timer() -> str:
        return store.delete_timer()

    @registry.register("set_alarm", "Set a local one-time alarm. Use HH:MM 24-hour time. A past time today needs clarification.",
                       schema({"time_hhmm": clock, "label": text, "day": day}, ["time_hhmm"]))
    def set_alarm(time_hhmm: str, label: str = "alarm", day: str = "today") -> str:
        return store.set_alarm(time_hhmm, label, day)

    @registry.register("get_all_alarms", "List alarms and their numeric IDs.", schema({}))
    def get_all_alarms() -> str:
        return store.get_all_alarms()

    @registry.register("update_alarm", "Change an alarm time or label. List alarms to resolve an unknown ID.",
                       schema({"alarm_id": identifier, "time_hhmm": clock,
                               "label": text, "day": day}))
    def update_alarm(alarm_id: int | None = None, time_hhmm: str | None = None,
                     label: str | None = None, day: str = "today") -> str:
        return store.update_alarm(alarm_id, time_hhmm, label, day)

    @registry.register("delete_alarm", "Dismiss an alarm by ID; if only one alarm exists, ID may be omitted.",
                       schema({"alarm_id": identifier}))
    def delete_alarm(alarm_id: int | None = None) -> str:
        return store.delete_alarm(alarm_id)

    @registry.register("get_time", "Get the current local time as natural speech.", schema({}))
    def get_time() -> str:
        return spoken_time(datetime.now().astimezone())

    @registry.register("get_date_day_month", "Get the current local day, date, and month as natural speech.",
                       schema({}))
    def get_date_day_month() -> str:
        return spoken_date(datetime.now().astimezone())

    @registry.register("search_web", "Search the live public web for current information. Summarize results and name a source without reading its URL aloud.",
                       schema({"query": {"type": "string", "minLength": 2, "maxLength": 200}}, ["query"]))
    async def search_web_tool(query: str) -> str:
        return await search_web(query)

    return registry
