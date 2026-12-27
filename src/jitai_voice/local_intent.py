"""Fast, reliable handling of common spoken organizer commands."""

from __future__ import annotations

import re
import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class LocalIntent:
    tool: str | None = None
    arguments: dict | None = None
    reply: str | None = None


NUMBERS = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60,
}
NUMBER = r"\d+|" + "|".join(sorted(NUMBERS, key=len, reverse=True))
ALARM = r"\b(?:alarms?|alarams?|al[ -]?arams?|a[ -]?la[ -]?rams?)\b"


def _number(value: str) -> int:
    return int(value) if value.isdigit() else NUMBERS[value]


def is_alarm_dismissal(text: str) -> bool:
    """Called only while an alarm is ringing; tolerate a mangled wake phrase."""
    text = text.replace("\u2019", "'")
    if re.search(r"\b(?:don't|do not|never)\b.{0,20}\b(?:stop|dismiss|silence|cancel|turn off|shut off)\b", text, re.I):
        return False
    if re.search(r"\b(?:timer|task)\b", text, re.I) and not re.search(ALARM, text, re.I):
        return False
    return bool(re.search(r"\b(?:stop|dismiss|silence|cancel|turn off|shut off)\b", text, re.I))


def _alarm_clock(text: str) -> str | None:
    if re.search(r"\b\d{1,2}\s*[-–]\s*\d{1,2}\s*[ap]", text):
        return None
    clock = re.search(r"\b(1[0-2]|0?[1-9])\s*[:.]\s*([0-5]\d)\s*([ap])\s*\.?m\.?\b", text)
    if not clock:
        clock = re.search(r"\b(1[0-2]|0?[1-9])\s+([0-5]\d)\s*([ap])\s*\.?m\.?\b", text)
    if clock:
        hour = int(clock[1]) % 12 + (12 if clock[3] == "p" else 0)
        return f"{hour:02d}:{int(clock[2]):02d}"
    clock = re.search(r"\b(1[0-2]|0?[1-9])\s*([ap])\s*\.?m\.?\b", text)
    if clock:
        hour = int(clock[1]) % 12 + (12 if clock[2] == "p" else 0)
        return f"{hour:02d}:00"
    meridiem = ("a" if re.search(r"\b(?:morning|a\.?m\.?)\b", text) else
                "p" if re.search(r"\b(?:afternoon|evening|night|p\.?m\.?)\b", text) else None)
    if meridiem:
        spoken = re.search(rf"\b({NUMBER})\s+(?:o'clock\s+|oh\s+)(?:({NUMBER}))\s*(?:minutes?)?", text)
        if spoken and 1 <= _number(spoken[1]) <= 12 and 0 <= _number(spoken[2]) < 60:
            hour = _number(spoken[1]) % 12 + (12 if meridiem == "p" else 0)
            return f"{hour:02d}:{_number(spoken[2]):02d}"
        hours = "|".join(list(NUMBERS)[1:13])
        minutes = "|".join(word for word, value in NUMBERS.items() if 0 < value < 60)
        words = re.search(rf"\b({hours})(?:[ -]+({minutes}))?\b", text)
        if words:
            hour = _number(words[1]) % 12 + (12 if meridiem == "p" else 0)
            minute = _number(words[2]) if words[2] else 0
            return f"{hour:02d}:{minute:02d}"
    return None


def _alarm_day(text: str) -> str | None:
    if "tomorrow" in text:
        return "tomorrow"
    month = next((match for match in re.finditer(
        r"\b([a-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", text)
        if match[1] in {name.casefold() for name in (*calendar.month_name, *calendar.month_abbr) if name}), None)
    month_number = next((index for index in range(1, 13)
                         if month and month[1] in {calendar.month_name[index].casefold(),
                                                   calendar.month_abbr[index].casefold()}), None)
    if month_number is not None:
        now = datetime.now().astimezone().date()
        try:
            year = int(month[3]) if month[3] else now.year
            mentioned = datetime(year, month_number, int(month[2])).date()
        except ValueError:
            return None
        if mentioned == now:
            return "today"
        if mentioned == now + timedelta(days=1):
            return "tomorrow"
        return None
    return "today"


def local_intent(utterance: str) -> LocalIntent | None:
    utterance = re.sub(r"\btask(?=\d)", "task ", utterance, flags=re.I)
    text = utterance.casefold().replace("’", "'")
    text = re.sub(r"\b(?:alram|al[ -]?aram|a[ -]?la[ -]?ram)\b", "alarm", text)
    snooze = re.fullmatch(r'(?:please )?snooze task (\d+)(?: for (\d+) minutes?)?[.!?]*',text)
    if snooze:
        return LocalIntent('snooze_task',{'task_id':int(snooze[1]),'minutes':int(snooze[2] or 30)})
    if re.search(r"\b(?:don't|do not|never|didn't|did not)\b.{0,18}\b(?:delete|remove|create|add|set|cancel|complete|stop|dismiss|silence)\b", text):
        return LocalIntent(reply="Okay, I won't change anything.")

    if re.search(r"\b(?:task|tasks|alarm)\b", text) and re.search(r"\b\d{1,2}\s*[-–]\s*\d{1,2}\s*[ap]", text):
        return LocalIntent(reply="That time is ambiguous. Please repeat the request with an exact time, such as two oh five PM, or 2:05 PM. Nothing has been changed.")

    if re.search(r"^(?:please\s+|(?:can|could|would)\s+you\s+)?(?:set|start|create)\b.{0,24}\btimer\b", text):
        pieces = re.findall(rf"\b({NUMBER})\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\b", text)
        if not pieces:
            return LocalIntent(reply=("Timers need a duration, like ten seconds. "
                                      "For a clock time, ask me to set an alarm."
                                      if _alarm_clock(text) else
                                      "How long should I set the timer for?"))
        scale = {"s": 1, "m": 60, "h": 3600}
        duration = sum(_number(value) * scale[unit[0]] for value, unit in pieces)
        label = re.search(r"\b(?:called|named|labelled)\s+(.+?)[.!?]?$", utterance, re.I)
        return LocalIntent("set_timer", {"duration_seconds": duration,
                                          "label": label[1].strip() if label else "timer"})
    if re.search(r"\b(?:cancel|delete|stop)\b.{0,20}\btimer\b", text):
        return LocalIntent("delete_timer", {})
    if re.search(r"\b(?:timers?|countdowns?)\b", text) or re.search(r"\b(?:time left|time remaining)\b", text):
        if (re.search(r"\b(?:list|show|my|active|remaining|left|have|running)\b", text)
                or re.fullmatch(r"(?:the\s+)?timers?[.!?]*", text.strip())):
            return LocalIntent("get_all_timers", {})

    if re.search(ALARM, text) or re.search(r"^(?:please\s+)?wake me\b", text):
        if (re.search(r"^(?:please\s+|(?:can|could|would)\s+you\s+)?"
                      r"(?:set|create|add|schedule)\b.{0,25}" + ALARM, text)
                or re.search(r"^(?:2nd|second)\s+alarm\b", text)
                or re.search(r"^(?:please\s+)?wake me\b", text)):
            clock = _alarm_clock(text)
            day = _alarm_day(text)
            if clock is None:
                return LocalIntent(reply="What time should I set the alarm for? Please include AM or PM.")
            if day is None:
                return LocalIntent(reply="Alarms currently support today or tomorrow. Which day do you mean?")
            label = re.search(r"\b(?:called|named|labelled)\s+(.+?)[.!?]?$", utterance, re.I)
            return LocalIntent("set_alarm", {"time_hhmm": clock, "day": day,
                                            "label": label[1].strip() if label else "alarm"})
        if re.search(r"\b(?:cancel|delete|dismiss|remove)\b", text):
            number = re.search(r"\b(?:alarm\s+)?(\d+)\b", text)
            return LocalIntent("delete_alarm", {"alarm_id": int(number[1])} if number else {})
        if re.search(r"\b(?:list|show|have|active|ringing|ring|check|when|where|why|set|my|any|there)\b", text):
            return LocalIntent("get_all_alarms", {})

    if re.search(r"\b(?:cancel|delete|remove|clear)\s+(?:all\s+(?:of\s+)?)?(?:the\s+|my\s+)?tasks\b", text) and re.search(r"\ball\b", text):
        return LocalIntent("delete_tasks", {"all_tasks": True})
    multiple = re.search(r"\b(?:delete|remove|cancel|complete|finish)\s+tasks?\s+(\d+(?:\s*(?:,\s*(?:and\s+)?|and\s+)(?:task\s*)?\d+)+)", text)
    if multiple:
        ids = list(dict.fromkeys(int(value) for value in re.findall(r"\d+", multiple[1])))
        if len(ids) > 1:
            return LocalIntent("delete_tasks", {"task_ids": ids})
    deletion = re.search(r"\b(?:delete|remove|cancel|complete|finish)\s+(?:(?:this|that|the|my)\s+)?task\s*(?:number\s*)?(\d+)?", text)
    if deletion:
        if deletion[1]:
            return LocalIntent("delete_task", {"task_id": int(deletion[1])})
        tail = text[deletion.end():].strip(" .!?,")
        if re.match(r"(?:i have|i've|i had) (?:finished|completed) it\b|(?:i )?(?:finished|completed) it\b", tail):
            tail = "this task"
        reference = "this task" if not tail or re.fullmatch(r"from (?:my |the )?(?:task )?list", tail) else tail
        return LocalIntent("delete_task", {"description": reference})
    reminder = re.search(r"\b(?:set|add|change|move|reschedule|remind)\b.{0,35}"
                         r"\b(?:reminder\s+(?:for\s+)?|about\s+)?task\s+(\d+)\b", text)
    if reminder:
        clock = _alarm_clock(text)
        day = _alarm_day(text)
        if clock is None:
            return LocalIntent(reply="What time should I remind you about that task? Include AM or PM.")
        if day is None:
            return LocalIntent(reply="Timed task reminders currently support today or tomorrow. Which day do you mean?")
        return LocalIntent("set_task_reminder", {"task_id": int(reminder[1]),
                                                 "time_hhmm": clock, "day": day})
    task = re.search(r"\b(?:create|created|add|make|set)\s+(?:(?:a|an|new)\s+)*tasks?\b\s*(?:(?:to|for)\s+)?(.+)", utterance, re.I)
    if task:
        description = task[1].strip(" .!?")
        clock = _alarm_clock(description.casefold())
        if clock is None and re.search(r"\d\s*[:.]\s*\d|\b\d{1,2}\s*[ap]\.?m\b|\bat\s+\d", description, re.I):
            return LocalIntent(reply="Please repeat the task with a valid time including AM or PM. Nothing has been created.")
        day = _alarm_day(description.casefold()) if clock else "today"
        if clock and day is None:
            return LocalIntent(reply="Timed task reminders currently support today or tomorrow. Which day do you mean?")
        arguments = {"description": description}
        if clock:
            arguments.update({"remind_time_hhmm": clock, "day": day})
        return LocalIntent("create_task", arguments)
    done = re.search(r"^(?:i\s+)?(?:finished|completed|done with)\s+(.+)", utterance, re.I)
    if not done and re.search(r"\b(?:i(?:'ve| have) finished|i(?:'ve| have) completed)\b", text):
        tail = re.sub(r".*?\b(?:i(?:'ve| have) finished|i(?:'ve| have) completed)\b", "", text).strip(" .!?,")
        return LocalIntent("delete_task", {"task_id": int(tail) if tail.isdigit() else None,
                                             "description": tail if tail and not tail.isdigit() else "this task"})
    if done:
        description = re.sub(r"^(?:my\s+)?task\s+", "", done[1], flags=re.I).strip(" .!?")
        number = re.fullmatch(r"(?:number\s+)?(\d+)", description, re.I)
        return LocalIntent("delete_task", {"task_id": int(number[1])} if number else
                           {"description": description})
    if re.search(r"\b(?:tasks?|to[ -]?dos?)\b", text):
        if re.search(r"\b(?:list|show|tell|what|all|my|have|active)\b", text):
            return LocalIntent("list_task", {})
    return None


def needs_organizer_tool(utterance: str) -> bool:
    utterance = re.sub(r"\btask(?=\d)", "task ", utterance, flags=re.I)
    text = re.sub(r"\b(?:alram|alaram|al aram)\b", "alarm", utterance.casefold())
    return bool(re.search(r"\b(?:task|timer|alarm|to[ -]?do)\b", text) and
                re.search(r"\b(?:set|create|add|start|cancel|delete|dismiss|remove|"
                          r"update|change|complete|finished|list|show)\b", text))
