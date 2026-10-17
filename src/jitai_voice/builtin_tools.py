"""Small Phase 1 tool to prove native function calling end to end."""

from __future__ import annotations

from datetime import datetime

from .tools import ToolRegistry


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


def build_registry() -> ToolRegistry:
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

    return registry
