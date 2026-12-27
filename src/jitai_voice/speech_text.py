"""Convert display text into wording the local voice pronounces clearly."""

from __future__ import annotations

import re
from datetime import datetime

from .builtin_tools import spoken_time


ACRONYMS = ("BSE", "NSE", "GOOG", "LLM", "STT", "TTS", "GPU", "CPU", "API", "AI")
CCY_NAMES = {
    "INR": "Indian rupees", "USD": "US dollars", "EUR": "euros",
    "GBP": "British pounds", "JPY": "Japanese yen", "CAD": "Canadian dollars",
    "AUD": "Australian dollars", "CHF": "Swiss francs",
}
TIME = re.compile(
    r"(?<!\d)(0?[1-9]|1[0-2])\s*[:.]\s*([0-5]\d)\s*([AaPp])\s*\.?\s*[Mm]\.?(?!\w)"
)
HOUR_TIME = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])\s*([AaPp])\s*\.?\s*[Mm]\.?(?!\w)")
MILITARY_TIME = re.compile(r"(?<![\d/:])([01]\d|2[0-3]):([0-5]\d)(?!\d)")


def speech_text(text: str) -> str:
    def replace_time(match: re.Match[str]) -> str:
        hour = int(match[1]) % 12 + (12 if match[3].casefold() == "p" else 0)
        minute = int(match[2])
        value = datetime.now().astimezone().replace(hour=hour, minute=minute)
        return spoken_time(value)

    result = TIME.sub(replace_time, text)
    result = HOUR_TIME.sub(
        lambda match: spoken_time(datetime.now().astimezone().replace(
            hour=int(match[1]) % 12 + (12 if match[2].casefold() == "p" else 0), minute=0)),
        result,
    )
    result = MILITARY_TIME.sub(
        lambda match: spoken_time(datetime.now().astimezone().replace(
            hour=int(match[1]), minute=int(match[2]))), result,
    )
    result = re.sub(r"\b(INR|USD|EUR|GBP|JPY|CAD|AUD|CHF)\s*/\s*(INR|USD|EUR|GBP|JPY|CAD|AUD|CHF)\b",
                    lambda match: f"{CCY_NAMES[match[1]]} to {CCY_NAMES[match[2]]}", result)
    for code, name in CCY_NAMES.items():
        result = re.sub(rf"\b{code}\b", name, result)
    result = re.sub(r"\bUTC\b", "Coordinated Universal Time", result)
    result = re.sub(r"\bIST\b", "India Standard Time", result)
    for acronym in ACRONYMS:
        result = re.sub(rf"\b{acronym}\b", " ".join(acronym), result)
    return result
