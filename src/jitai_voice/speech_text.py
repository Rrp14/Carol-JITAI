"""Convert display text into wording the local voice pronounces clearly."""

from __future__ import annotations

import re
from datetime import datetime

from .builtin_tools import spoken_time


ACRONYMS = ("BSE", "NSE", "GOOG", "LLM", "STT", "TTS", "GPU", "CPU", "API", "AI")
TIME = re.compile(
    r"(?<!\d)(0?[1-9]|1[0-2])\s*[:.]\s*([0-5]\d)\s*([AaPp])\s*\.?\s*[Mm]\.?(?!\w)"
)
HOUR_TIME = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])\s*([AaPp])\s*\.?\s*[Mm]\.?(?!\w)")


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
    for acronym in ACRONYMS:
        result = re.sub(rf"\b{acronym}\b", " ".join(acronym), result)
    return result
