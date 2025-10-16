# python/utils.py
import re
from datetime import datetime, timezone

CRASH_KEYWORDS = [
    "crash", "crashed", "crashing", "force close", "force-closed",
    "stopped working", "stops", "stopped", "keeps closing", "freeze", "frozen", "not working",
    "app closed", "force close", "force-close"
]

def contains_crash_text(text: str) -> bool:
    if not text:
        return False
    text_low = text.lower()
    for kw in CRASH_KEYWORDS:
        if kw in text_low:
            return True
    return False
