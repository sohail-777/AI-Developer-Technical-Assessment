"""Deterministic keyword classifier.

Used when no LLM is configured, and as the fallback when the LLM call fails, so
a complaint is never lost. Also extracts equipment tags.
"""
import re
from typing import Optional

from .schemas import Category, Classification, Priority

# pattern -> weight. A weight of 3 marks a term that is almost unambiguous.
CATEGORY_KEYWORDS: dict[Category, dict[str, int]] = {
    Category.ELECTRICAL: {
        r"breaker": 3, r"short[\s-]?circuit\w*": 3, r"fuse[sd]?": 3, r"wir(e|es|ing)": 2,
        r"cables?": 2, r"voltage": 2, r"spark\w*": 3, r"insulation": 2, r"electric\w*": 3,
        r"power (supply|loss|failure|cut)": 2, r"over[\s-]?current": 3, r"trip(s|ped|ping)?": 1,
        r"burning smell": 2, r"contactor": 3, r"earth(ing)? fault": 3, r"panel": 1,
    },
    Category.MECHANICAL: {
        r"bearings?": 3, r"vibrat\w*": 2, r"(grinding|rattl\w*|knocking|squeal\w*)": 2,
        r"noise|noisy": 1, r"belts?": 2, r"gear(s|box)?": 3, r"leak\w*": 2, r"seals?": 2,
        r"shaft": 3, r"coupling": 3, r"jam(s|med|ming)?": 2, r"crack\w*": 2,
        r"lubricat\w*": 2, r"misalign\w*": 3, r"impeller": 3, r"valve": 1,
    },
    Category.SENSOR: {
        r"sensors?": 4, r"transmitter": 4, r"thermocouple": 4, r"encoder": 4,
        r"proximity (switch|probe)": 4, r"calibrat\w*": 3, r"readings?": 2, r"gauge": 2,
        r"signal": 1, r"(showing|shows|displays?) (zero|wrong|incorrect|erratic)": 2,
    },
}

HIGH_PRIORITY = [
    r"stopped", r"not running", r"shut ?down", r"(line|plant|production) is (down|halted|stopped)",
    r"(won'?t|will not|does not|doesn'?t|not) start(ing)?", r"urgent\w*", r"immediately",
    r"overheat\w*", r"production (halt|stoppage|stopped)",
]
LOW_PRIORITY = [
    r"minor", r"slight(ly)?", r"cosmetic", r"occasional(ly)?", r"when convenient",
    r"next (scheduled )?(service|shutdown)", r"not urgent", r"paint",
]

_EQUIPMENT = r"(?:pump|motor|conveyor|compressor|machine|press|boiler|fan|line|mixer|valve|sensor)"
_TAG = r"[A-Za-z]{1,5}-\d{1,4}"
_TAG_AFTER_NAME = re.compile(rf"\b{_EQUIPMENT}\s+({_TAG})\b", re.IGNORECASE)
_NAMED = re.compile(rf"\b({_EQUIPMENT})\s*(?:no\.?\s*|number\s*|#\s*)?(\d{{1,4}})\b", re.IGNORECASE)
_BARE_TAG = re.compile(rf"\b({_TAG})\b")
# Look like tags but are not machines.
_NOT_EQUIPMENT = re.compile(r"(?:error|code|alarm|fault)\s*$", re.IGNORECASE)
_NOT_PREFIX = ("COVID-", "ISO-")


def _matches(pattern: str, text: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE) is not None


def extract_equipment_id(text: str) -> Optional[str]:
    """Most specific evidence first: "pump P-5", then "motor 4", then a lone tag."""
    if tag := _TAG_AFTER_NAME.search(text):
        return tag.group(1).upper()
    if named := _NAMED.search(text):
        return f"{named.group(1)}-{named.group(2)}".upper()
    for tag in _BARE_TAG.finditer(text):
        value = tag.group(1).upper()
        if not value.startswith(_NOT_PREFIX) and not _NOT_EQUIPMENT.search(text[: tag.start()]):
            return value
    return None


def classify(complaint: str) -> Classification:
    scores = {
        category: sum(w for p, w in words.items() if _matches(p, complaint))
        for category, words in CATEGORY_KEYWORDS.items()
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (category, top), (_, second) = ranked[0], ranked[1]
    if top == 0 or top == second:  # no evidence, or evidence points two ways
        category, confidence = Category.UNKNOWN, 0.3
    else:
        confidence = round(min(0.9, 0.5 + 0.1 * (top - second)), 2)

    # "not urgent" must win over the bare word "urgent".
    low = any(_matches(p, complaint) for p in LOW_PRIORITY)
    urgent_text = re.sub(r"\bnot urgent\b", "", complaint, flags=re.IGNORECASE)
    if any(_matches(p, urgent_text) for p in HIGH_PRIORITY):
        priority = Priority.HIGH
    elif low:
        priority = Priority.LOW
    else:
        priority = Priority.MEDIUM

    return Classification(
        category=category,
        priority=priority,
        equipment_id=extract_equipment_id(complaint),
        summary=" ".join(complaint.split())[:200],
        reasoning=f"Keyword scores: " + ", ".join(f"{c.value}={s}" for c, s in scores.items()),
        confidence=confidence,
    )
