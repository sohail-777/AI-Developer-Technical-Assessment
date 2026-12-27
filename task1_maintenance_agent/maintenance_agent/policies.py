"""Business guardrails applied AFTER classification, whoever classified.

Both policies only ever raise priority. A model must not be able to talk a
safety hazard down to "Low".
"""
import re

from .schemas import Classification, Priority

HAZARDS = [
    r"smok(e|ing)", r"fire", r"flames?", r"spark(s|ing|ed)?", r"burning smell", r"gas leak",
    r"explosion", r"(electric(al)? )?shock(ed)?", r"injur(y|ed|ies)", r"exposed (live )?wir(e|es|ing)",
    r"electrocut\w*", r"smell of (gas|burning)", r"gas smell", r"burnt smell", r"(is|are) burning",
]
# A negator counts only when it sits right before the hazard ("no smoke", "no sign of
# fire", "no smoke or sparks"). Anything looser would hide real hazards, and missing
# a hazard is far worse than one unnecessary escalation.
_NEGATION = re.compile(
    r"(?:\b(?:no|not|without)|n't)\s+(?:(?:any|visible)\s+)?(?:(?:signs?|smell|trace|evidence)\s+of\s+)?"
    r"(?:\w+\s+(?:or|nor)\s+)?$",
    re.IGNORECASE,
)

REPEAT_THRESHOLD = 2  # earlier tickets on the same equipment ...
REPEAT_WINDOW_DAYS = 30  # ... within this many days


def find_hazards(complaint: str) -> list[str]:
    found = []
    for pattern in HAZARDS:
        for match in re.finditer(rf"\b(?:{pattern})\b", complaint, re.IGNORECASE):
            if not _NEGATION.search(complaint[: match.start()]):
                found.append(match.group(0).lower())
                break
    return found


def apply(result: Classification, complaint: str, recent_tickets: int) -> tuple[Classification, list[str]]:
    applied = []
    hazards = find_hazards(complaint)
    if hazards:
        applied.append(f"safety_hazard: {', '.join(hazards)}")
    if recent_tickets >= REPEAT_THRESHOLD:
        applied.append(f"repeat_fault: {recent_tickets} tickets in {REPEAT_WINDOW_DAYS} days")
    if applied:
        result = result.model_copy(update={"priority": Priority.HIGH})
    return result, applied
