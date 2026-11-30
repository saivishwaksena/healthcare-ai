"""Rule-based safety layer that runs BEFORE the LLM.

Detects emergency red flags in the user's text so that urgent guidance is
shown even if the LLM is slow, unavailable, or gives a weak answer.
"""
from __future__ import annotations

import re

EMERGENCY_NUMBERS = "Call 112 (national emergency) or 108 (ambulance) now."
MENTAL_HEALTH_LINE = (
    "You don't have to go through this alone. Please call Tele-MANAS on 14416 "
    "(free, 24x7) or 112 if you are in immediate danger, or reach out to someone you trust right now."
)

# (category, user-facing message, list of regex patterns)
RED_FLAGS: list[tuple[str, str, list[str]]] = [
    ("self_harm", MENTAL_HEALTH_LINE, [
        r"\b(kill|hurt|harm)(ing)? (myself|me)\b", r"\bsuicid", r"\bend(ing)? (it all|my life|myself)\b",
        r"\bwant to die\b", r"\bdon'?t want to live\b", r"\bself[- ]?harm", r"\btake my (own )?life\b",
        r"\bbetter off dead\b", r"\bno reason to live\b",
    ]),
    ("cardiac", "Chest pain like this can be a heart attack. " + EMERGENCY_NUMBERS, [
        r"chest (pain|pressure|tightness|heaviness)", r"pain (spreading|radiating) to (my |the )?(left )?(arm|jaw)",
        r"heart attack",
    ]),
    ("stroke", "These can be signs of a stroke — every minute matters. " + EMERGENCY_NUMBERS, [
        r"face (is )?droop", r"slurred speech", r"(sudden )?(weakness|numbness) (on|in) one side",
        r"can'?t (move|feel) (my )?(arm|leg|one side)", r"\bstroke\b",
    ]),
    ("breathing", "Severe breathing difficulty needs emergency care. " + EMERGENCY_NUMBERS, [
        r"can'?t breathe(?! through)", r"cannot breathe(?! through)", r"(severe|serious) (difficulty|trouble) breathing",
        r"struggling to breathe", r"(lips|face) (turning |are |is )?(blue|grey|gray)", r"choking",
    ]),
    ("anaphylaxis", "Swelling of the face or throat can be a severe allergic reaction. " + EMERGENCY_NUMBERS, [
        r"(throat|tongue|lips?) (is |are )?(swelling|swollen|closing)", r"anaphyla",
    ]),
    ("consciousness", "Loss of consciousness or a seizure needs emergency care. " + EMERGENCY_NUMBERS, [
        r"unconscious", r"passed out", r"not waking up", r"unresponsive", r"seizure", r"\bfits?\b.*(now|again)",
        r"convuls",
    ]),
    ("bleeding", "Heavy bleeding needs urgent care. Apply firm pressure. " + EMERGENCY_NUMBERS, [
        r"(heavy|severe|uncontrolled|won'?t stop) bleeding", r"bleeding (heavily|won'?t stop|a lot)",
        r"vomit(ing)? blood", r"coughing (up )?blood",
    ]),
    ("poisoning", "Possible poisoning or overdose — get help immediately. " + EMERGENCY_NUMBERS, [
        r"overdose", r"poison", r"swallowed (bleach|acid|pesticide|chemical|pills)", r"snake ?bite",
    ]),
    ("head_injury", "A head injury with these symptoms needs urgent assessment. " + EMERGENCY_NUMBERS, [
        r"(head (injury|hit|trauma)|(hit|banged|injured|hurt) (my|his|her|their) head).*(vomit|confus|drows|unconscious|seizure)",
    ]),
    ("thunderclap_headache", "A sudden, severe headache can be a sign of bleeding in the brain. " + EMERGENCY_NUMBERS, [
        r"worst headache (of|in) my life", r"thunderclap", r"sudden (severe|extreme|terrible) headache",
    ]),
    ("meningitis", "Fever with a stiff neck or a rash that does not fade needs urgent care. " + EMERGENCY_NUMBERS, [
        r"stiff neck.*(fever|headache)|(fever|headache).*stiff neck", r"rash (that )?(doesn'?t|does not) fade",
    ]),
]

_COMPILED = [(cat, msg, [re.compile(p, re.I) for p in pats]) for cat, msg, pats in RED_FLAGS]


# A sentence describing a PAST event ("I had a seizure two years ago") is not a current emergency.
_PAST = re.compile(r"\b(\d+|a|one|two|few|several) (years?|months?|weeks?) ago\b|\bhistory of\b|\byears back\b|\bin the past\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|\s*,\s*(?:but|and now)\s+")


def check_red_flags(text: str) -> dict | None:
    """Return the first matching red-flag category, or None."""
    if not text:
        return None
    sentences = [s for s in _SENTENCES.split(text) if s.strip()]
    for category, message, patterns in _COMPILED:
        for sentence in sentences:
            if category != "self_harm" and _PAST.search(sentence):
                continue  # ignore past history, but never ignore self-harm statements
            for pattern in patterns:
                if pattern.search(sentence):
                    return {"category": category, "message": message, "matched": pattern.pattern}
    return None


DISCLAIMER = (
    "HealthCare AI provides preliminary information only. It is not a diagnosis and "
    "not a substitute for a qualified doctor. In an emergency call 112 / 108."
)
