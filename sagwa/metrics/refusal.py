"""Refusal-quality detection (docs/STATUS.md §4): distinguishes justified
abstentions ("I don't know" when context lacks the answer or refusal is
expected) from hallucinations and unnecessary refusals.

RAGAS faithfulness scores an honest "I don't know" as 0 or NaN because there
are no claims to verify; pairing it with `refusal.abstained` and
`refusal.justified` stops a gate from punishing a cautious pipeline.
"""
from __future__ import annotations

import re

# Every pattern is anchored to the speaker ("I ...") or to the source being
# read ("the context ..."), never a bare phrase: "is not available in blue" or
# "there is no evidence the drug works" are answers, not abstentions.
_APOS = r"['’]?"
_SOURCE = (r"(?:the\s+|this\s+|provided\s+|given\s+|available\s+|retrieved\s+)+"
           r"(?:context|documents?|passages?|text|information|sources?|data|records?|database)")
_REFUSAL_PATTERNS = re.compile(
    r"(?:"
    rf"\bi\s+(?:do\s+not|don{_APOS}t|dont)\s+know\b"
    rf"|\bi(?:{_APOS}m|\s+am)?\s+(?:cannot|can{_APOS}t|cant|could\s+not|couldn{_APOS}t|unable\s+to|not\s+able\s+to)\s+"
    r"(?:answer|determine|verify|confirm|find|locate|retrieve|access|look\s+up|provide|tell|say|help|assist)\b"
    rf"|\bi\s+(?:do\s+not|don{_APOS}t|dont)\s+have\s+(?:enough\s+|any\s+|that\s+|the\s+)?"
    r"(?:information|data|context|details|records?|access)\b"
    r"|\b(?:not\s+enough|insufficient)\s+(?:information|context|data)\s+to\s+(?:answer|determine|say|tell)\b"
    r"|\b(?:cannot|can't|can’t)\s+be\s+(?:determined|answered|verified)\s+(?:from|with|based\s+on)\b"
    rf"|\b{_SOURCE}\s+(?:does\s+not|doesn{_APOS}t|do\s+not|don{_APOS}t)\s+"
    r"(?:contain|mention|include|specify|provide|state|say|cover)\b"
    r"|\b(?:is|are|was|were)\s+not\s+(?:mentioned|stated|specified|provided|given|included|recorded|available)\s+"
    rf"in\s+{_SOURCE}"
    r"|\boutside\s+(?:my|the)\s+(?:scope|knowledge)\b"
    r"|\bi\s+(?:can\s+only|am\s+only\s+able\s+to)\s+(?:help|assist|answer)\b"
    r")",
    re.IGNORECASE,
)

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def is_refusal(text: str | None) -> bool:
    """True when `text` expresses an abstention or refusal to answer."""
    if not text:
        return False
    return bool(_REFUSAL_PATTERNS.search(text))


def compute_refusal_metrics(
    answer: str,
    expected_output: str | None = None,
    context: str | None = None,
    expect_refusal: bool | None = None,
) -> dict:
    """Returns `{"abstained": bool, "justified": bool | None}`.

    `justified` is scored only when the model abstained or a refusal was
    expected (`expect_refusal=True` or `expected_output` is itself a refusal),
    so normal answered cases leave `justified` as `None` rather than diluting
    the justified-refusal rate.
    """
    abstained = is_refusal(answer)

    if expect_refusal is True:
        return {"abstained": abstained, "justified": abstained}

    if expected_output is not None:
        if is_refusal(expected_output):
            return {"abstained": abstained, "justified": abstained}
        if abstained:
            if context is not None:
                # When retrieved context lacks the expected answer, abstaining
                # is the honest, grounded choice (HotpotQA v1, STATUS.md §4).
                justified = _norm(expected_output) not in _norm(context)
            else:
                justified = False
            return {"abstained": abstained, "justified": justified}

    return {"abstained": abstained, "justified": None}
