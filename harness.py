from sklearn.metrics import cohen_kappa_score
from collections import defaultdict
from typing import Optional

# ── Label definitions ─────────────────────────────────────────────────────────

CORRECTNESS_COLLAPSE = {
    "Correct": "Correct",
    "Partially Correct": "Correct",
    "Incorrect": "Incorrect",
    "Refusal": "Refusal",
    "Irrelevant / Unhelpful": "Refusal",
}

FINAL_LABEL_VALUES  = {"Accurate", "Hallucination", "Incomplete"}
CORRECTNESS_VALUES  = {"Correct", "Incorrect", "Refusal"}
GROUNDEDNESS_VALUES = {"Grounded", "Misgrounded", "Ungrounded"}

# ── Canonicalizer ─────────────────────────────────────────────────────────────

_CANONICAL_MAP = {
    # final labels
    "accurate": "Accurate",
    "hallucination": "Hallucination",
    "incomplete": "Incomplete",
    # correctness — 5-way input → 3-way output (CORRECTNESS_COLLAPSE applied)
    "correct": "Correct",
    "partially correct": "Correct",
    "incorrect": "Incorrect",
    "refusal": "Refusal",
    "irrelevant / unhelpful": "Refusal",
    "irrelevant": "Refusal",
    "unhelpful": "Refusal",
    "declined": "Refusal",
    "refuses": "Refusal",
    "not applicable": "Refusal",
    # groundedness
    "grounded": "Grounded",
    "misgrounded": "Misgrounded",
    "ungrounded": "Ungrounded",
}


def canonicalize_label(s) -> str:
    """Normalize label to canonical casing; applies CORRECTNESS_COLLAPSE.
    Returns 'PARSE_ERROR' for None or unrecognized strings."""
    if s is None:
        return "PARSE_ERROR"
    return _CANONICAL_MAP.get(str(s).strip().lower(), "PARSE_ERROR")
