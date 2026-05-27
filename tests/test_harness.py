import pytest
from harness import (
    canonicalize_label,
    CORRECTNESS_COLLAPSE,
    FINAL_LABEL_VALUES,
    CORRECTNESS_VALUES,
    GROUNDEDNESS_VALUES,
)


# ── canonicalize_label ────────────────────────────────────────────────────────

def test_canonicalize_final_labels():
    assert canonicalize_label("Accurate") == "Accurate"
    assert canonicalize_label("accurate") == "Accurate"
    assert canonicalize_label("  accurate  ") == "Accurate"
    assert canonicalize_label("Hallucination") == "Hallucination"
    assert canonicalize_label("HALLUCINATION") == "Hallucination"
    assert canonicalize_label("Incomplete") == "Incomplete"


def test_canonicalize_correctness_labels():
    assert canonicalize_label("Correct") == "Correct"
    assert canonicalize_label("Partially Correct") == "Correct"   # collapse
    assert canonicalize_label("partially correct") == "Correct"   # collapse + lowercase
    assert canonicalize_label("Incorrect") == "Incorrect"
    assert canonicalize_label("Refusal") == "Refusal"
    assert canonicalize_label("Irrelevant / Unhelpful") == "Refusal"  # collapse
    assert canonicalize_label("irrelevant") == "Refusal"           # common model output
    assert canonicalize_label("declined") == "Refusal"


def test_canonicalize_groundedness_labels():
    assert canonicalize_label("Grounded") == "Grounded"
    assert canonicalize_label("grounded") == "Grounded"
    assert canonicalize_label("Misgrounded") == "Misgrounded"
    assert canonicalize_label("Ungrounded") == "Ungrounded"


def test_canonicalize_unknown_returns_parse_error():
    assert canonicalize_label("maybe") == "PARSE_ERROR"
    assert canonicalize_label("") == "PARSE_ERROR"
    assert canonicalize_label("yes") == "PARSE_ERROR"


def test_canonicalize_none_returns_parse_error():
    assert canonicalize_label(None) == "PARSE_ERROR"


# ── CORRECTNESS_COLLAPSE completeness ────────────────────────────────────────

def test_correctness_collapse_covers_all_dataset_values():
    """All five Correctness values from dataset.csv must be in CORRECTNESS_COLLAPSE."""
    dataset_values = {"Correct", "Incorrect", "Refusal", "Partially Correct", "Irrelevant / Unhelpful"}
    assert dataset_values.issubset(set(CORRECTNESS_COLLAPSE.keys()))


def test_correctness_collapse_maps_to_three_values():
    assert set(CORRECTNESS_COLLAPSE.values()) == CORRECTNESS_VALUES


def test_canonical_map_covers_all_correctness_collapse_keys():
    """Every key in CORRECTNESS_COLLAPSE must be reachable via canonicalize_label."""
    from harness import _CANONICAL_MAP, CORRECTNESS_COLLAPSE
    for key in CORRECTNESS_COLLAPSE:
        assert key.lower() in _CANONICAL_MAP, (
            f"CORRECTNESS_COLLAPSE key '{key}' is missing from _CANONICAL_MAP — "
            "update _CANONICAL_MAP to keep them in sync"
        )
