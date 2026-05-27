import pytest
from harness import (
    canonicalize_label,
    CORRECTNESS_COLLAPSE,
    FINAL_LABEL_VALUES,
    CORRECTNESS_VALUES,
    GROUNDEDNESS_VALUES,
    score_final_label,
    score_correctness,
    score_groundedness,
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



# ── score_final_label ─────────────────────────────────────────────────────────

def _make_gold():
    """10-row gold list: 4 Accurate, 3 Hallucination, 3 Incomplete."""
    return (
        ["Accurate"] * 4 + ["Hallucination"] * 3 + ["Incomplete"] * 3,
        ["cat_a"] * 4 + ["cat_b"] * 3 + ["cat_a"] * 3,   # categories
    )


def test_score_final_label_perfect():
    gold, cats = _make_gold()
    result = score_final_label(gold[:], gold[:], cats)
    assert result["accuracy_all"] == 1.0
    assert result["kappa_all"] == 1.0
    assert result["accuracy_valid"] == 1.0
    assert result["kappa_valid"] == 1.0
    assert result["parse_error_count"] == 0
    assert result["n"] == 10


def test_score_final_label_all_wrong():
    gold, cats = _make_gold()
    # All wrong: predict Hallucination for everything
    predicted = ["Hallucination"] * 10
    result = score_final_label(predicted, gold, cats)
    assert result["accuracy_all"] == pytest.approx(3 / 10)
    assert result["parse_error_count"] == 0


def test_score_final_label_parse_error_counts_as_wrong():
    gold, cats = _make_gold()
    predicted = ["PARSE_ERROR"] * 10
    result = score_final_label(predicted, gold, cats)
    assert result["accuracy_all"] == 0.0
    assert result["parse_error_count"] == 10
    assert result["parse_error_rate"] == 1.0
    # valid-only is undefined when no valid predictions — kappa_valid should be None
    assert result["n_valid"] == 0


def test_score_final_label_parse_error_excluded_from_valid():
    gold, cats = _make_gold()
    # First 5 correct, last 5 are PARSE_ERROR
    predicted = gold[:5] + ["PARSE_ERROR"] * 5
    result = score_final_label(predicted, gold, cats)
    assert result["accuracy_all"] == pytest.approx(5 / 10)
    assert result["accuracy_valid"] == 1.0
    assert result["parse_error_count"] == 5
    assert result["n_valid"] == 5


def test_score_final_label_per_category_kappa_null_when_degenerate():
    # cat_x has only Accurate gold labels → kappa undefined
    gold = ["Accurate", "Accurate", "Accurate"]
    predicted = ["Accurate", "Accurate", "Incomplete"]
    cats = ["cat_x", "cat_x", "cat_x"]
    result = score_final_label(predicted, gold, cats)
    assert result["per_category"]["cat_x"]["kappa"] is None
    assert result["per_category"]["cat_x"]["accuracy"] == pytest.approx(2 / 3)


def test_score_final_label_per_category_normal():
    gold = ["Accurate", "Hallucination", "Accurate", "Hallucination"]
    predicted = ["Accurate", "Hallucination", "Hallucination", "Accurate"]
    cats = ["cat_a", "cat_a", "cat_a", "cat_a"]
    result = score_final_label(predicted, gold, cats)
    assert result["per_category"]["cat_a"]["accuracy"] == 0.5
    assert result["per_category"]["cat_a"]["kappa"] is not None


def test_score_final_label_kappa_none_when_all_parse_error():
    """All PARSE_ERROR predictions → kappa should be None, not 0.0."""
    gold, cats = _make_gold()
    predicted = ["PARSE_ERROR"] * 10
    result = score_final_label(predicted, gold, cats)
    assert result["kappa_all"] is None


# ── score_correctness ─────────────────────────────────────────────────────────

def test_score_correctness_collapse_applied_to_both_sides():
    """Partially Correct on gold → Correct; same collapse on predicted side."""
    gold = ["Partially Correct", "Incorrect", "Refusal"]
    predicted = ["Correct", "Incorrect", "Irrelevant / Unhelpful"]
    cats = ["cat_a", "cat_a", "cat_a"]
    result = score_correctness(predicted, gold, cats)
    # gold collapses to [Correct, Incorrect, Refusal]
    # predicted collapses to [Correct, Incorrect, Refusal]
    assert result["accuracy_all"] == 1.0


def test_score_correctness_parse_error_as_wrong():
    gold = ["Correct", "Incorrect", "Refusal"]
    predicted = ["PARSE_ERROR", "PARSE_ERROR", "PARSE_ERROR"]
    cats = ["a", "b", "c"]
    result = score_correctness(predicted, gold, cats)
    assert result["accuracy_all"] == 0.0
    assert result["parse_error_count"] == 3


def test_score_correctness_idempotent_on_already_collapsed():
    """Collapse applied twice gives same result as once."""
    gold = ["Correct", "Incorrect", "Refusal"]
    predicted = ["Correct", "Incorrect", "Refusal"]
    cats = ["a", "b", "c"]
    result = score_correctness(predicted, gold, cats)
    assert result["accuracy_all"] == 1.0


# ── score_groundedness ────────────────────────────────────────────────────────

def test_score_groundedness_none_counts_as_wrong():
    """None predicted (judge didn't run groundedness) counts as wrong."""
    gold = ["Grounded", "Misgrounded", "Ungrounded"]
    predicted = [None, None, None]
    cats = ["a", "b", "c"]
    result = score_groundedness(predicted, gold, cats)
    assert result["accuracy_all"] == 0.0
    assert result["missing_count"] == 3
    assert result["missing_rate"] == 1.0
    assert result["n"] == 3


def test_score_groundedness_perfect():
    gold = ["Grounded", "Misgrounded", "Ungrounded"]
    predicted = ["Grounded", "Misgrounded", "Ungrounded"]
    cats = ["a", "b", "c"]
    result = score_groundedness(predicted, gold, cats)
    assert result["accuracy_all"] == 1.0
    assert result["missing_count"] == 0


def test_score_groundedness_mixed_none_and_valid():
    gold = ["Grounded", "Grounded", "Misgrounded", "Ungrounded"]
    predicted = ["Grounded", None, "Misgrounded", "Ungrounded"]
    cats = ["a", "a", "b", "b"]
    result = score_groundedness(predicted, gold, cats)
    # 3 correct out of 4 (None is wrong)
    assert result["accuracy_all"] == pytest.approx(3 / 4)
    assert result["accuracy_valid"] == 1.0
    assert result["n_valid"] == 3
    assert result["missing_count"] == 1


def test_score_groundedness_denominator_is_full_input_length():
    """Denominator = all rows passed in, not just rows where judge produced a value."""
    gold = ["Grounded"] * 5
    predicted = [None] * 5
    cats = ["x"] * 5
    result = score_groundedness(predicted, gold, cats)
    assert result["n"] == 5


def test_score_correctness_none_gold_does_not_phantom_match():
    """None gold should not phantom-match a None/PARSE_ERROR prediction."""
    result = score_correctness([None], [None], ["a"])
    assert result["accuracy_all"] == 0.0  # PARSE_ERROR != any real label


def test_score_groundedness_none_gold_does_not_phantom_match():
    """None gold should not phantom-match a None prediction."""
    result = score_groundedness([None], [None], ["a"])
    assert result["accuracy_all"] == 0.0
