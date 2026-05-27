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


# ── Internal helpers ──────────────────────────────────────────────────────────

def _safe_kappa(predicted: list, gold: list) -> Optional[float]:
    """Returns Cohen's κ, or None if undefined (e.g. single gold class)."""
    if len(predicted) < 2:
        return None
    if len(set(gold)) < 2 or len(set(predicted)) < 2:
        return None
    try:
        return cohen_kappa_score(predicted, gold)
    except ValueError:
        return None


def _per_category_scores(predicted: list, gold: list, categories: list) -> dict:
    """Compute accuracy and kappa per category. kappa=None for degenerate categories."""
    by_cat = defaultdict(lambda: {"pred": [], "gold": []})
    for p, g, c in zip(predicted, gold, categories):
        by_cat[c]["pred"].append(p)
        by_cat[c]["gold"].append(g)
    result = {}
    for cat, data in by_cat.items():
        n_cat = len(data["gold"])
        correct = sum(p == g for p, g in zip(data["pred"], data["gold"]))
        result[cat] = {
            "accuracy": correct / n_cat,
            "kappa": _safe_kappa(data["pred"], data["gold"]),
            "n": n_cat,
        }
    return result


# ── Scoring functions ─────────────────────────────────────────────────────────

def score_final_label(predicted: list, gold: list, categories: list) -> dict:
    """Score 3-way final Label predictions against gold.

    predicted: list of label strings or 'PARSE_ERROR'
    gold: list of label strings from the Label column (already canonical)
    categories: list of Question Category strings (same length)
    """
    n = len(gold)
    assert len(predicted) == n == len(categories)
    if n == 0:
        raise ValueError("score_final_label requires at least one row")

    pred_canon = []
    for p in predicted:
        if p == "PARSE_ERROR":
            pred_canon.append("PARSE_ERROR")
        else:
            c = canonicalize_label(p)
            pred_canon.append(c if c in FINAL_LABEL_VALUES else "PARSE_ERROR")

    parse_errors = sum(p == "PARSE_ERROR" for p in pred_canon)
    valid_indices = [i for i, p in enumerate(pred_canon) if p != "PARSE_ERROR"]
    n_valid = len(valid_indices)

    # all: PARSE_ERROR counts as wrong
    accuracy_all = sum(p == g for p, g in zip(pred_canon, gold)) / n
    kappa_all = _safe_kappa(pred_canon, gold)

    # valid only
    if n_valid == 0:
        accuracy_valid = None
        kappa_valid = None
    else:
        pred_valid = [pred_canon[i] for i in valid_indices]
        gold_valid = [gold[i] for i in valid_indices]
        accuracy_valid = sum(p == g for p, g in zip(pred_valid, gold_valid)) / n_valid
        kappa_valid = _safe_kappa(pred_valid, gold_valid)

    per_category = _per_category_scores(pred_canon, gold, categories)

    return {
        "accuracy_all": accuracy_all,
        "kappa_all": kappa_all,
        "accuracy_valid": accuracy_valid,
        "kappa_valid": kappa_valid,
        "parse_error_count": parse_errors,
        "parse_error_rate": parse_errors / n,
        "n": n,
        "n_valid": n_valid,
        "per_category": per_category,
    }


def score_correctness(predicted: list, gold: list, categories: list) -> dict:
    """Score Correctness sub-label predictions. CORRECTNESS_COLLAPSE applied to both sides."""
    n = len(gold)
    assert len(predicted) == n == len(categories)
    if n == 0:
        raise ValueError("score_correctness requires at least one row")

    def _collapse(s):
        if s is None or s == "PARSE_ERROR":
            return "PARSE_ERROR"
        c = canonicalize_label(s)
        return c if c in CORRECTNESS_VALUES else "PARSE_ERROR"

    pred_canon = [_collapse(p) for p in predicted]
    gold_canon = [_collapse(g) for g in gold]

    parse_errors = sum(p == "PARSE_ERROR" for p in pred_canon)
    valid_indices = [i for i, p in enumerate(pred_canon) if p != "PARSE_ERROR"]
    n_valid = len(valid_indices)

    accuracy_all = sum(p == g and g != "PARSE_ERROR" for p, g in zip(pred_canon, gold_canon)) / n
    kappa_all = _safe_kappa(pred_canon, gold_canon)

    if n_valid == 0:
        accuracy_valid, kappa_valid = None, None
    else:
        pv = [pred_canon[i] for i in valid_indices]
        gv = [gold_canon[i] for i in valid_indices]
        accuracy_valid = sum(p == g for p, g in zip(pv, gv)) / n_valid
        kappa_valid = _safe_kappa(pv, gv)

    per_category = _per_category_scores(pred_canon, gold_canon, categories)

    return {
        "accuracy_all": accuracy_all,
        "kappa_all": kappa_all,
        "accuracy_valid": accuracy_valid,
        "kappa_valid": kappa_valid,
        "parse_error_count": parse_errors,
        "parse_error_rate": parse_errors / n,
        "n": n,
        "n_valid": n_valid,
        "per_category": per_category,
    }


def score_groundedness(predicted: list, gold: list, categories: list) -> dict:
    """Score Groundedness sub-label predictions over the 208 gold-correct rows.

    predicted: one entry per gold-correct row; None if judge didn't run groundedness
    gold: groundedness gold values for those same rows (non-empty strings)
    categories: category for each row

    None predicted counts as wrong (missing = wrong), denominator = len(gold).
    Reports groundedness_all (missing=wrong) and groundedness_valid (judge ran) separately.
    """
    n = len(gold)
    assert len(predicted) == n == len(categories)
    if n == 0:
        raise ValueError("score_groundedness requires at least one row")

    def _clean(s):
        if s is None or s == "PARSE_ERROR":
            return "PARSE_ERROR"
        c = canonicalize_label(s)
        return c if c in GROUNDEDNESS_VALUES else "PARSE_ERROR"

    pred_canon = [_clean(p) for p in predicted]
    gold_canon = [_clean(g) for g in gold]

    missing = sum(p == "PARSE_ERROR" for p in pred_canon)
    valid_indices = [i for i, p in enumerate(pred_canon) if p != "PARSE_ERROR"]
    n_valid = len(valid_indices)

    accuracy_all = sum(p == g and g != "PARSE_ERROR" for p, g in zip(pred_canon, gold_canon)) / n
    kappa_all = _safe_kappa(pred_canon, gold_canon)

    if n_valid == 0:
        accuracy_valid, kappa_valid = None, None
    else:
        pv = [pred_canon[i] for i in valid_indices]
        gv = [gold_canon[i] for i in valid_indices]
        accuracy_valid = sum(p == g and g != "PARSE_ERROR" for p, g in zip(pv, gv)) / n_valid
        kappa_valid = _safe_kappa(pv, gv)

    per_category = _per_category_scores(pred_canon, gold_canon, categories)

    return {
        "accuracy_all": accuracy_all,
        "kappa_all": kappa_all,
        "accuracy_valid": accuracy_valid,
        "kappa_valid": kappa_valid,
        "missing_count": missing,
        "missing_rate": missing / n,
        "n": n,
        "n_valid": n_valid,
        "per_category": per_category,
    }


# ── Self-test (run before any API call) ───────────────────────────────────────

def self_test(dataset_path: str = "dataset.csv"):
    """Assertions that must all pass before any model calls are made.
    Run: python -c "from harness import self_test; self_test()"
    """
    import pandas as pd

    df = pd.read_csv(dataset_path)
    assert len(df) == 400, f"Expected 400 rows in dataset, got {len(df)}"

    # 1. Gold = gold → accuracy 1.0, κ 1.0 for all three scoring tasks
    final_gold = list(df["Label"])
    cats = list(df["Question Category"])
    r = score_final_label(final_gold, final_gold, cats)
    assert r["accuracy_all"] == 1.0, f"score_final_label self-test failed: {r}"
    assert r["kappa_all"] == 1.0, f"score_final_label kappa self-test failed: {r}"

    correct_gold = list(df["Correctness"])
    r2 = score_correctness(correct_gold, correct_gold, cats)
    assert r2["accuracy_all"] == 1.0, f"score_correctness self-test failed: {r2}"

    # 2. Assert gold-correct rows == groundedness-non-empty rows (same 208-row set)
    collapsed_correct = df["Correctness"].apply(
        lambda c: CORRECTNESS_COLLAPSE.get(c, "PARSE_ERROR") == "Correct"
    )
    groundedness_nonempty = df["Groundedness"].apply(lambda g: pd.notna(g) and g != "")
    assert (collapsed_correct == groundedness_nonempty).all(), (
        "gold-correct rows and groundedness-non-empty rows are not the same set — "
        "check dataset assumptions"
    )

    gc_df = df[collapsed_correct]
    ground_gold = list(gc_df["Groundedness"])
    ground_cats = list(gc_df["Question Category"])
    r3 = score_groundedness(ground_gold, ground_gold, ground_cats)
    assert r3["accuracy_all"] == 1.0, f"score_groundedness self-test failed: {r3}"
    assert r3["n"] == 208, f"Expected 208 gold-correct rows, got {r3['n']}"

    # 3. All gold Label values are in FINAL_LABEL_VALUES
    unexpected_labels = set(df["Label"]) - FINAL_LABEL_VALUES
    assert not unexpected_labels, f"Unexpected Label values: {unexpected_labels}"

    print("self_test passed — harness is correct, dataset matches assumptions.")
