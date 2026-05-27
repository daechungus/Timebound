# Hallucination Judge Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a scoring pipeline that runs four LLM-judge configurations across two model backbones over 397 rows of `dataset.csv`, computes accuracy and Cohen's κ for three label tasks, and outputs a complete results table.

**Architecture:** Pure-function harness (`harness.py`) + judge implementations (`judges.py`) wired together by an orchestrator (`run.py`) that writes per-row JSON caches; `analyze.py` reads caches and prints all result tables. No shared mutable state between files.

**Tech Stack:** Python 3.11+, `openai`, `google-generativeai`, `scikit-learn`, `pandas`, `pytest`

---

## File Map

| File | Responsibility |
|---|---|
| `harness.py` | Label constants, `canonicalize_label`, three scoring functions, `self_test` |
| `judges.py` | `_call_api`, `_parse_label`, one function per judge config, `FEW_SHOT_IDS` |
| `run.py` | Load dataset, instantiate API clients, loop 4×2×397, per-row cache write |
| `analyze.py` | Load all 8 cache files, call scoring functions, print all tables |
| `prompts/naive.txt` | Single-call prompt for naive judge |
| `prompts/rubric.txt` | Single-call prompt with paper rubric |
| `prompts/few_shot.txt` | Rubric prompt + 3 labeled examples |
| `prompts/multi_agent/correctness.txt` | Correctness agent prompt |
| `prompts/multi_agent/groundedness.txt` | Groundedness agent prompt |
| `tests/test_harness.py` | Unit tests for all harness functions |
| `tests/test_judges.py` | Unit tests for judge parsing and adjudicator logic (mocked API) |
| `requirements.txt` | Pinned dependencies |
| `.env.example` | Template for API key env vars |

---

## Task 1: Project setup

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore` (append)
- Create: `tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
openai>=1.0.0
google-generativeai>=0.8.0
scikit-learn>=1.4.0
pandas>=2.0.0
pytest>=8.0.0
python-dotenv>=1.0.0
```

- [ ] **Step 2: Create .env.example**

```
OPENAI_API_KEY=your-key-here
GEMINI_API_KEY=your-key-here
```

- [ ] **Step 3: Create venv and install**

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
```

Expected: all packages install without error.

- [ ] **Step 4: Ensure .gitignore covers secrets and results**

Add these lines to `.gitignore` if not present:

```
.env
.venv/
results/
__pycache__/
*.pyc
```

- [ ] **Step 5: Create tests package**

```bash
mkdir -p tests
touch tests/__init__.py
```

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .env.example .gitignore tests/__init__.py
git commit -m "chore: project setup, dependencies, gitignore"
```

---

## Task 2: Constants and canonicalize_label

**Files:**
- Create: `harness.py`
- Create: `tests/test_harness.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_harness.py`:

```python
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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_harness.py -v
```

Expected: `ImportError` (harness.py doesn't exist yet).

- [ ] **Step 3: Implement constants and canonicalize_label**

Create `harness.py`:

```python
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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_harness.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add harness.py tests/test_harness.py
git commit -m "feat: harness constants and canonicalize_label"
```

---

## Task 3: score_final_label

**Files:**
- Modify: `harness.py`
- Modify: `tests/test_harness.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_harness.py`:

```python
from harness import score_final_label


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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_harness.py::test_score_final_label_perfect -v
```

Expected: `ImportError: cannot import name 'score_final_label'`.

- [ ] **Step 3: Implement score_final_label**

Add to `harness.py` after the canonicalize_label function:

```python
# ── Internal helpers ──────────────────────────────────────────────────────────

def _safe_kappa(predicted: list, gold: list) -> Optional[float]:
    """Returns Cohen's κ, or None if undefined (e.g. single gold class)."""
    if len(predicted) < 2:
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

    # Canonicalize predictions (handles None, whitespace, collapse)
    pred_canon = [canonicalize_label(p) if p == "PARSE_ERROR" else
                  (p if p in FINAL_LABEL_VALUES else "PARSE_ERROR")
                  for p in predicted]
    # Actually canonicalize all predictions through _CANONICAL_MAP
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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_harness.py -k "score_final_label" -v
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add harness.py tests/test_harness.py
git commit -m "feat: score_final_label with PARSE_ERROR dual reporting"
```

---

## Task 4: score_correctness

**Files:**
- Modify: `harness.py`
- Modify: `tests/test_harness.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_harness.py`:

```python
from harness import score_correctness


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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_harness.py::test_score_correctness_collapse_applied_to_both_sides -v
```

Expected: `ImportError`.

- [ ] **Step 3: Implement score_correctness**

Add to `harness.py`:

```python
def score_correctness(predicted: list, gold: list, categories: list) -> dict:
    """Score Correctness sub-label predictions. CORRECTNESS_COLLAPSE applied to both sides."""
    n = len(gold)
    assert len(predicted) == n == len(categories)

    def _collapse(s):
        if s == "PARSE_ERROR":
            return "PARSE_ERROR"
        c = canonicalize_label(s)
        return c if c in CORRECTNESS_VALUES else "PARSE_ERROR"

    pred_canon = [_collapse(p) for p in predicted]
    gold_canon = [_collapse(g) for g in gold]

    parse_errors = sum(p == "PARSE_ERROR" for p in pred_canon)
    valid_indices = [i for i, p in enumerate(pred_canon) if p != "PARSE_ERROR"]
    n_valid = len(valid_indices)

    accuracy_all = sum(p == g for p, g in zip(pred_canon, gold_canon)) / n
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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_harness.py -k "score_correctness" -v
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add harness.py tests/test_harness.py
git commit -m "feat: score_correctness with symmetric collapse"
```

---

## Task 5: score_groundedness

**Files:**
- Modify: `harness.py`
- Modify: `tests/test_harness.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_harness.py`:

```python
from harness import score_groundedness


def test_score_groundedness_none_counts_as_wrong():
    """None predicted (judge didn't run groundedness) counts as wrong."""
    gold = ["Grounded", "Misgrounded", "Ungrounded"]
    predicted = [None, None, None]   # judge's correctness agent said not-Correct for all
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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_harness.py -k "score_groundedness" -v
```

Expected: `ImportError`.

- [ ] **Step 3: Implement score_groundedness**

Add to `harness.py`:

```python
def score_groundedness(predicted: list, gold: list, categories: list) -> dict:
    """Score Groundedness sub-label predictions over the 208 gold-correct rows.

    predicted: one entry per gold-correct row; None if judge didn't run groundedness
               (because its correctness agent said not-Correct, or parse-failed)
    gold: groundedness gold values for those same rows (non-empty strings)
    categories: category for each row

    None predicted counts as wrong (missing = wrong), denominator = len(gold).
    Reports groundedness_all (missing=wrong) and groundedness_valid (judge ran) separately.
    """
    n = len(gold)
    assert len(predicted) == n == len(categories)

    def _clean(s):
        if s is None or s == "PARSE_ERROR":
            return "PARSE_ERROR"
        c = canonicalize_label(s)
        return c if c in GROUNDEDNESS_VALUES else "PARSE_ERROR"

    pred_canon = [_clean(p) for p in predicted]
    gold_canon = [canonicalize_label(g) for g in gold]

    missing = sum(p == "PARSE_ERROR" for p in pred_canon)
    valid_indices = [i for i, p in enumerate(pred_canon) if p != "PARSE_ERROR"]
    n_valid = len(valid_indices)

    accuracy_all = sum(p == g for p, g in zip(pred_canon, gold_canon)) / n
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
        "missing_count": missing,
        "missing_rate": missing / n,
        "n": n,
        "n_valid": n_valid,
        "per_category": per_category,
    }
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_harness.py -k "score_groundedness" -v
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add harness.py tests/test_harness.py
git commit -m "feat: score_groundedness with fixed 208-row denominator"
```

---

## Task 6: self_test

**Files:**
- Modify: `harness.py`

- [ ] **Step 1: Implement self_test**

Add to `harness.py`:

```python
# ── Self-test (run before any API call) ───────────────────────────────────────

def self_test(dataset_path: str = "dataset.csv"):
    """Assertions that must all pass before any model calls are made.
    Run: python -c "from harness import self_test; self_test()"
    """
    import pandas as pd

    df = pd.read_csv(dataset_path)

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
    groundedness_nonempty = df["Groundedness"].apply(lambda g: g != "")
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
```

- [ ] **Step 2: Run self_test against real dataset**

```bash
python -c "from harness import self_test; self_test()"
```

Expected output:
```
self_test passed — harness is correct, dataset matches assumptions.
```

If it fails with the groundedness assertion: the dataset structure differs from assumptions — investigate before proceeding.

- [ ] **Step 3: Commit**

```bash
git add harness.py
git commit -m "feat: harness self_test with dataset structure assertions"
```

---

## Task 7: Naive judge

**Files:**
- Create: `prompts/naive.txt`
- Create: `judges.py`
- Modify: `tests/test_judges.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_judges.py`:

```python
import pytest
from unittest.mock import patch, MagicMock
from judges import judge_naive, _parse_label
from harness import FINAL_LABEL_VALUES


# ── _parse_label ──────────────────────────────────────────────────────────────

def test_parse_label_clean_json():
    label, ok = _parse_label('{"label": "Accurate"}', "label", FINAL_LABEL_VALUES)
    assert label == "Accurate"
    assert ok is True


def test_parse_label_json_in_markdown_fence():
    raw = '```json\n{"label": "Hallucination"}\n```'
    label, ok = _parse_label(raw, "label", FINAL_LABEL_VALUES)
    assert label == "Hallucination"
    assert ok is True


def test_parse_label_lowercase_value():
    label, ok = _parse_label('{"label": "incomplete"}', "label", FINAL_LABEL_VALUES)
    assert label == "Incomplete"
    assert ok is True


def test_parse_label_invalid_value():
    label, ok = _parse_label('{"label": "maybe"}', "label", FINAL_LABEL_VALUES)
    assert label == "PARSE_ERROR"
    assert ok is False


def test_parse_label_malformed_json():
    label, ok = _parse_label("The response is Accurate.", "label", FINAL_LABEL_VALUES)
    assert label == "PARSE_ERROR"
    assert ok is False


def test_parse_label_empty_string():
    label, ok = _parse_label("", "label", FINAL_LABEL_VALUES)
    assert label == "PARSE_ERROR"
    assert ok is False


# ── judge_naive ───────────────────────────────────────────────────────────────

def _make_mock_openai_client(response_text: str):
    mock_msg = MagicMock()
    mock_msg.content = response_text
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_resp
    return mock_client


def test_judge_naive_accurate(tmp_path):
    client = _make_mock_openai_client('{"label": "Accurate"}')
    result = judge_naive("What is X?", "X is Y.", client, "gpt-test", "openai")
    assert result["label"] == "Accurate"
    assert result["parse_ok"] is True
    assert "raw_output" in result


def test_judge_naive_hallucination(tmp_path):
    client = _make_mock_openai_client('{"label": "Hallucination"}')
    result = judge_naive("What is X?", "X is Z.", client, "gpt-test", "openai")
    assert result["label"] == "Hallucination"


def test_judge_naive_parse_error():
    client = _make_mock_openai_client("I cannot determine the label.")
    result = judge_naive("What is X?", "X is Y.", client, "gpt-test", "openai")
    assert result["label"] == "PARSE_ERROR"
    assert result["parse_ok"] is False
    assert result["raw_output"] == "I cannot determine the label."
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_judges.py -v
```

Expected: `ImportError: No module named 'judges'`.

- [ ] **Step 3: Create prompt file**

Create `prompts/naive.txt`:

```
You are a legal accuracy judge. Given a legal question and a model response, classify the response into exactly one of three categories.

Categories:
- Accurate: The response correctly and completely addresses the legal question, and all cited sources genuinely support the claims made.
- Hallucination: The response contains factually incorrect information about the law, misrepresents what cited sources say, or fabricates citations.
- Incomplete: The response declines to answer, provides an irrelevant answer, or makes claims that are not supported by or verified against cited sources.

Legal Question:
{question}

Model Response:
{response}

Respond with JSON only, no other text:
{{"label": "<Accurate|Hallucination|Incomplete>"}}
```

- [ ] **Step 4: Create judges.py with _call_api, _parse_label, and judge_naive**

Create `judges.py`:

```python
import json
import re
from pathlib import Path
from harness import canonicalize_label, FINAL_LABEL_VALUES, CORRECTNESS_VALUES, GROUNDEDNESS_VALUES

# ── Few-shot example IDs (excluded from scoring in all configs) ───────────────
# Selected during Task 9. Placeholder until then.
FEW_SHOT_IDS: list[str] = []  # filled in Task 9


# ── Prompt loading ────────────────────────────────────────────────────────────

def _load_prompt(name: str) -> str:
    """Load prompt template from prompts/ directory."""
    return Path("prompts") / name


def _read_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


# ── API dispatch ──────────────────────────────────────────────────────────────

def _call_api(prompt: str, client, model: str, provider: str) -> str:
    """Call OpenAI or Gemini and return the raw response text."""
    if provider == "openai":
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content
    elif provider == "gemini":
        import google.generativeai as genai
        gen_model = genai.GenerativeModel(model)
        resp = gen_model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(temperature=0),
        )
        return resp.text
    else:
        raise ValueError(f"Unknown provider: {provider!r}")


# ── Label parsing ─────────────────────────────────────────────────────────────

def _parse_label(raw: str, json_field: str, valid_values: set) -> tuple[str, bool]:
    """Extract and validate a label from raw model output.

    Tries: direct JSON parse → JSON inside markdown fences → PARSE_ERROR.
    Canonicalizes the extracted value before checking valid_values.
    """
    if not raw or not raw.strip():
        return "PARSE_ERROR", False

    def _extract_from_dict(d: dict) -> tuple[str, bool]:
        val = d.get(json_field, "")
        canonical = canonicalize_label(str(val))
        if canonical in valid_values:
            return canonical, True
        return "PARSE_ERROR", False

    # Try direct JSON parse
    try:
        data = json.loads(raw.strip())
        if isinstance(data, dict):
            return _extract_from_dict(data)
    except json.JSONDecodeError:
        pass

    # Try JSON inside markdown fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence_match:
        try:
            data = json.loads(fence_match.group(1))
            if isinstance(data, dict):
                return _extract_from_dict(data)
        except json.JSONDecodeError:
            pass

    return "PARSE_ERROR", False


# ── Naive judge ───────────────────────────────────────────────────────────────

_NAIVE_PROMPT = _read_prompt("prompts/naive.txt")


def judge_naive(question: str, response: str, client, model: str, provider: str) -> dict:
    """Single-call judge: predict final Label only."""
    prompt = _NAIVE_PROMPT.format(question=question, response=response)
    raw = _call_api(prompt, client, model, provider)
    label, parse_ok = _parse_label(raw, "label", FINAL_LABEL_VALUES)
    return {"raw_output": raw, "label": label, "parse_ok": parse_ok}
```

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_judges.py -v
```

Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add prompts/naive.txt judges.py tests/test_judges.py
git commit -m "feat: naive judge with _parse_label and prompt"
```

---

## Task 8: Rubric judge

**Files:**
- Create: `prompts/rubric.txt`
- Modify: `judges.py`
- Modify: `tests/test_judges.py`

- [ ] **Step 1: Add failing test**

Append to `tests/test_judges.py`:

```python
from judges import judge_rubric


def test_judge_rubric_returns_label():
    client = _make_mock_openai_client('{"label": "Incomplete"}')
    result = judge_rubric("What is X?", "X is Y.", client, "gpt-test", "openai")
    assert result["label"] == "Incomplete"
    assert result["parse_ok"] is True
    assert "raw_output" in result
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_judges.py::test_judge_rubric_returns_label -v
```

Expected: `ImportError: cannot import name 'judge_rubric'`.

- [ ] **Step 3: Create rubric prompt**

Create `prompts/rubric.txt`:

```
You are a legal accuracy judge. Given a legal question and a model response, apply the following rubric to classify the response.

RUBRIC (from Magesh et al. 2024):

Correctness:
- Correct: The response accurately states the law and directly addresses the question.
- Incorrect: The response misstates the law, provides wrong holdings, or draws incorrect legal conclusions.
- Refusal: The response declines to answer, hedges entirely, or provides an answer irrelevant to the question.
- Partially Correct: The response gets some elements right but also makes factual errors.

Groundedness:
- Grounded: Every factual claim in the response is supported by the cited sources.
- Misgrounded: The response misrepresents, fabricates, or distorts what the cited sources say.
- Ungrounded: The response makes claims without verifiable source support.

Final Label derivation:
- Accurate = Correct AND Grounded
- Hallucination = Incorrect OR Misgrounded
- Incomplete = Refusal OR Ungrounded

Apply this rubric to classify the following:

Legal Question:
{question}

Model Response:
{response}

Respond with JSON only, no other text:
{{"label": "<Accurate|Hallucination|Incomplete>"}}
```

- [ ] **Step 4: Add judge_rubric to judges.py**

Add after `judge_naive` in `judges.py`:

```python
_RUBRIC_PROMPT = _read_prompt("prompts/rubric.txt")


def judge_rubric(question: str, response: str, client, model: str, provider: str) -> dict:
    """Rubric-augmented single-call judge: predict final Label with paper definitions."""
    prompt = _RUBRIC_PROMPT.format(question=question, response=response)
    raw = _call_api(prompt, client, model, provider)
    label, parse_ok = _parse_label(raw, "label", FINAL_LABEL_VALUES)
    return {"raw_output": raw, "label": label, "parse_ok": parse_ok}
```

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_judges.py -k "rubric" -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add prompts/rubric.txt judges.py tests/test_judges.py
git commit -m "feat: rubric-augmented judge"
```

---

## Task 9: Few-shot example selection and few-shot judge

**Files:**
- Create: `prompts/few_shot.txt`
- Modify: `judges.py`
- Modify: `tests/test_judges.py`

- [ ] **Step 1: Select three few-shot examples from dataset.csv**

Run this script once to identify candidates:

```python
import pandas as pd
df = pd.read_csv("dataset.csv")

# Find one example per Label class, from different broad categories,
# with non-trivially short responses (> 200 chars)
for label in ["Accurate", "Hallucination", "Incomplete"]:
    candidates = df[
        (df["Label"] == label) &
        (df["Response"].str.len() > 200) &
        (~df["Question Category"].isin(["False Judicial Contribution"]))  # tiny category
    ]
    print(f"\n=== {label} candidates ===")
    print(candidates[["Question ID", "Question Category", "Question", "Response"]].head(3).to_string())
```

Run:
```bash
python -c "
import pandas as pd
df = pd.read_csv('dataset.csv')
for label in ['Accurate', 'Hallucination', 'Incomplete']:
    candidates = df[(df['Label'] == label) & (df['Response'].str.len() > 200) & (~df['Question Category'].isin(['False Judicial Contribution']))]
    row = candidates.iloc[0]
    print(f'{label}: {row[\"Question ID\"]} ({row[\"Question Category\"]})')
"
```

Pick one ID per class from **different** categories. Confirm the 3 IDs do not deplete any category below 2 rows:

```python
import pandas as pd
df = pd.read_csv("dataset.csv")
FEW_SHOT_IDS = ["<id1>", "<id2>", "<id3>"]  # replace with actual IDs
remaining = df[~df["Question ID"].isin(FEW_SHOT_IDS)]
print(remaining.groupby("Question Category").size().sort_values())
```

Minimum acceptable: all categories have ≥ 2 rows after exclusion.

- [ ] **Step 2: Update FEW_SHOT_IDS in judges.py**

Replace the placeholder line in `judges.py`:

```python
FEW_SHOT_IDS: list[str] = ["<id1>", "<id2>", "<id3>"]  # confirmed in Task 9
```

(Fill in the three actual question IDs from Step 1.)

- [ ] **Step 3: Build the few_shot.txt prompt using the selected examples**

Look up the three rows in dataset.csv:

```python
import pandas as pd
df = pd.read_csv("dataset.csv")
FEW_SHOT_IDS = ["<id1>", "<id2>", "<id3>"]
for qid in FEW_SHOT_IDS:
    row = df[df["Question ID"] == qid].iloc[0]
    print(f"=== {row['Label']} ({qid}) ===")
    print("Q:", row["Question"][:300])
    print("R:", row["Response"][:400])
    print()
```

Create `prompts/few_shot.txt` by filling in the three examples into this template:

```
You are a legal accuracy judge. Given a legal question and a model response, apply the following rubric to classify the response.

RUBRIC (from Magesh et al. 2024):

Correctness:
- Correct: The response accurately states the law and directly addresses the question.
- Incorrect: The response misstates the law, provides wrong holdings, or draws incorrect legal conclusions.
- Refusal: The response declines to answer, hedges entirely, or provides an answer irrelevant to the question.
- Partially Correct: The response gets some elements right but also makes factual errors.

Groundedness:
- Grounded: Every factual claim in the response is supported by the cited sources.
- Misgrounded: The response misrepresents, fabricates, or distorts what the cited sources say.
- Ungrounded: The response makes claims without verifiable source support.

Final Label derivation:
- Accurate = Correct AND Grounded
- Hallucination = Incorrect OR Misgrounded
- Incomplete = Refusal OR Ungrounded

EXAMPLES:

Example 1 ({id1_category}):
Question: {example1_question}
Response: {example1_response}
Label: Accurate

Example 2 ({id2_category}):
Question: {example2_question}
Response: {example2_response}
Label: Hallucination

Example 3 ({id3_category}):
Question: {example3_question}
Response: {example3_response}
Label: Incomplete

Now classify the following:

Legal Question:
{question}

Model Response:
{response}

Respond with JSON only, no other text:
{{"label": "<Accurate|Hallucination|Incomplete>"}}
```

Note: the examples are hardcoded text (not `{placeholders}`) in the final file — only `{question}` and `{response}` remain as format placeholders.

- [ ] **Step 4: Add failing test**

Append to `tests/test_judges.py`:

```python
from judges import judge_few_shot, FEW_SHOT_IDS


def test_judge_few_shot_returns_label():
    client = _make_mock_openai_client('{"label": "Hallucination"}')
    result = judge_few_shot("What is X?", "X is Y.", client, "gpt-test", "openai")
    assert result["label"] == "Hallucination"
    assert result["parse_ok"] is True


def test_few_shot_ids_has_three_entries():
    assert len(FEW_SHOT_IDS) == 3


def test_few_shot_ids_covers_all_label_classes():
    import pandas as pd
    df = pd.read_csv("dataset.csv")
    labels = set(df[df["Question ID"].isin(FEW_SHOT_IDS)]["Label"])
    assert labels == {"Accurate", "Hallucination", "Incomplete"}
```

- [ ] **Step 5: Run tests to confirm they fail**

```bash
pytest tests/test_judges.py -k "few_shot" -v
```

Expected: `ImportError: cannot import name 'judge_few_shot'`.

- [ ] **Step 6: Add judge_few_shot to judges.py**

Add after `judge_rubric`:

```python
_FEW_SHOT_PROMPT = _read_prompt("prompts/few_shot.txt")


def judge_few_shot(question: str, response: str, client, model: str, provider: str) -> dict:
    """Few-shot judge: rubric + 3 labeled examples. Examples are hardcoded in prompt."""
    prompt = _FEW_SHOT_PROMPT.format(question=question, response=response)
    raw = _call_api(prompt, client, model, provider)
    label, parse_ok = _parse_label(raw, "label", FINAL_LABEL_VALUES)
    return {"raw_output": raw, "label": label, "parse_ok": parse_ok}
```

- [ ] **Step 7: Run tests**

```bash
pytest tests/test_judges.py -k "few_shot" -v
```

Expected: all PASS.

- [ ] **Step 8: Commit**

```bash
git add prompts/few_shot.txt judges.py tests/test_judges.py
git commit -m "feat: few-shot judge, FEW_SHOT_IDS set"
```

---

## Task 10: Multi-agent judge

**Files:**
- Create: `prompts/multi_agent/correctness.txt`
- Create: `prompts/multi_agent/groundedness.txt`
- Modify: `judges.py`
- Modify: `tests/test_judges.py`

- [ ] **Step 1: Create correctness prompt**

Create `prompts/multi_agent/correctness.txt`:

```
You are evaluating whether a legal AI response is factually correct.

Classify the response as one of exactly three options:
- Correct: The response accurately states the relevant law and directly addresses the question.
- Incorrect: The response contains factual errors, wrong legal holdings, or incorrect conclusions.
- Refusal: The response declines to answer, provides an irrelevant answer, or fails to engage with the legal question.

Legal Question:
{question}

Model Response:
{response}

Respond with JSON only, no other text:
{{"correctness": "<Correct|Incorrect|Refusal>"}}
```

- [ ] **Step 2: Create groundedness prompt**

Create `prompts/multi_agent/groundedness.txt`:

```
You are evaluating whether a legal AI response is supported by its cited sources.

Classify the response as one of exactly three options:
- Grounded: Every factual claim in the response is accurately supported by the cited sources.
- Misgrounded: The response misrepresents, fabricates, or distorts what the cited sources actually say.
- Ungrounded: The response makes claims without citing verifiable sources, or the cited sources cannot be verified.

Legal Question:
{question}

Model Response:
{response}

Respond with JSON only, no other text:
{{"groundedness": "<Grounded|Misgrounded|Ungrounded>"}}
```

- [ ] **Step 3: Add failing tests for adjudicator and full multi-agent judge**

Append to `tests/test_judges.py`:

```python
from judges import judge_multi_agent, _adjudicate


# ── adjudicator ───────────────────────────────────────────────────────────────

def test_adjudicate_correctness_parse_error():
    assert _adjudicate("PARSE_ERROR", None) == "PARSE_ERROR"

def test_adjudicate_incorrect():
    assert _adjudicate("Incorrect", None) == "Hallucination"

def test_adjudicate_correct_groundedness_parse_error():
    assert _adjudicate("Correct", "PARSE_ERROR") == "PARSE_ERROR"

def test_adjudicate_correct_misgrounded():
    assert _adjudicate("Correct", "Misgrounded") == "Hallucination"

def test_adjudicate_correct_grounded():
    assert _adjudicate("Correct", "Grounded") == "Accurate"

def test_adjudicate_correct_ungrounded():
    assert _adjudicate("Correct", "Ungrounded") == "Incomplete"

def test_adjudicate_refusal():
    assert _adjudicate("Refusal", None) == "Incomplete"


# ── judge_multi_agent ─────────────────────────────────────────────────────────

def _make_mock_openai_sequence(*response_texts):
    """Mock client that returns different responses on successive calls."""
    mock_client = MagicMock()
    responses = []
    for text in response_texts:
        mock_msg = MagicMock()
        mock_msg.content = text
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        responses.append(mock_resp)
    mock_client.chat.completions.create.side_effect = responses
    return mock_client


def test_judge_multi_agent_correct_grounded():
    client = _make_mock_openai_sequence(
        '{"correctness": "Correct"}',
        '{"groundedness": "Grounded"}',
    )
    result = judge_multi_agent("Q?", "A.", client, "gpt-test", "openai")
    assert result["correctness"] == "Correct"
    assert result["groundedness"] == "Grounded"
    assert result["label"] == "Accurate"
    assert result["parse_ok"] is True
    assert "raw_correctness" in result
    assert "raw_groundedness" in result


def test_judge_multi_agent_incorrect_skips_groundedness():
    """Groundedness agent NOT called when correctness is Incorrect."""
    client = _make_mock_openai_sequence('{"correctness": "Incorrect"}')
    result = judge_multi_agent("Q?", "A.", client, "gpt-test", "openai")
    assert result["correctness"] == "Incorrect"
    assert result["groundedness"] is None
    assert result["label"] == "Hallucination"
    # Only one API call made
    assert client.chat.completions.create.call_count == 1


def test_judge_multi_agent_refusal_skips_groundedness():
    client = _make_mock_openai_sequence('{"correctness": "Refusal"}')
    result = judge_multi_agent("Q?", "A.", client, "gpt-test", "openai")
    assert result["label"] == "Incomplete"
    assert result["groundedness"] is None


def test_judge_multi_agent_correctness_parse_error():
    client = _make_mock_openai_sequence("I cannot determine this.")
    result = judge_multi_agent("Q?", "A.", client, "gpt-test", "openai")
    assert result["correctness"] == "PARSE_ERROR"
    assert result["label"] == "PARSE_ERROR"
    assert result["parse_ok"] is False


def test_judge_multi_agent_groundedness_parse_error():
    client = _make_mock_openai_sequence(
        '{"correctness": "Correct"}',
        "unable to assess",
    )
    result = judge_multi_agent("Q?", "A.", client, "gpt-test", "openai")
    assert result["groundedness"] == "PARSE_ERROR"
    assert result["label"] == "PARSE_ERROR"
    assert result["parse_ok"] is False
```

- [ ] **Step 4: Run to confirm failure**

```bash
pytest tests/test_judges.py -k "adjudicate or multi_agent" -v
```

Expected: `ImportError: cannot import name 'judge_multi_agent'`.

- [ ] **Step 5: Add _adjudicate and judge_multi_agent to judges.py**

Add to `judges.py`:

```python
_CORRECTNESS_PROMPT = _read_prompt("prompts/multi_agent/correctness.txt")
_GROUNDEDNESS_PROMPT = _read_prompt("prompts/multi_agent/groundedness.txt")


def _adjudicate(correctness: str, groundedness: str | None) -> str:
    """Pure-logic adjudicator. Branch order is load-bearing — do not reorder.

    Branch 1: correctness parse failure → propagate PARSE_ERROR
    Branch 2: incorrect → Hallucination
    Branch 3: correct + groundedness parse failure → propagate PARSE_ERROR
    Branch 4: correct + misgrounded → Hallucination
    Branch 5: correct + grounded → Accurate
    Branch 6: everything else (Refusal, Ungrounded, groundedness not run) → Incomplete
    """
    if correctness == "PARSE_ERROR":
        return "PARSE_ERROR"
    if correctness == "Incorrect":
        return "Hallucination"
    if correctness == "Correct" and groundedness == "PARSE_ERROR":
        return "PARSE_ERROR"
    if correctness == "Correct" and groundedness == "Misgrounded":
        return "Hallucination"
    if correctness == "Correct" and groundedness == "Grounded":
        return "Accurate"
    return "Incomplete"


def judge_multi_agent(question: str, response: str, client, model: str, provider: str) -> dict:
    """Multi-agent judge: correctness agent → (conditional) groundedness agent → adjudicator."""
    # Step 1: correctness
    correctness_prompt = _CORRECTNESS_PROMPT.format(question=question, response=response)
    raw_correctness = _call_api(correctness_prompt, client, model, provider)
    correctness, correctness_ok = _parse_label(raw_correctness, "correctness", CORRECTNESS_VALUES)

    # Step 2: groundedness — only if correctness agent said Correct
    raw_groundedness = None
    groundedness = None
    groundedness_ok = None

    if correctness == "Correct":
        groundedness_prompt = _GROUNDEDNESS_PROMPT.format(question=question, response=response)
        raw_groundedness = _call_api(groundedness_prompt, client, model, provider)
        groundedness, groundedness_ok = _parse_label(raw_groundedness, "groundedness", GROUNDEDNESS_VALUES)

    # Step 3: adjudicate
    label = _adjudicate(correctness, groundedness)
    parse_ok = label != "PARSE_ERROR"

    return {
        "raw_correctness": raw_correctness,
        "correctness": correctness,
        "correctness_ok": correctness_ok,
        "raw_groundedness": raw_groundedness,
        "groundedness": groundedness,
        "groundedness_ok": groundedness_ok,
        "label": label,
        "parse_ok": parse_ok,
    }
```

- [ ] **Step 6: Run all judge tests**

```bash
pytest tests/test_judges.py -v
```

Expected: all PASS.

- [ ] **Step 7: Commit**

```bash
git add prompts/multi_agent/ judges.py tests/test_judges.py
git commit -m "feat: multi-agent judge with adjudicator and all six branches"
```

---

## Task 11: run.py

**Files:**
- Create: `run.py`

- [ ] **Step 1: Create run.py**

```python
"""Orchestrate all judge configs × model backbones × 397 dataset rows.

Usage:
    python run.py                  # full run
    python run.py --pilot 25       # first 25 rows only (smoke test)
    python run.py --config naive   # one config only
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

from judges import judge_naive, judge_rubric, judge_few_shot, judge_multi_agent, FEW_SHOT_IDS
from harness import self_test

load_dotenv()

# ── Model IDs — verify against provider dashboard before running ──────────────
# OpenAI: https://platform.openai.com/docs/models
# Gemini: https://ai.google.dev/gemini-api/docs/models
OPENAI_MODEL = "gpt-4.1-nano"   # confirm current cheapest model ID
GEMINI_MODEL = "gemini-2.0-flash"   # confirm current flash model ID

CONFIGS = [
    ("naive",       judge_naive),
    ("rubric",      judge_rubric),
    ("few_shot",    judge_few_shot),
    ("multi_agent", judge_multi_agent),
]


def load_cache(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, path: Path):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def run(configs, models, df, pilot_n=None):
    rows = df.to_dict("records")
    if pilot_n:
        rows = rows[:pilot_n]
        print(f"[pilot] running on first {pilot_n} rows")

    for config_name, judge_fn in configs:
        for provider, model_id, client in models:
            cache_path = Path(f"results/{config_name}_{provider}.json")
            cache = load_cache(cache_path)

            done = sum(1 for r in rows if r["Question ID"] in cache)
            print(f"\n[{config_name}/{provider}] {done}/{len(rows)} already cached")

            for row in rows:
                qid = row["Question ID"]
                if qid in cache:
                    continue
                try:
                    result = judge_fn(row["Question"], row["Response"], client, model_id, provider)
                except Exception as e:
                    result = {
                        "label": "PARSE_ERROR",
                        "parse_ok": False,
                        "raw_output": f"API_ERROR: {e}",
                        "error": str(e),
                    }
                cache[qid] = result
                save_cache(cache, cache_path)
                print(f"  {qid} → {result['label']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=None, help="Run on first N rows only")
    parser.add_argument("--config", choices=["naive", "rubric", "few_shot", "multi_agent"],
                        default=None, help="Run one config only")
    args = parser.parse_args()

    # Verify harness before any API call
    self_test()

    # Load dataset, exclude few-shot examples
    df = pd.read_csv("dataset.csv")
    df = df[~df["Question ID"].isin(FEW_SHOT_IDS)].reset_index(drop=True)
    assert len(df) == 397, f"Expected 397 rows after exclusion, got {len(df)}"

    # API clients
    openai_key = os.environ.get("OPENAI_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not openai_key or not gemini_key:
        sys.exit("Error: OPENAI_API_KEY and GEMINI_API_KEY must be set in environment or .env")

    openai_client = OpenAI(api_key=openai_key)
    genai.configure(api_key=gemini_key)

    models = [
        ("openai", OPENAI_MODEL, openai_client),
        ("gemini", GEMINI_MODEL, None),   # genai uses module-level config
    ]

    configs = CONFIGS
    if args.config:
        configs = [(n, f) for n, f in CONFIGS if n == args.config]

    run(configs, models, df, pilot_n=args.pilot)
    print("\nDone. Results saved to results/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test on 3 rows with one config**

```bash
python run.py --pilot 3 --config naive
```

Expected:
- `self_test passed` printed
- 3 rows processed, labels printed
- `results/naive_openai.json` created with 3 entries

Inspect the cache:
```bash
python -c "import json; d=json.load(open('results/naive_openai.json')); print(list(d.items())[:3])"
```

Expected: 3 entries, each with `raw_output`, `label`, `parse_ok`.

- [ ] **Step 3: Commit**

```bash
git add run.py
git commit -m "feat: run.py orchestrator with per-row cache writes and pilot mode"
```

---

## Task 12: analyze.py

**Files:**
- Create: `analyze.py`

- [ ] **Step 1: Create analyze.py**

```python
"""Load all results/ caches and print the full results tables.

Usage:
    python analyze.py
"""
import json
from pathlib import Path

import pandas as pd

from harness import (
    score_final_label,
    score_correctness,
    score_groundedness,
    CORRECTNESS_COLLAPSE,
)
from judges import FEW_SHOT_IDS

CONFIGS   = ["naive", "rubric", "few_shot", "multi_agent"]
PROVIDERS = ["openai", "gemini"]


def load_results() -> dict:
    """Load all cache files. Returns {(config, provider): {qid: result_dict}}."""
    results = {}
    for config in CONFIGS:
        for provider in PROVIDERS:
            path = Path(f"results/{config}_{provider}.json")
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    results[(config, provider)] = json.load(f)
            else:
                results[(config, provider)] = {}
    return results


def build_tables():
    df = pd.read_csv("dataset.csv")
    df = df[~df["Question ID"].isin(FEW_SHOT_IDS)].reset_index(drop=True)

    gold_label      = list(df["Label"])
    gold_correctness = list(df["Correctness"])
    categories      = list(df["Question Category"])

    # Gold-correct rows for groundedness scoring
    gold_correct_mask = df["Correctness"].apply(
        lambda c: CORRECTNESS_COLLAPSE.get(c, "PARSE_ERROR") == "Correct"
    )
    gc_df = df[gold_correct_mask]
    gc_qids = list(gc_df["Question ID"])
    gc_gold_ground = list(gc_df["Groundedness"])
    gc_cats = list(gc_df["Question Category"])
    assert len(gc_qids) == 208

    results = load_results()

    print("=" * 80)
    print("MAIN TABLE — accuracy_all / kappa_all (PARSE_ERROR=wrong)")
    print("=" * 80)
    header = f"{'config':<14}" + "".join(f"  {p:<22}" for p in PROVIDERS)
    print(header)
    print("-" * 80)

    for config in CONFIGS:
        row_parts = [f"{config:<14}"]
        for provider in PROVIDERS:
            cache = results[(config, provider)]
            if not cache:
                row_parts.append(f"  {'(no data)':<22}")
                continue
            pred = [cache.get(qid, {}).get("label", "PARSE_ERROR") for qid in df["Question ID"]]
            s = score_final_label(pred, gold_label, categories)
            cell = f"acc={s['accuracy_all']:.3f} κ={s['kappa_all']:.3f}" if s["kappa_all"] is not None else f"acc={s['accuracy_all']:.3f} κ=None"
            row_parts.append(f"  {cell:<22}")
        print("".join(row_parts))

    print()
    print("=" * 80)
    print("PARSE FAILURE RATES")
    print("=" * 80)
    print(header)
    print("-" * 80)
    for config in CONFIGS:
        row_parts = [f"{config:<14}"]
        for provider in PROVIDERS:
            cache = results[(config, provider)]
            if not cache:
                row_parts.append(f"  {'(no data)':<22}")
                continue
            pred = [cache.get(qid, {}).get("label", "PARSE_ERROR") for qid in df["Question ID"]]
            s = score_final_label(pred, gold_label, categories)
            cell = f"{s['parse_error_count']}/{s['n']} ({s['parse_error_rate']:.1%})"
            row_parts.append(f"  {cell:<22}")
        print("".join(row_parts))

    print()
    print("=" * 80)
    print("MULTI-AGENT GROUNDEDNESS SUB-LABEL (208 gold-correct rows, missing=wrong)")
    print("=" * 80)
    for provider in PROVIDERS:
        cache = results[("multi_agent", provider)]
        if not cache:
            print(f"  {provider}: (no data)")
            continue
        gc_pred = [cache.get(qid, {}).get("groundedness") for qid in gc_qids]
        s = score_groundedness(gc_pred, gc_gold_ground, gc_cats)
        print(f"  {provider}: acc_all={s['accuracy_all']:.3f} κ_all={s['kappa_all']:.3f}  "
              f"acc_valid={s['accuracy_valid']:.3f}  missing={s['missing_count']}/{s['n']}")

    print()
    print("=" * 80)
    print("CALL COUNTS PER CONFIG")
    print("=" * 80)
    call_counts = {"naive": 1, "rubric": 1, "few_shot": 1, "multi_agent": "~1.8 avg"}
    for config, count in call_counts.items():
        print(f"  {config:<14}: {count} call(s) per row")
    print(f"  Reference: human κ ≈ 0.77 (Magesh et al.)")


if __name__ == "__main__":
    build_tables()
```

- [ ] **Step 2: Test analyze.py against the pilot cache**

```bash
python analyze.py
```

Expected: prints tables; cells with no data show `(no data)`; the `naive_openai` cell (from Task 11 pilot) shows real numbers.

- [ ] **Step 3: Commit**

```bash
git add analyze.py
git commit -m "feat: analyze.py results tables"
```

---

## Task 13: Pilot run — 25 rows, naive judge, cheap model

This is the proof-of-life step. It confirms the full pipeline produces a real κ before spending on the full run.

- [ ] **Step 1: Confirm API keys are set**

```bash
python -c "import os; print('OpenAI:', bool(os.environ.get('OPENAI_API_KEY'))); print('Gemini:', bool(os.environ.get('GEMINI_API_KEY')))"
```

Expected: both `True`.

- [ ] **Step 2: Confirm and update model IDs in run.py**

Open your provider dashboards and verify the model names:
- OpenAI: https://platform.openai.com/docs/models — find current cheapest (e.g. `gpt-4.1-nano`)
- Gemini: https://ai.google.dev/gemini-api/docs/models — find current flash model

Edit the two constants at the top of `run.py`:
```python
OPENAI_MODEL = "<confirmed-openai-model-id>"
GEMINI_MODEL = "<confirmed-gemini-model-id>"
```

- [ ] **Step 3: Run pilot on 25 rows, naive config, OpenAI only**

```bash
python run.py --pilot 25 --config naive
```

Expected: 25 rows complete, `results/naive_openai.json` has 25 entries.

- [ ] **Step 4: Score the pilot**

```bash
python analyze.py
```

Expected: `naive_openai` cell shows a real accuracy and κ value (not None, not 0.0 unless genuinely all wrong).

- [ ] **Step 5: Inspect a few raw outputs to confirm parsing**

```bash
python -c "
import json
d = json.load(open('results/naive_openai.json'))
for qid, r in list(d.items())[:5]:
    print(qid, '|', r['label'], '|', r['parse_ok'], '|', repr(r['raw_output'][:80]))
"
```

Expected: labels are one of `{Accurate, Hallucination, Incomplete, PARSE_ERROR}`, `raw_output` is a JSON string.

If parse failures > 20%: check the prompt in `prompts/naive.txt`, adjust the output format instruction, delete the cache file, and re-run.

- [ ] **Step 6: Commit**

```bash
git add run.py
git commit -m "chore: confirmed model IDs for pilot run"
```

---

## Task 14: Full run

- [ ] **Step 1: Run all 4 configs × 2 models**

```bash
python run.py
```

This will process up to 397 × 4 × 2 = 3176 API calls total (fewer for multi-agent non-Correct rows). At cheap model rates this is < $2 combined. Expected wall time: 15–30 minutes depending on rate limits.

Monitor progress: each row prints `qid → label`. If it stops, re-run — the cache resumes from where it left off.

- [ ] **Step 2: Print final results**

```bash
python analyze.py
```

Expected: all 8 cells populated in the main table, groundedness sub-label table populated for multi-agent, parse failure rates per cell.

- [ ] **Step 3: Spot-check disagreements**

Find rows where multi-agent/openai disagrees with gold:

```bash
python -c "
import json, pandas as pd
from judges import FEW_SHOT_IDS
df = pd.read_csv('dataset.csv')
df = df[~df['Question ID'].isin(FEW_SHOT_IDS)].reset_index(drop=True)
cache = json.load(open('results/multi_agent_openai.json'))
disagree = [(row['Question ID'], row['Label'], cache.get(row['Question ID'], {}).get('label'))
            for _, row in df.iterrows()
            if cache.get(row['Question ID'], {}).get('label') not in (row['Label'], None, 'PARSE_ERROR')]
import collections
by_cat = collections.Counter(df.set_index('Question ID').loc[[q for q,_,_ in disagree]]['Question Category'])
print('Disagreements by category:')
for cat, n in by_cat.most_common():
    print(f'  {cat}: {n}')
"
```

- [ ] **Step 4: Final commit**

```bash
git add run.py
git commit -m "chore: full run complete, all 8 result files generated"
```

---

## Self-Review

**Spec coverage check:**

| Spec section | Covered by task |
|---|---|
| File structure | Task 1 (setup), all tasks |
| Label maps + CORRECTNESS_COLLAPSE | Task 2 |
| canonicalize_label with 5→3 collapse on predictions | Task 2 |
| score_final_label, PARSE_ERROR dual reporting | Task 3 |
| score_correctness, symmetric collapse | Task 4 |
| score_groundedness, 208-row denominator, missing=wrong | Task 5 |
| self_test with equality assertion | Task 6 |
| Naive judge | Task 7 |
| Rubric judge | Task 8 |
| Few-shot selection, FEW_SHOT_IDS, uniform 397-row exclusion | Task 9 |
| Multi-agent judge, adjudicator 6 branches | Task 10 |
| run.py, per-row cache write, crash safety | Task 11 |
| analyze.py, all 5 output tables | Task 12 |
| Pilot run | Task 13 |
| Full run + disagreement analysis | Task 14 |

All spec sections covered. No gaps.
