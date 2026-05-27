# Hallucination Judge Pipeline — Design Spec
**Date:** 2026-05-26
**Scope:** Automated LLM-as-judge evaluation of the `legal_rag_hallucinations` dataset (400 rows), comparing four judge configurations across two model backbones.

---

## 1. Project Structure

```
hallucination-free-LLMs/
├── dataset.csv
├── questions.csv
├── harness.py          # LABEL_MAPS constants, canonicalizer, scoring functions
├── judges.py           # one function per config; imports canonicalize_label from harness
├── run.py              # 4 configs × 2 models × 397 rows; per-row cache writes
├── analyze.py          # loads results/, prints all tables
├── results/
│   └── {config}_{model}.json   # {question_id: result_dict}
├── prompts/
│   ├── naive.txt
│   ├── rubric.txt
│   ├── few_shot.txt
│   └── multi_agent/
│       ├── correctness.txt
│       └── groundedness.txt    # adjudicator is pure Python logic, no prompt file
└── requirements.txt
```

**Data flow:** `dataset.csv` → `run.py` → API calls → `results/` → `analyze.py` → tables.
`harness.py` is pure functions (no I/O). `judges.py` has no dataset knowledge. `run.py` wires them.

---

## 2. Dataset Facts

- **400 rows** (scored on 397 — see FEW_SHOT_IDS below), 15 categories, 4 systems (Westlaw, Pract. Law, Lexis, GPT-4)
- **Correctness** gold values: `Correct` (190), `Incorrect` (94), `Refusal` (82), `Partially Correct` (18), `Irrelevant / Unhelpful` (16)
- **Groundedness** gold values: `Grounded` (176), `Ungrounded` (18), `Misgrounded` (14), empty string (192 — not eligible)
- **Label** gold values (400-row totals): `Accurate` (176), `Hallucination` (112), `Incomplete` (112)
- Groundedness is empty for all non-Correct rows (conditional structure)
- Collapsed-correct rows (Correct + Partially Correct) = 208; groundedness-non-empty rows = 208 — these are the same set. Confirmed by data inspection; `self_test()` asserts this equality.
- `Irrelevant / Unhelpful` rows confirmed → all 16 have final Label = `Incomplete`
- `Partially Correct` rows: 12 → `Accurate`, 6 → `Hallucination` (not a clean map; final-label scoring uses Label column directly)
- Tables in the writeup that cite label counts should use the **397-row scored set**, not the 400-row raw counts.

---

## 3. Label Maps and Scoring

### 3a. Named constants in `harness.py`

```python
CORRECTNESS_COLLAPSE = {
    "Correct": "Correct",
    "Partially Correct": "Correct",        # per Magesh et al.
    "Incorrect": "Incorrect",
    "Refusal": "Refusal",
    "Irrelevant / Unhelpful": "Refusal",   # per paper's refusal definition; confirmed Incomplete in data
}

FINAL_LABEL_VALUES = {"Accurate", "Hallucination", "Incomplete"}
CORRECTNESS_VALUES  = {"Correct", "Incorrect", "Refusal"}
GROUNDEDNESS_VALUES = {"Grounded", "Misgrounded", "Ungrounded"}
```

`canonicalize_label(s)` lives in `harness.py`, imported by `judges.py`. Strips whitespace, lowercases, maps to canonical casing. **Also applies `CORRECTNESS_COLLAPSE` on the prediction side** — so if a correctness agent outputs "Irrelevant" or "Partially Correct", the canonicalizer maps it to the 3-way space before scoring. This prevents PARSE_ERRORs on valid-but-differently-worded model outputs. The correctness agent prompt must also offer all three output options ("Correct / Incorrect / Refusal") so the model can express a refusal response without inventing a fourth category.

### 3b. Three scoring tasks

All three scoring functions share the signature `(predicted: list, gold: list, categories: list) -> dict`.

| Task | Rows scored | Collapse applied | Notes |
|---|---|---|---|
| `score_final_label` | All 397 | None — uses Label column as-is | Headline metric |
| `score_correctness` | All 397 | `CORRECTNESS_COLLAPSE` applied to **both** predicted and gold | Symmetric; safe for 3-way or 5-way judge output |
| `score_groundedness` | All 208 gold-correct rows (denominator fixed) | None | "Judge didn't produce groundedness" (correctness agent said not-Correct, or parse-failed) counts as wrong — parallel to PARSE_ERROR-as-wrong for final label. Reports `groundedness_all` (missing=wrong, denom 208) and `groundedness_valid` (only rows judge ran groundedness on). |

**PARSE_ERROR handling (not silent drop):** Each function returns two sets of scores:
- `*_all`: PARSE_ERROR counts as wrong prediction (PARSE_ERROR ≠ any gold label)
- `*_valid`: computed on rows where `parse_ok == True` only

Both are reported. The gap between them is itself a result. The parse-failure rate per (config, model) cell is a first-class output of `analyze.py`.

**Per-category breakdown:** Uses the 15 fine-grained categories. For any category where gold labels are all one class (κ undefined), reports `accuracy` only and sets `kappa: null`. Never crashes `analyze.py`.

### 3c. Preprocessing step (stated in methodology)

> "We map the dataset's five correctness codes to three following Magesh et al.'s definitions: Partially Correct → Correct, Irrelevant / Unhelpful → Refusal. Final-label scoring uses the human Label field directly with no remapping."

---

## 4. Judge Configurations

### Shared output contract

Single-call judges (naive, rubric, few-shot):
```python
{"raw_output": str, "label": str, "parse_ok": bool}
```

Multi-agent judge (legitimately richer — two raw strings for cache replay):
```python
{
    "raw_correctness": str,
    "correctness": str,
    "correctness_ok": bool,
    "raw_groundedness": str | None,   # None if agent was not run
    "groundedness": str | None,
    "groundedness_ok": bool | None,
    "label": str,
    "parse_ok": bool,
}
```

`run.py` tolerates varying dict shapes. All values are canonicalized inside `judges.py` before return.

### Judge table

| Config | Prompt content | LLM calls | Sub-labels emitted | Methodology note |
|---|---|---|---|---|
| Naive | Question + response → predict Label | 1 | None | Baseline |
| Rubric | + paper's Table 1 definitions | 1 | None | Tests rubric value |
| Few-shot | Rubric + 3 labeled examples | 1 | None | Examples are FEW_SHOT_IDS (below) |
| Multi-agent | Correctness agent → Groundedness agent (conditional) → adjudicator | 1–2 | Correctness + Groundedness | Sub-label scoring applies only to this config |

**Sub-label scope:** `score_correctness` and `score_groundedness` apply only to multi-agent output. Naive/rubric/few-shot cells in sub-label columns are N/A (those configs predict final Label directly and emit no sub-labels — stated in writeup).

**Call-count per config:** naive/rubric/few-shot = 1 call/row; multi-agent = ~1.8 calls/row average (groundedness skipped for non-Correct rows). Report calls-per-config alongside accuracy/κ — a judge winning by 2 points at 1.8× calls is a different finding than one winning by 15.

### Multi-agent adjudicator — six branches (pure Python, no LLM)

Branches evaluated in order; first match wins:

1. `correctness == "PARSE_ERROR"` → `label = "PARSE_ERROR"`
2. `correctness == "Incorrect"` → `label = "Hallucination"`
3. `correctness == "Correct"` AND `groundedness == "PARSE_ERROR"` → `label = "PARSE_ERROR"` *(groundedness agent ran but failed to parse — do not silently code as Incomplete)*
4. `correctness == "Correct"` AND `groundedness == "Misgrounded"` → `label = "Hallucination"`
5. `correctness == "Correct"` AND `groundedness == "Grounded"` → `label = "Accurate"`
6. Otherwise (Refusal, Ungrounded, groundedness not run) → `label = "Incomplete"`

Branch ordering is load-bearing: branch 1 guards before correctness is read; branch 3 guards before groundedness is read. Verified against all eight reachable states:

| Correctness | Groundedness | Expected label | Branch |
|---|---|---|---|
| PARSE_ERROR | N/A | PARSE_ERROR | 1 |
| Incorrect | N/A | Hallucination | 2 |
| Correct | PARSE_ERROR | PARSE_ERROR | 3 |
| Correct | Misgrounded | Hallucination | 4 |
| Correct | Grounded | Accurate | 5 |
| Correct | Ungrounded | Incomplete | 6 |
| Refusal | N/A (not run) | Incomplete | 6 |
| Irrelevant/Unhelpful | N/A (not run) | Incomplete | 6 |

### Few-shot example IDs

```python
FEW_SHOT_IDS = [...]  # 3 question-IDs, one per Label class, from different broad categories
```

These 3 rows are excluded from **all** configs (not just few-shot), so every config scores on the same **397-row denominator**. The IDs are published in the writeup to prevent cherry-pick suspicion.

Before finalizing: confirm removing these 3 rows does not reduce any of the 15 fine-grained categories to a single row (degenerate per-category κ).

---

## 5. run.py Logic

```
for config in [naive, rubric, few_shot, multi_agent]:
    for model in [openai_model, gemini_model]:   # model IDs are config strings, not hardcoded
        load cache: results/{config}_{model}.json (or {} if absent)
        for each row in dataset where question_id NOT IN FEW_SHOT_IDS:
            if question_id in cache: skip
            result = judge_fn(question, response, client, model)
            cache[question_id] = result
            write cache to disk   ← after EVERY row (crash safety)
```

Model IDs passed as strings — swapping tiers requires changing one value, not touching logic.

---

## 6. analyze.py Outputs

1. **Main table** — 4 configs × 2 models; each cell: accuracy + κ (both PARSE_ERROR-as-wrong and valid-only)
2. **Parse-failure rate table** — per cell
3. **Per-category breakdown** — for best cell; κ=null where gold class is degenerate
4. **Groundedness sub-label table** — multi-agent only; denominator = 208 gold-correct rows; reports `groundedness_all` and `groundedness_valid`
5. **Call-count per config** — for cost/accuracy tradeoff framing

Reference ceiling from paper: κ ≈ 0.77 (human inter-annotator agreement).

---

## 7. Environment

- Python, fresh `venv`
- Packages: `openai`, `google-generativeai`, `scikit-learn` (for `cohen_kappa_score`), `pandas`
- API keys: OpenAI + Gemini (set as environment variables, never hardcoded)
- Model IDs: set in `run.py` as named constants at the top; confirmed against provider dashboards before use (lineups shift; do not hardcode generation-specific names)

---

## 8. Self-test

`harness.py` includes a `self_test()` function that must pass before any API call is made:
- Pass gold labels as both predicted and gold for all three scoring functions → expect accuracy = 1.0, κ = 1.0
- Assert that the set of rows where collapsed gold Correctness == "Correct" equals the set where gold Groundedness is non-empty (208 rows each) — this licenses the `score_groundedness` denominator
- Assert that all Label, Correctness, and Groundedness gold values are members of their respective value sets after canonicalization
