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

CONFIGS = ["naive", "rubric", "few_shot", "multi_agent"]
PROVIDERS = ["openai", "gemini"]


def _cache_key(row: dict) -> str:
    qid = str(row["Question ID"])
    model = row.get("Model")
    if model is None or pd.isna(model):
        return qid
    return f"{qid}::{model}"


def load_results() -> dict:
    """Load all cache files. Returns {(config, provider): {row_key: result_dict}}."""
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
    assert len(df) == 388, f"Expected 388 rows after exclusion, got {len(df)}"
    rows = df.to_dict("records")
    row_keys = [_cache_key(r) for r in rows]

    gold_label = list(df["Label"])
    gold_correctness = list(df["Correctness"])
    categories = list(df["Question Category"])

    # Gold-correct rows for groundedness scoring
    gold_correct_mask = df["Correctness"].apply(
        lambda c: CORRECTNESS_COLLAPSE.get(c, "PARSE_ERROR") == "Correct"
    )
    gc_df = df[gold_correct_mask]
    gc_rows = gc_df.to_dict("records")
    gc_keys = [_cache_key(r) for r in gc_rows]
    gc_gold_ground = list(gc_df["Groundedness"])
    gc_cats = list(gc_df["Question Category"])
    assert len(gc_keys) == 201

    results = load_results()

    print("=" * 80)
    print("MAIN TABLE - accuracy_all / kappa_all (PARSE_ERROR=wrong)")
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
            pred = [cache.get(k, {}).get("label", "PARSE_ERROR") for k in row_keys]
            s = score_final_label(pred, gold_label, categories)
            cell = (
                f"acc={s['accuracy_all']:.3f} k={s['kappa_all']:.3f}"
                if s["kappa_all"] is not None
                else f"acc={s['accuracy_all']:.3f} k=None"
            )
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
            pred = [cache.get(k, {}).get("label", "PARSE_ERROR") for k in row_keys]
            s = score_final_label(pred, gold_label, categories)
            cell = f"{s['parse_error_count']}/{s['n']} ({s['parse_error_rate']:.1%})"
            row_parts.append(f"  {cell:<22}")
        print("".join(row_parts))

    print()
    print("=" * 80)
    print("CORRECTNESS SUB-LABEL (all rows)")
    print("=" * 80)
    for provider in PROVIDERS:
        cache = results[("multi_agent", provider)]
        if not cache:
            print(f"  {provider}: (no data)")
            continue
        pred = [cache.get(k, {}).get("correctness") for k in row_keys]
        s = score_correctness(pred, gold_correctness, categories)
        kappa = "None" if s["kappa_all"] is None else f"{s['kappa_all']:.3f}"
        print(
            f"  {provider}: acc_all={s['accuracy_all']:.3f} "
            f"k_all={kappa} acc_valid={s['accuracy_valid']:.3f} "
            f"missing={s['missing_count']}/{s['n']}"
        )

    print()
    print("=" * 80)
    print("MULTI-AGENT GROUNDEDNESS SUB-LABEL (gold-correct rows, missing=wrong)")
    print("=" * 80)
    for provider in PROVIDERS:
        cache = results[("multi_agent", provider)]
        if not cache:
            print(f"  {provider}: (no data)")
            continue
        gc_pred = [cache.get(k, {}).get("groundedness") for k in gc_keys]
        s = score_groundedness(gc_pred, gc_gold_ground, gc_cats)
        kappa = "None" if s["kappa_all"] is None else f"{s['kappa_all']:.3f}"
        print(
            f"  {provider}: acc_all={s['accuracy_all']:.3f} "
            f"k_all={kappa} acc_valid={s['accuracy_valid']:.3f} "
            f"missing={s['missing_count']}/{s['n']}"
        )

    print()
    print("=" * 80)
    print("CALL COUNTS PER CONFIG")
    print("=" * 80)
    call_counts = {"naive": 1, "rubric": 1, "few_shot": 1, "multi_agent": "~1.8 avg"}
    for config, count in call_counts.items():
        print(f"  {config:<14}: {count} call(s) per row")
    print("  Reference: human k ~= 0.77 (Magesh et al.)")


if __name__ == "__main__":
    build_tables()
