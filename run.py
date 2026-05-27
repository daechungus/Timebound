"""Orchestrate all judge configs x model backbones x dataset rows.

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

# -- Model IDs: verify against provider dashboard before running --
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


def _cache_key(row: dict) -> str:
    """Build a stable per-row cache key.

    In this dataset, Question ID appears once per source model, so cache keys
    include Model when present to avoid collisions.
    """
    qid = str(row["Question ID"])
    model = row.get("Model")
    if model is None or pd.isna(model):
        return qid
    return f"{qid}::{model}"


def run(configs, models, df, pilot_n=None):
    rows = df.to_dict("records")
    if pilot_n:
        rows = rows[:pilot_n]
        print(f"[pilot] running on first {pilot_n} rows")

    for config_name, judge_fn in configs:
        for provider, model_id, client in models:
            cache_path = Path(f"results/{config_name}_{provider}.json")
            cache = load_cache(cache_path)

            done = sum(1 for r in rows if _cache_key(r) in cache)
            print(f"\n[{config_name}/{provider}] {done}/{len(rows)} already cached")

            for row in rows:
                row_key = _cache_key(row)
                if row_key in cache:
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
                cache[row_key] = result
                save_cache(cache, cache_path)
                print(f"  {row_key} -> {result['label']}", flush=True)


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
    # Current dataset has 400 rows with 4 rows per Question ID; removing three
    # few-shot IDs excludes 12 rows and leaves 388 for evaluation.
    assert len(df) == 388, f"Expected 388 rows after exclusion, got {len(df)}"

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
