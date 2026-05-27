import json
import re
from pathlib import Path
from harness import canonicalize_label, FINAL_LABEL_VALUES, CORRECTNESS_VALUES, GROUNDEDNESS_VALUES

# ── Few-shot example IDs (excluded from scoring in all configs) ───────────────
FEW_SHOT_IDS: list[str] = ["scalr-2", "rule-qa-35", "metadata-citation-121"]


# ── Prompt loading ────────────────────────────────────────────────────────────

_JUDGES_DIR = Path(__file__).parent

def _read_prompt(relative_path: str) -> str:
    return (_JUDGES_DIR / relative_path).read_text(encoding="utf-8")


# ── API dispatch ──────────────────────────────────────────────────────────────

def _call_api(prompt: str, client, model: str, provider: str) -> str:
    """Call OpenAI or Gemini and return the raw response text.

    For provider='gemini', client is ignored — genai uses module-level API key configuration.
    """
    if provider == "openai":
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = resp.choices[0].message.content
        return content if content is not None else ""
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


# ── Rubric judge ──────────────────────────────────────────────────────────────

_RUBRIC_PROMPT = _read_prompt("prompts/rubric.txt")


def judge_rubric(question: str, response: str, client, model: str, provider: str) -> dict:
    """Rubric-augmented single-call judge: predict final Label with paper definitions."""
    prompt = _RUBRIC_PROMPT.format(question=question, response=response)
    raw = _call_api(prompt, client, model, provider)
    label, parse_ok = _parse_label(raw, "label", FINAL_LABEL_VALUES)
    return {"raw_output": raw, "label": label, "parse_ok": parse_ok}


# ── Few-shot judge ─────────────────────────────────────────────────────────────

_FEW_SHOT_PROMPT = _read_prompt("prompts/few_shot.txt")


def judge_few_shot(question: str, response: str, client, model: str, provider: str) -> dict:
    """Few-shot judge: rubric + 3 labeled examples. Examples are hardcoded in prompt."""
    prompt = _FEW_SHOT_PROMPT.format(question=question, response=response)
    raw = _call_api(prompt, client, model, provider)
    label, parse_ok = _parse_label(raw, "label", FINAL_LABEL_VALUES)
    return {"raw_output": raw, "label": label, "parse_ok": parse_ok}
