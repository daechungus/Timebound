import pytest
from unittest.mock import MagicMock
from judges import (
    judge_naive,
    judge_rubric,
    judge_few_shot,
    judge_multi_agent,
    FEW_SHOT_IDS,
    _adjudicate,
    _parse_label,
)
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


def test_call_api_unknown_provider_raises():
    from judges import _call_api
    with pytest.raises(ValueError, match="Unknown provider"):
        _call_api("prompt", None, "model", "anthropic")


# ── judge_rubric ──────────────────────────────────────────────────────────────


def test_judge_rubric_returns_label():
    client = _make_mock_openai_client('{"label": "Incomplete"}')
    result = judge_rubric("What is X?", "X is Y.", client, "gpt-test", "openai")
    assert result["label"] == "Incomplete"
    assert result["parse_ok"] is True
    assert "raw_output" in result


# ── judge_few_shot ────────────────────────────────────────────────────────────

def test_judge_few_shot_returns_label():
    client = _make_mock_openai_client('{"label": "Hallucination"}')
    result = judge_few_shot("What is X?", "X is Y.", client, "gpt-test", "openai")
    assert result["label"] == "Hallucination"
    assert result["parse_ok"] is True
    assert "raw_output" in result


def test_few_shot_ids_has_three_entries():
    assert len(FEW_SHOT_IDS) == 3


def test_few_shot_ids_covers_all_label_classes():
    import pandas as pd

    df = pd.read_csv("dataset.csv")
    labels = set(df[df["Question ID"].isin(FEW_SHOT_IDS)]["Label"])
    assert labels == {"Accurate", "Hallucination", "Incomplete"}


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
