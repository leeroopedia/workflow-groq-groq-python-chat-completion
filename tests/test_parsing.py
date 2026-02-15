"""Tests for response parsing utilities."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from groq_chat.parsing.response import extract_content, extract_usage


def _make_mock_response(content="Hello!", finish_reason="stop", prompt_tokens=10, completion_tokens=5):
    """Create a mock ChatCompletion response."""
    response = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    choice.finish_reason = finish_reason
    response.choices = [choice]

    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    usage.total_tokens = prompt_tokens + completion_tokens
    response.usage = usage

    return response


def test_extract_content():
    resp = _make_mock_response(content="Test response")
    assert extract_content(resp) == "Test response"


def test_extract_content_empty_choices():
    resp = MagicMock()
    resp.choices = []
    assert extract_content(resp) is None


def test_extract_content_out_of_range():
    resp = _make_mock_response()
    assert extract_content(resp, choice_index=5) is None


def test_extract_usage():
    resp = _make_mock_response(prompt_tokens=20, completion_tokens=30)
    usage = extract_usage(resp)
    assert usage["prompt_tokens"] == 20
    assert usage["completion_tokens"] == 30
    assert usage["total_tokens"] == 50
    assert usage["finish_reason"] == "stop"


def test_extract_usage_no_usage():
    resp = _make_mock_response()
    resp.usage = None
    usage = extract_usage(resp)
    assert usage["prompt_tokens"] is None
    assert usage["completion_tokens"] is None
    assert usage["total_tokens"] is None
    assert usage["finish_reason"] == "stop"
