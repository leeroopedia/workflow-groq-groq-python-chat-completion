"""Tests for message construction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from groq_chat.inference.messages import build_messages


def test_user_only():
    msgs = build_messages("Hello")
    assert len(msgs) == 1
    assert msgs[0] == {"role": "user", "content": "Hello"}


def test_with_system_prompt():
    msgs = build_messages("Hello", system_prompt="Be helpful")
    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": "Be helpful"}
    assert msgs[1] == {"role": "user", "content": "Hello"}


def test_with_history():
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    msgs = build_messages("Follow up", system_prompt="Be helpful", conversation_history=history)
    assert len(msgs) == 4
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[2]["role"] == "assistant"
    assert msgs[3] == {"role": "user", "content": "Follow up"}


def test_no_system_prompt():
    msgs = build_messages("Hello", system_prompt=None)
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"


def test_empty_system_prompt():
    msgs = build_messages("Hello", system_prompt="")
    assert len(msgs) == 1  # Empty string is falsy, should skip
