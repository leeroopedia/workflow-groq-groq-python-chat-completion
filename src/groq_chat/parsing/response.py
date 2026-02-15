"""
Response parsing utilities.

Extracts content, metadata, and usage statistics from
ChatCompletion response objects.
"""

import logging
from typing import Any, Dict, Optional

from groq.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


def extract_content(response: ChatCompletion, choice_index: int = 0) -> Optional[str]:
    """Extract the generated text from a ChatCompletion response.

    Args:
        response: The ChatCompletion object returned by the API.
        choice_index: Which choice to extract (default: 0).

    Returns:
        The generated text content, or None if unavailable.
    """
    if not response.choices:
        logger.warning("Response has no choices")
        return None

    if choice_index >= len(response.choices):
        logger.warning(
            "Choice index %d out of range (got %d choices)",
            choice_index,
            len(response.choices),
        )
        return None

    return response.choices[choice_index].message.content


def extract_usage(response: ChatCompletion) -> Dict[str, Any]:
    """Extract token usage statistics from a ChatCompletion response.

    Args:
        response: The ChatCompletion object returned by the API.

    Returns:
        A dict with ``prompt_tokens``, ``completion_tokens``,
        ``total_tokens``, and ``finish_reason`` keys.
    """
    usage_info: Dict[str, Any] = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "finish_reason": None,
    }

    if response.usage:
        usage_info["prompt_tokens"] = response.usage.prompt_tokens
        usage_info["completion_tokens"] = response.usage.completion_tokens
        usage_info["total_tokens"] = response.usage.total_tokens

    if response.choices:
        usage_info["finish_reason"] = response.choices[0].finish_reason

    return usage_info
