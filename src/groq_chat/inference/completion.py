"""
Chat completion execution.

Sends the messages array to the Groq API and returns the
ChatCompletion response object.
"""

import logging
from typing import Iterable, List, Optional, Union

from groq import Groq
from groq.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


def create_chat_completion(
    client: Groq,
    messages: List[dict],
    model: str = "llama-3.3-70b-versatile",
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    stop: Optional[Union[str, List[str]]] = None,
) -> ChatCompletion:
    """Execute a synchronous chat completion request.

    Args:
        client: An initialized Groq client.
        messages: List of message dicts with ``role`` and ``content`` keys.
        model: Model identifier (e.g. ``"llama-3.3-70b-versatile"``).
        temperature: Sampling temperature (0.0 to 2.0). Lower is more deterministic.
        max_tokens: Maximum number of tokens to generate.
        top_p: Nucleus sampling threshold (0.0 to 1.0).
        stop: One or more stop sequences to halt generation.

    Returns:
        A ``ChatCompletion`` response object.
    """
    kwargs: dict = {
        "messages": messages,
        "model": model,
        "stream": False,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if top_p is not None:
        kwargs["top_p"] = top_p
    if stop is not None:
        kwargs["stop"] = stop

    logger.info("Sending chat completion request (model=%s)", model)
    response = client.chat.completions.create(**kwargs)
    logger.info(
        "Received response (id=%s, finish_reason=%s)",
        response.id,
        response.choices[0].finish_reason if response.choices else "N/A",
    )
    return response
