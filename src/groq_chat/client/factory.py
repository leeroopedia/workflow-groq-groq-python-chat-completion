"""
Groq client factory.

Handles initialization of the Groq client with authentication
and optional configuration (base URL, timeout, retries).
"""

import logging
import os
from typing import Optional

from groq import Groq

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: int = 2,
) -> Groq:
    """Create and return a configured Groq client.

    The API key is resolved in this order:
    1. Explicit ``api_key`` argument
    2. ``GROQ_API_KEY`` environment variable

    Args:
        api_key: Groq API key. Falls back to the GROQ_API_KEY env var.
        base_url: Override the default API base URL.
        timeout: Request timeout in seconds.
        max_retries: Maximum retry attempts for transient errors.

    Returns:
        A configured ``Groq`` client instance.

    Raises:
        ValueError: If no API key is found.
    """
    resolved_key = api_key or os.environ.get("GROQ_API_KEY")
    if not resolved_key:
        raise ValueError(
            "No API key provided. Pass api_key or set the GROQ_API_KEY environment variable."
        )

    kwargs: dict = {
        "api_key": resolved_key,
        "max_retries": max_retries,
    }
    if base_url is not None:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = timeout

    client = Groq(**kwargs)
    logger.info("Groq client initialized (base_url=%s, max_retries=%d)", base_url or "default", max_retries)
    return client
