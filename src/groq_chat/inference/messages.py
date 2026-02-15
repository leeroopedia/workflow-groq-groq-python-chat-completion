"""
Message construction helpers.

Builds the messages array that defines the conversation context
for the Groq chat completions API.
"""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

Message = dict  # {"role": str, "content": str}


def build_messages(
    user_prompt: str,
    system_prompt: Optional[str] = None,
    conversation_history: Optional[List[Message]] = None,
) -> List[Message]:
    """Build a messages array for the chat completions API.

    Args:
        user_prompt: The user's input message.
        system_prompt: Optional system message to set assistant behavior.
        conversation_history: Optional list of prior messages for multi-turn
            conversations. Each entry should have ``role`` and ``content`` keys.

    Returns:
        A list of message dicts ready for ``client.chat.completions.create()``.
    """
    messages: List[Message] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_prompt})

    logger.debug("Built messages array with %d message(s)", len(messages))
    return messages
