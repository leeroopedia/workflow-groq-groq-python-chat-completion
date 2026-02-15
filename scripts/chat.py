#!/usr/bin/env python3
"""
Run a Groq chat completion from the command line.

Usage:
    python scripts/chat.py "What is the capital of France?"
    python scripts/chat.py "Explain quantum computing" --model llama-3.3-70b-versatile
    python scripts/chat.py "Write a haiku" --config config/default.yaml
    python scripts/chat.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from groq_chat.client.factory import create_client
from groq_chat.inference.messages import build_messages
from groq_chat.inference.completion import create_chat_completion
from groq_chat.parsing.response import extract_content, extract_usage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Groq chat completion.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("prompt", nargs="?", help="User prompt text")
    parser.add_argument(
        "--config", default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument("--model", default=None, help="Model identifier")
    parser.add_argument("--system-prompt", default=None, help="System prompt")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--api-key", default=None, help="Groq API key (or set GROQ_API_KEY)")
    parser.add_argument("--show-usage", action="store_true", help="Print token usage stats")
    parser.add_argument("--json", action="store_true", help="Output full response as JSON")
    args = parser.parse_args()

    # Load config file
    config_path = args.config or str(Path(__file__).resolve().parent.parent / "config" / "default.yaml")
    config = load_config(config_path) if Path(config_path).exists() else {}

    # Resolve parameters (CLI args override config)
    model = args.model or config.get("model", "llama-3.3-70b-versatile")
    system_prompt = args.system_prompt or config.get("system_prompt")
    temperature = args.temperature if args.temperature is not None else config.get("temperature")
    max_tokens = args.max_tokens if args.max_tokens is not None else config.get("max_tokens")
    top_p = args.top_p if args.top_p is not None else config.get("top_p")

    if not args.prompt:
        parser.error("A prompt is required. Usage: python scripts/chat.py \"Your question here\"")

    # Step 1: Client Initialization
    logger.info("Initializing Groq client...")
    client = create_client(api_key=args.api_key)

    # Step 2: Message Construction
    messages = build_messages(
        user_prompt=args.prompt,
        system_prompt=system_prompt,
    )

    # Step 3: Request Execution
    response = create_chat_completion(
        client=client,
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )

    # Step 4: Response Parsing
    if args.json:
        print(response.model_dump_json(indent=2))
    else:
        content = extract_content(response)
        if content:
            print(content)
        else:
            logger.error("No content in response")
            sys.exit(1)

    if args.show_usage:
        usage = extract_usage(response)
        print(f"\n--- Usage ---")
        print(f"Prompt tokens:     {usage['prompt_tokens']}")
        print(f"Completion tokens: {usage['completion_tokens']}")
        print(f"Total tokens:      {usage['total_tokens']}")
        print(f"Finish reason:     {usage['finish_reason']}")

    logger.info("Chat completion finished.")


if __name__ == "__main__":
    main()
