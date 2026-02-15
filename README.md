# Groq Chat Completion

> Send conversational prompts to Groq-hosted LLMs and receive complete text responses using the synchronous Python SDK.

## Overview

### What is this?

This workflow demonstrates the standard pattern for generating chat completions from Groq's inference API using Python. It covers authenticating with the API, constructing conversation messages, sending requests to fast LLM models, and parsing the returned text.

### Why use this?

Groq provides extremely low-latency inference for open-source language models. This workflow gives you a clean, reusable pattern for integrating Groq chat completions into Python applications without dealing with raw HTTP requests or authentication boilerplate.

### When to use this?

Use this workflow when you need a single, complete text response from a Groq-hosted model (Llama, Mixtral, Gemma, etc.) in a synchronous Python application. This is the most common integration pattern and is appropriate when you do not need incremental token streaming.

**Example use cases:**

- Building a CLI chatbot powered by Llama or Mixtral
- Adding AI-generated summaries to a data pipeline
- Creating a question-answering service backed by Groq
- Prototyping LLM-powered features with fast iteration cycles

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-groq-groq-python-chat-completion.git
cd workflow-groq-groq-python-chat-completion
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your API key
export GROQ_API_KEY="your-api-key"

# Run a chat completion
python scripts/chat.py "What is the capital of France?"

# Use a specific model
python scripts/chat.py "Explain quantum computing" --model llama-3.3-70b-versatile

# Show token usage statistics
python scripts/chat.py "Write a haiku about code" --show-usage

# Output raw JSON response
python scripts/chat.py "Hello" --json
```

---

## Project Structure

```
workflow-groq-groq-python-chat-completion/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default model and generation parameters
├── src/
│   └── groq_chat/
│       ├── __init__.py
│       ├── client/
│       │   ├── __init__.py
│       │   └── factory.py        # Groq client initialization
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── messages.py       # Message array construction
│       │   └── completion.py     # Chat completion execution
│       └── parsing/
│           ├── __init__.py
│           └── response.py       # Response content and usage extraction
├── scripts/
│   └── chat.py                   # CLI entry point
├── examples/
│   ├── basic_completion.py       # Minimal working example
│   ├── multi_turn_conversation.py # Multi-turn dialogue
│   └── with_parameters.py       # Generation parameter tuning
└── tests/
    ├── test_messages.py          # Message construction tests
    └── test_parsing.py           # Response parsing tests
```

**Why this structure?** The code is organized by responsibility in the workflow pipeline: `client/` handles authentication and initialization, `inference/` handles message construction and API calls, and `parsing/` handles response extraction. This mirrors the four-step execution flow (init → build messages → execute → parse) and makes each step independently testable and reusable.

---

## Configuration

The `config/default.yaml` file sets default parameters. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Groq-hosted model identifier | `llama-3.3-70b-versatile` |
| `temperature` | Sampling randomness (0.0–2.0) | `0.5` |
| `max_tokens` | Maximum tokens to generate | `1024` |
| `top_p` | Nucleus sampling threshold | `1.0` |
| `stop` | Stop sequence(s) to halt generation | `null` |
| `system_prompt` | System message for assistant behavior | `You are a helpful assistant.` |

### Available Models

| Model | Context Window | Notes |
|-------|---------------|-------|
| `llama-3.3-70b-versatile` | 128K | General-purpose, high quality |
| `llama-3.1-8b-instant` | 128K | Faster, lighter |
| `gemma2-9b-it` | 8K | Google's Gemma 2 |
| `meta-llama/llama-4-scout-17b-16e-instruct` | 512K | Llama 4 Scout |
| `meta-llama/llama-4-maverick-17b-128e-instruct` | 256K | Llama 4 Maverick |

See the full list at [console.groq.com/docs/models](https://console.groq.com/docs/models).

---

## Detailed Usage

### Workflow Steps

The chat completion workflow follows four sequential steps:

**Step 1 — Client Initialization:** Create a `Groq` client instance. The API key is read from the `GROQ_API_KEY` environment variable by default, or can be passed explicitly.

**Step 2 — Message Construction:** Build the messages array with `role` and `content` fields. Supported roles are `system` (behavioral instructions), `user` (the prompt), and `assistant` (conversation history).

**Step 3 — Request Execution:** Call `client.chat.completions.create()` with the messages, model, and optional generation parameters. The client handles serialization, HTTPS transport, and automatic retries for transient errors.

**Step 4 — Response Parsing:** Extract the generated text from `response.choices[0].message.content`. Check `finish_reason` to see whether the response was complete (`stop`) or truncated (`length`).

### CLI Options

```
python scripts/chat.py --help

positional arguments:
  prompt                User prompt text

options:
  --config PATH         Path to YAML config file
  --model MODEL         Model identifier
  --system-prompt TEXT   System prompt
  --temperature FLOAT   Sampling temperature (0.0-2.0)
  --max-tokens INT      Maximum tokens to generate
  --top-p FLOAT         Nucleus sampling threshold
  --api-key KEY         Groq API key (or set GROQ_API_KEY)
  --show-usage          Print token usage statistics
  --json                Output full response as JSON
```

### Using as a Library

```python
from groq_chat import create_client, create_chat_completion, extract_content

client = create_client()
messages = [{"role": "user", "content": "Hello!"}]
response = create_chat_completion(client, messages)
print(extract_content(response))
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile src/groq_chat/client/factory.py
python -m py_compile src/groq_chat/inference/completion.py
python -m py_compile src/groq_chat/parsing/response.py
python -m py_compile scripts/chat.py
```

---

## References

- [Groq Python SDK](https://github.com/groq/groq-python) — Official Python client library
- [Groq API Documentation](https://console.groq.com/docs) — API reference and guides
- [Groq Console](https://console.groq.com) — Get API keys and monitor usage
- [Available Models](https://console.groq.com/docs/models) — Supported model list

---

## License

MIT
