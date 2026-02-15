"""
Chat completion with generation parameters.

Demonstrates how to control the model's output behavior
using temperature, max_tokens, top_p, and stop sequences.

Prerequisites:
    export GROQ_API_KEY="your-api-key"
    pip install groq
"""

from groq import Groq

client = Groq()

# Low temperature for deterministic output
print("=== Low temperature (0.1) - Deterministic ===")
response = client.chat.completions.create(
    messages=[{"role": "user", "content": "What is 2 + 2?"}],
    model="llama-3.3-70b-versatile",
    temperature=0.1,
    max_tokens=50,
)
print(response.choices[0].message.content)

# High temperature for creative output
print("\n=== High temperature (1.5) - Creative ===")
response = client.chat.completions.create(
    messages=[{"role": "user", "content": "Write a one-line joke about programming."}],
    model="llama-3.3-70b-versatile",
    temperature=1.5,
    max_tokens=100,
)
print(response.choices[0].message.content)

# Using stop sequences
print("\n=== With stop sequence ===")
response = client.chat.completions.create(
    messages=[{"role": "user", "content": "Count from 1 to 10, one number per line."}],
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=200,
    stop=["6"],  # Stop when the model outputs "6"
)
print(response.choices[0].message.content)

# Print usage statistics
print("\n=== Token Usage ===")
if response.usage:
    print(f"Prompt tokens:     {response.usage.prompt_tokens}")
    print(f"Completion tokens: {response.usage.completion_tokens}")
    print(f"Total tokens:      {response.usage.total_tokens}")
print(f"Finish reason:     {response.choices[0].finish_reason}")
