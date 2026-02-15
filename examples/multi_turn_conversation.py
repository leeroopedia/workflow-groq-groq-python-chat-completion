"""
Multi-turn conversation example.

Demonstrates maintaining conversation history across
multiple chat completion calls for contextual follow-ups.

Prerequisites:
    export GROQ_API_KEY="your-api-key"
    pip install groq
"""

from groq import Groq

client = Groq()

# Maintain a running conversation history
messages = [
    {"role": "system", "content": "You are a knowledgeable science tutor."},
]


def chat(user_input: str) -> str:
    """Send a message and return the assistant's response."""
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        messages=messages,
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        max_tokens=1024,
    )

    assistant_message = response.choices[0].message.content
    messages.append({"role": "assistant", "content": assistant_message})
    return assistant_message


# First turn
print("User: What is photosynthesis?")
print(f"Assistant: {chat('What is photosynthesis?')}\n")

# Follow-up (the model remembers the context)
print("User: What are the two main stages?")
print(f"Assistant: {chat('What are the two main stages?')}\n")

# Another follow-up
print("User: Which stage produces oxygen?")
print(f"Assistant: {chat('Which stage produces oxygen?')}")
