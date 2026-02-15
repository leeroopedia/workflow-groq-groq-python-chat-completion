"""
Basic chat completion example.

Demonstrates the simplest possible usage of the Groq chat
completions API: send a single user message and print the response.

Prerequisites:
    export GROQ_API_KEY="your-api-key"
    pip install groq
"""

from groq import Groq

# Step 1: Initialize the client (reads GROQ_API_KEY from environment)
client = Groq()

# Step 2 & 3: Construct messages and execute the request
response = client.chat.completions.create(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain the importance of low latency LLMs"},
    ],
    model="llama-3.3-70b-versatile",
    temperature=0.5,
    max_tokens=1024,
    top_p=1,
)

# Step 4: Parse and print the response
print(response.choices[0].message.content)
