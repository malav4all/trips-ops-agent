"""Chat with the trips agent in your terminal.

    1. Start the mock API:   uvicorn mock_api.main:app --port 8000
    2. In another terminal:  python cli.py
"""

import os

try:
    import readline  # noqa: F401  arrow keys and history in input() on Mac/Linux
except ImportError:
    pass

from dotenv import load_dotenv

load_dotenv()

from agent.agent import build_agent  # noqa: E402  (after load_dotenv, so env vars are set)
from agent.tools import API_BASE_URL  # noqa: E402


def print_tool_event(event: dict) -> None:
    print(f"  🔧 {event['tool']}({event['args']})  [{event['ms']} ms, {event['chars']} chars to the model]")


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return

    agent = build_agent(on_tool_event=print_tool_event)
    history = []  # the agent is stateless, so we keep the conversation ourselves

    print(f"Trips Ops Assistant (API: {API_BASE_URL}). Type 'exit' to quit.")
    print("Try: Aaj kitni trips bani aur kitne devices offline hain?\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        history.append({"role": "user", "content": question})
        result = agent.invoke({"messages": history})
        history = result["messages"]
        print(f"\nAgent: {history[-1].content}\n")


if __name__ == "__main__":
    main()
