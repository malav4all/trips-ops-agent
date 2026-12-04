import os

from dotenv import load_dotenv

load_dotenv()

from agent.agent import build_agent  
from agent.tools import API_BASE_URL  


def print_tool_event(event: dict) -> None:
    print(f"  🔧 {event['tool']}({event['args']})  [{event['ms']} ms, {event['chars']} chars to the model]")


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return

    agent = build_agent(on_tool_event=print_tool_event)
    history = []  # the agent is stateless, so we keep the conversation ourselves

    print(f"Trips Ops Assistant (API: {API_BASE_URL}). Type 'exit' to quit.")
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
