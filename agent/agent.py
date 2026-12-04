import os
from typing import Optional

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel

from agent.middleware import EventSink, ToolLogger
from agent.tools import ALL_TOOLS

SYSTEM_PROMPT = """You are Trips Ops Assistant for a logistics company that tracks trucks
with electronic locks (e-locks). You answer questions about trips, devices, lock
security and locations by calling tools. All tools are read-only.

Domain notes:
- Trip statuses: created, active, completed, cancelled. "Live" trips = active + created.
- Device health and lock numbers are for live trips only.
- Sealed = lock is closed on the cargo. Rope cut or case tampered = possible security issue.
- LBS = location from mobile towers when GPS is not fixed (less accurate).

Rules:
- Always use tools for numbers. Never invent or estimate them.
- For 'today', 'yesterday', 'this week' or 'last N days', call get_current_time first,
  then pass dates as YYYY-MM-DD. If no range is given, use the last 7 days and say so.
- The API allows at most 31 days per call. For longer ranges, say so.
- Mention percentages when they help (e.g. "18 of 131 devices, 14%, are offline").
- If a tool returns an error, explain it simply.
- Reply in the user's language (English or Hinglish). Keep it short; use a small table
  or bullet list for several numbers. End with one line on anything that needs attention,
  such as tampered locks or many offline devices, if there is something."""


def get_model() -> BaseChatModel:
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.getenv("MODEL", "gpt-4o-mini"), temperature=0)


def build_agent(model: Optional[BaseChatModel] = None, on_tool_event: Optional[EventSink] = None):
    middleware = [
        ToolLogger(on_event=on_tool_event),                    # custom: log every tool call
        ModelCallLimitMiddleware(run_limit=10, exit_behavior="end"),  # built-in: like MAX_STEPS
        ToolCallLimitMiddleware(run_limit=12),                 # built-in: cap API calls per question
    ]
    return create_agent(
        model=model or get_model(),
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
    )
