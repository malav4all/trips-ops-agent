"""Custom middleware: plug-ins that hook into the agent loop."""

import time
from typing import Callable, Optional

from langchain.agents.middleware import AgentMiddleware

EventSink = Callable[[dict], None]


class ToolLogger(AgentMiddleware):
    """wrap_tool_call: records every tool call with its args, a short result and duration."""

    def __init__(self, on_event: Optional[EventSink] = None):
        super().__init__()
        self.on_event = on_event or (lambda event: None)

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        start = time.perf_counter()
        result = handler(request)  # the real tool runs here
        ms = round((time.perf_counter() - start) * 1000)

        content = getattr(result, "content", str(result))
        self.on_event({
            "tool": call["name"],
            "args": call["args"],
            "result": content if len(content) <= 300 else content[:300] + "...",
            "chars": len(content),
            "ms": ms,
        })
        return result
