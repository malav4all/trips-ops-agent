"""Custom middleware: plug-ins that hook into the agent loop."""

import re
import time
from typing import Callable, Optional

from langchain.agents.middleware import AgentMiddleware

EventSink = Callable[[dict], None]

# Patterns that must never reach the model, whatever tool returns them.
SECRET_PATTERNS = [
    (re.compile(r'"(dynamicPassword|password|passcode|otp|token|authorization)"\s*:\s*"[^"]*"', re.I),
     r'"\1": "[REDACTED]"'),
    (re.compile(r"(?<![\dA-Za-z])89\d{16,18}[0-9A-Fa-f]?(?![\dA-Za-z])"), "[ICCID]"),  # SIM card numbers (may end in a hex digit)
    (re.compile(r"(?<![\d.])(?:\+?91[- ]?)?[6-9]\d{9}(?![\d.])"), "[PHONE]"),  # Indian mobile numbers
    (re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"), "Bearer [REDACTED]"),
]


class RedactSecrets(AgentMiddleware):
    """wrap_tool_call: a second safety layer.

    The first layer is TripSummary, which only copies allow-listed fields. This one
    scans EVERY tool result for secret-looking text (passwords, phone numbers, SIM ids,
    tokens) and masks it, in case a future tool forgets to filter. Defense in depth.
    """

    def __init__(self, on_redact: Optional[Callable[[str, int], None]] = None):
        super().__init__()
        self.on_redact = on_redact or (lambda tool, count: None)

    def wrap_tool_call(self, request, handler):
        result = handler(request)
        content = getattr(result, "content", None)
        if not isinstance(content, str):
            return result

        total = 0
        for pattern, replacement in SECRET_PATTERNS:
            content, n = pattern.subn(replacement, content)
            total += n
        if total == 0:
            return result

        self.on_redact(request.tool_call["name"], total)
        return result.model_copy(update={"content": content})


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
