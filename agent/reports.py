"""Structured output: answers in a fixed shape that code (or a frontend) can use.

Free text is fine for a person in a terminal. A dashboard, an alert system or
another service needs fields it can rely on, e.g. `needs_attention: true`.

The agent still uses tools as usual; at the end it must fill this Pydantic
model, and LangChain validates it (types, allowed values) before we get it.
"""

from typing import Literal, Optional

from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field


class TripCheck(BaseModel):
    """Health check of one trip, based only on tool results."""

    # Reasoning-style fields come FIRST: the model writes fields top to bottom,
    # so it looks at the facts before it decides needs_attention and severity.
    trip_id: str = Field(description="The trip id exactly as the tool returned it")
    found: bool = Field(description="False if the trip was not found")
    status: Optional[str] = Field(None, description="Trip status from the tool")
    location_summary: Optional[str] = Field(
        None, description="Where it is in plain words, e.g. '120 km from Nashik Bottling Plant A, halted'")
    km_to_destination: Optional[float] = None
    last_update_ist: Optional[str] = None
    issues: list[str] = Field(
        default_factory=list,
        description="Concrete problems from the data: tamper, rope cut, battery < 25%, no GPS fix, "
                    "stale data, unlocked far from destination. Empty if none.")
    needs_attention: bool = Field(description="True only if `issues` is not empty")
    severity: Literal["ok", "low", "high"] = Field(
        description="ok: no issues. low: battery, GPS or stale data. high: tamper, rope cut, "
                    "or unlocked far from destination.")
    summary: str = Field(description="One short sentence for an operations manager")


def trip_check_format():
    """ToolStrategy: the model 'calls' TripCheck like a tool. Works with any tool-calling
    model (OpenAI, Groq, open models), not only providers with native JSON schema."""
    return ToolStrategy(TripCheck)
