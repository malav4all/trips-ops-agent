"""The trips agent as an HTTP API.

    1. Start the mock API:   uvicorn mock_api.main:app --port 8000
    2. Start this server:    uvicorn server:app --port 8001
    3. Open http://localhost:8001/docs and try POST /chat or POST /trip-check
"""

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from agent.agent import build_agent  # noqa: E402
from agent.reports import TripCheck, trip_check_format  # noqa: E402

app = FastAPI(title="Trips Ops Assistant", version="1.0")


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, examples=["How many trips were created today?"])
    history: list[ChatTurn] = Field(default_factory=list, description="Earlier turns, oldest first")


class ChatResponse(BaseModel):
    answer: str
    tool_calls: list[dict]


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    events: list[dict] = []  # fresh per request, so users never see each other's tool calls
    agent = build_agent(on_tool_event=events.append)
    messages = [t.model_dump() for t in req.history] + [{"role": "user", "content": req.message}]
    result = agent.invoke({"messages": messages})
    return ChatResponse(answer=result["messages"][-1].content, tool_calls=events)


class TripCheckRequest(BaseModel):
    trip_id: str = Field(min_length=3, examples=["TRIP-26010112000001"])


class TripCheckResponse(BaseModel):
    check: TripCheck
    tool_calls: list[dict]


@app.post("/trip-check", response_model=TripCheckResponse)
def trip_check(req: TripCheckRequest):
    """Structured output: the same agent, but the answer is a TripCheck object
    (fixed fields like needs_attention and severity) instead of free text."""
    events: list[dict] = []
    agent = build_agent(on_tool_event=events.append, response_format=trip_check_format())
    result = agent.invoke({"messages": [{
        "role": "user",
        "content": (f"Check the health of trip {req.trip_id}. Use get_trip for its live status and "
                    "get_trip_alerts for critical alerts, then fill the TripCheck."),
    }]})
    check = result.get("structured_response")
    if check is None:
        raise HTTPException(status_code=502, detail="The model did not return a TripCheck")
    return TripCheckResponse(check=check, tool_calls=events)
