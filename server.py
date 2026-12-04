from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI  
from pydantic import BaseModel, Field 

from agent.agent import build_agent 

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
