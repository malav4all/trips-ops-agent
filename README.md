# Trips Ops Assistant: ask your logistics dashboard in plain language

An AI agent that answers questions about truck trips, e-lock devices and lock security by calling a trips dashboard API.
```

Built with **LangChain v1 agents + middleware**, **FastAPI** and **OpenAI**.

## The problem

Operations teams watch a dashboard with dozens of numbers: trip counts, online and offline devices, sealed and tampered locks, battery, GPS, and hundreds of locations. Answering a simple question like *"are there more tampered locks this week than last week?"* means clicking through filters and doing maths by hand. This agent answers it in one sentence.

## Key design decision: context engineering

The dashboard API returns one large JSON response. In production it is about **120,000 characters (~30,000 tokens)**, mostly an 800+ location heatmap and ~100 hourly trend points.

Sending that to the LLM for every question would be slow, expensive and confusing. So the agent has **6 focused tools** that call the same endpoint but each returns only one slice:

| Tool | Returns | Size sent to the model |
|---|---|---|
| `trip_counts` | trips by status | ~170 chars |
| `device_health` | online/offline, battery, GPS, GSM | ~530 chars |
| `lock_and_alert_status` | sealed, tampered, rope cut, alerts | ~530 chars |
| `activity_trend` | trips per day, busiest hours | ~500 chars |
| `top_locations` | top N sites (max 25) | ~820 chars |
| `search_location` | sites matching a name | small |
| `get_current_time` | today's date in IST | tiny |

That's roughly **150x fewer tokens** per question. A 60-second cache with a lock makes sure parallel tool calls for the same date range share **one** API call.

## How it works

```
User question ─► LLM picks tools ─► ToolLogger middleware ─► tool ─► GET /trips/dashboard
                      ▲                                                     │
                      └──────────── small JSON slice ◄── slice + cache ◄────┘
```

| Middleware | Type | What it does |
|---|---|---|
| `ToolLogger` | custom (`wrap_tool_call`) | Logs each tool call: args, time, and how many characters went to the model |
| `ModelCallLimitMiddleware` | built-in | Max 10 LLM calls per question |
| `ToolCallLimitMiddleware` | built-in | Max 12 tool calls per question, to protect the API |

All tools are **read-only**. The agent cannot change any data.

## Run it (mock API)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY
```

```bash
uvicorn mock_api.main:app --port 8000     # terminal 1: mock trips API
python cli.py                             # terminal 2: chat
```

Or run the agent as an API: `uvicorn server:app --port 8001`, then `POST /chat` with `{"message": "..."}`.

The mock API returns **exactly the same response shape** as the real dashboard, with invented sites and generated trips (fixed seed, dated relative to now). It follows the same counting rules: device and lock numbers cover live trips (active + created), and the lock summary also includes completed trips.

### Try these questions
1. Single-tool questions

Trip counts

How many trips were created today?
How many trips were completed yesterday?
How many trips were cancelled this week?

Device health

How many devices are offline right now?
How many devices have battery below 25%?
How many devices don't have a GPS fix?
How many trucks are moving right now, and how many are halted?

Locks and security

How many locks are sealed and how many are unsealed?
Were there any rope cuts or tampering this week?
How many locks reached the centre this week?

Trend

What was the busiest hour yesterday?
Which day this week had the most trips?
What was today's peak?

Locations

What are the top 5 locations by trips this week?
How many trips came from Kolkata this week?
Which locations have high density?
2. Multi-tool questions
Give me today's full status: trips, offline devices and tampered locks.
Summarise this week's trips and device health.
Show the top 3 locations, and tell me if there are any lock problems.
Give me a daily operations report for today.
3. Comparison and reasoning
Compare trips in the last 3 days with the 3 days before that. Did they go up or down?
Compare offline devices today with yesterday.
What percentage of devices are offline? Is that high?
Is it a concern that so many locks are unsealed?
4. Follow-up (memory test)

Ask these one after another:

How many trips were created this week?
How many of them were completed?
What about last week?

## Tests

```bash
pytest -q
```

10 offline tests (no API key, no server): mock data consistency, date validation, every tool, top-N capping, caching, one API call for parallel tools, readable errors, the call limit, and the `/chat` endpoint. A fake model plays the LLM.

## Project structure

```
mock_api/
  data.py        fake trips generator (invented sites)
  main.py        GET /trips/dashboard with the real response shape
agent/
  tools.py       6 sliced tools + cache + auth from env
  middleware.py  ToolLogger
  agent.py       create_agent with domain system prompt and limits
cli.py           terminal chat
server.py        agent behind POST /chat
tests/           offline tests
```

## Connecting to a real API (only with permission)

The code can point at a real backend through `.env`:

```
API_BASE_URL=https://your-real-api
API_TOKEN=...
```

Before doing this:
- **Get approval.** Trip data (site names, locations) will be sent to the LLM provider.
- **Never commit `.env`** or paste tokens anywhere. `.gitignore` already excludes it.
- Tokens may expire quickly; a 401 error from a tool means the token needs refreshing.
- Keep it read-only. Don't add tools that write data without a human-approval middleware.

## What I learned

- A large API response is a context problem, not just a data problem. Slicing it per tool made answers cheaper, faster and more accurate.
- Parallel tool calls need shared caching, or one question becomes several identical API calls.
- Domain notes in the system prompt (what "sealed" or "LBS" means) matter as much as the tools.

## Next steps

- [ ] RAG over SOP documents ("what should we do when a rope is cut?")
- [ ] Per-trip tools once a trip-details endpoint is available
- [ ] Streamlit UI with charts for the trend
- [ ] `SummarizationMiddleware` for long conversations
