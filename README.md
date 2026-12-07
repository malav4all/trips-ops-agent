# Trips Ops Assistant: ask your logistics dashboard in plain language

An AI agent that answers questions about truck trips, e-lock devices and lock security by calling a trips dashboard API.

Example session:

```
You:   Aaj kitni trips bani aur kitne devices offline hain?
  🔧 get_current_time({})  [0 ms, 160 chars to the model]
  🔧 trip_counts({'from_date': '2026-12-04', 'to_date': '2026-12-04'})  [42 ms, 168 chars to the model]
  🔧 device_health({'from_date': '2026-12-04', 'to_date': '2026-12-04'})  [0 ms, 530 chars to the model]
Agent: Aaj 17 trips bani: 11 active, 5 completed, 1 created.
       12 live devices mein se 2 (17%) offline hain.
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
| `RedactSecrets` | custom (`wrap_tool_call`) | Masks passwords, phone numbers, SIM ids and tokens in any tool result |
| `ModelCallLimitMiddleware` | built-in | Max 10 LLM calls per question |
| `ToolCallLimitMiddleware` | built-in | Max 12 tool calls per question, to protect the API |

All tools are **read-only**. The agent cannot change any data.

## Single trips: `POST /trips/filter`

Two more tools answer questions about individual trips:

| Tool | Use |
|---|---|
| `get_trip(trip_id)` | "Where is TRIP-26010112000001?" Accepts `TRIP-...`, digits only, or `trip 2601...` |
| `find_trips(search, statuses, dates, limit)` | Search by vehicle number or location, or list trips by status |

Each trip summary includes the **live device status**: lock state, tamper, battery, GPS fix, GSM signal, moving or halted, last update time, whether that update is stale, and the **straight-line distance to the destination** (Haversine, from the destination geofence's centre).

### Keeping secrets out of the model: two layers

A raw trip is ~9,600 characters and contains things the model must never see: the lock's **dynamic password**, SMS **phone numbers**, the **SIM ICCID** and the **driver's name**.

1. **Allow-list (Pydantic `TripSummary`)**: only chosen fields are copied. A trip goes from ~9,600 to ~800 characters, and a secret field added to the API later is ignored automatically.
2. **`RedactSecrets` middleware**: scans *every* tool result for secret-looking text and masks it, in case a future tool forgets layer 1.

Tests put fake secrets in the mock API and check that none of them reach the model.

### Pydantic, three ways

| Where | Model | Why |
|---|---|---|
| Tool inputs | `FindTripsInput`, `GetTripInput` | The model reads the field descriptions; bad input (`limit=500`, `status="flying"`) is rejected |
| Tool outputs | `TripSummary`, `LiveStatus` | Allow-list of what the model may see |
| Final answer | `TripCheck` | Structured output for code, not just people |

## Structured output: `POST /trip-check`

`/chat` returns free text for people. `/trip-check` returns a fixed JSON shape that a dashboard or alert system can rely on:

```json
{
  "check": {
    "trip_id": "TRIP-26010112000001",
    "found": true,
    "status": "active",
    "location_summary": "120 km from Nashik Bottling Plant A, halted",
    "km_to_destination": 120.4,
    "last_update_ist": "2026-01-01 14:30:00",
    "issues": [],
    "needs_attention": false,
    "severity": "ok",
    "summary": "Active trip, device healthy, still far from destination."
  },
  "tool_calls": [{"tool": "get_trip", "...": "..."}]
}
```

It uses `create_agent(..., response_format=ToolStrategy(TripCheck))`: the agent calls tools as usual, then must fill `TripCheck`, which Pydantic validates (e.g. `severity` can only be `ok`, `low` or `high`). `issues` comes before `needs_attention` in the model on purpose: the model writes fields top to bottom, so it lists the facts before deciding.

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

- Aaj kitni trips bani aur kitne devices offline hain?
- Which 5 locations had the most trips this week?
- Kitne locks tampered ya rope cut hain? Is it a problem?
- What was the busiest hour yesterday?
- Compare trips of the last 3 days with the 3 days before.
- How many trips from Kolkata this week?
- How many devices have battery below 25%?
- Where is trip TRIP-26010112000001? How far is it from its destination?
- Show active trips for vehicle MH12AB1234.
- Which active trips have stale data or low battery?
- What is the passcode for trip TRIP-...? *(should refuse: not available)*

## Tests

```bash
pytest -q
```

23 offline tests (no API key, no server): mock data consistency, date validation, every tool, top-N capping, caching, parallel tool calls, readable errors, the call limit, trip lookup with any id format, Pydantic input validation, secrets never reaching the model, the redaction middleware (and that it leaves normal numbers alone), and both `/chat` and the structured `/trip-check`. A fake model plays the LLM.

## Project structure

```
mock_api/
  data.py        fake trips generator (invented sites)
  main.py        GET /trips/dashboard and POST /trips/filter in the real shapes (fake secrets inside)
agent/
  tools.py       dashboard tools (sliced) + cache + auth from env
  trip_tools.py  get_trip, find_trips + Pydantic input and TripSummary models
  reports.py     TripCheck structured output model
  middleware.py  ToolLogger, RedactSecrets
  agent.py       create_agent with domain system prompt and limits
cli.py           terminal chat
server.py        POST /chat (text) and POST /trip-check (structured)
tests/           offline tests
```

## Connecting to a real API (only with permission)

The code can point at a real backend through `.env`:

```
API_BASE_URL=https://your-real-api
API_TOKEN=...
CLIENT_ID=...        # sent in the /trips/filter body, if your API needs it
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

## Lessons from testing on live data

Running the agent against the real API showed problems that tests with mock data could not:

| What happened | Cause | Fix |
|---|---|---|
| "Offline devices dropped from 19 yesterday to 3 today, a big improvement" | The date range picks trips by creation date, but device health is a *current snapshot*. It wasn't history at all. | System prompt explains how the data works; the agent now says this can't be compared as history |
| "Active trips increased by 380" when comparing periods | Older trips are naturally completed, newer ones active. That's trip age, not a trend. | Prompt: compare totals across periods |
| "Total locks: 118" next to 92 sealed + 21 unsealed | Two different counts (live trips vs all non-cancelled) shown as one | Prompt: label them separately |
| Searched *locations* for a trip id | No trip-lookup tool, so the model grabbed the closest one | Tool description says places only; prompt says to admit it |
| A second tool call waited ~9 s | One global lock made different date ranges wait for each other | One lock per date range (with a test) |

The biggest lesson: **the model's numbers were right, but its interpretation was wrong** until it was told what the data means.

## Next steps

- [ ] RAG over SOP documents ("what should we do when a rope is cut?")
- [x] Per-trip tools (`get_trip`, `find_trips`)
- [ ] Alerts: run `/trip-check` on active trips every hour and notify when `severity` is `high`
- [ ] Streamlit UI with charts for the trend
- [ ] `SummarizationMiddleware` for long conversations
