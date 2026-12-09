"""Tools for the trips agent.

The dashboard API returns ONE big response (the real one has 800+ heatmap
locations and ~100 trend points). Sending all of that to the LLM on every
question would be slow, costly and confusing. So each tool calls the same
endpoint but returns only the slice the question needs. That's context
engineering.

All tools are read-only.
"""

import json
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Literal, Optional
from zoneinfo import ZoneInfo

import httpx
from langchain.tools import tool

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_TOKEN = os.getenv("API_TOKEN", "")  # only needed for the real API; never hardcode it
IST = ZoneInfo("Asia/Kolkata")
CACHE_SECONDS = 60


def _headers() -> dict:
    return {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}


# One shared HTTP client. Tests swap this for FastAPI's TestClient.
api: httpx.Client = httpx.Client(base_url=API_BASE_URL, timeout=30, headers=_headers())

_cache: dict[tuple[str, str], tuple[float, dict]] = {}
_locks: dict[tuple[str, str], threading.Lock] = defaultdict(threading.Lock)
_locks_guard = threading.Lock()


class ToolError(Exception):
    pass


def _to_api_dt(value: str, end_of_day: bool) -> str:
    """'2026-12-04' -> '2026-12-04 00:00:00' (or 23:59:59). Full timestamps pass through."""
    value = value.strip().replace("T", " ")
    if len(value) == 10:
        return f"{value} {'23:59:59' if end_of_day else '00:00:00'}"
    return value


def fetch_dashboard(from_date: str, to_date: str) -> dict:
    """Call /trips/dashboard once per date range; reuse the result for 60s.

    The agent may run several tools in parallel. There is one lock PER date range:
    tools asking for the same range wait for one shared API call, while different
    ranges (e.g. today vs yesterday) are fetched at the same time.
    """
    key = (_to_api_dt(from_date, False), _to_api_dt(to_date, True))
    with _locks_guard:
        lock = _locks[key]
    with lock:
        return _fetch_locked(key)


def _fetch_locked(key: tuple[str, str]) -> dict:
    cached = _cache.get(key)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]

    try:
        response = api.get("/trips/dashboard", params={"fromDate": key[0], "toDate": key[1]})
    except httpx.HTTPError as e:
        raise ToolError(f"API not reachable ({type(e).__name__}). Is the API running?")
    if response.status_code == 401:
        raise ToolError("API says 401 Unauthorized: the API_TOKEN is missing or expired.")
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ToolError(f"API error {response.status_code}: {detail}")

    data = response.json()
    _cache[key] = (time.time(), data)
    return data


def get_json(path: str, params: dict) -> dict:
    """GET any endpoint with the shared client; errors become ToolError with a readable message."""
    params = {k: v for k, v in params.items() if v is not None}
    try:
        response = api.get(path, params=params)
    except httpx.HTTPError as e:
        raise ToolError(f"API not reachable ({type(e).__name__}). Is the API running?")
    if response.status_code == 401:
        raise ToolError("API says 401 Unauthorized: the API_TOKEN is missing or expired.")
    if response.status_code >= 400:
        try:
            body = response.json()
            detail = body.get("detail") or body.get("message") or response.text
        except ValueError:
            detail = response.text
        raise ToolError(f"API error {response.status_code}: {detail}")
    return response.json()


def _run(from_date: str, to_date: str, pick) -> str:
    """Fetch, keep only what `pick` returns, and always give the model readable text."""
    try:
        data = fetch_dashboard(from_date, to_date)
        result = pick(data)
    except ToolError as e:
        return f"Error: {e}"
    except (KeyError, TypeError) as e:
        return f"Error: unexpected API response shape ({e})"
    result = {"range": {"from": _to_api_dt(from_date, False), "to": _to_api_dt(to_date, True)}, **result}
    return json.dumps(result, ensure_ascii=False)


@tool
def get_current_time() -> str:
    """Current date and time in India (IST). Call this first for any question about
    'today', 'yesterday', 'this week', 'last N days' or 'right now'."""
    now = datetime.now(IST)
    return json.dumps({
        "now": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": now.strftime("%A"),
        "today": now.strftime("%Y-%m-%d"),
        "yesterday": (now - timedelta(days=1)).strftime("%Y-%m-%d"),
        "last_7_days_from": (now - timedelta(days=6)).strftime("%Y-%m-%d"),
    })


@tool
def trip_counts(from_date: str, to_date: str) -> str:
    """Number of trips by status (active, created, completed, cancelled, total)
    created between from_date and to_date (YYYY-MM-DD, inclusive)."""
    return _run(from_date, to_date, lambda d: {"tripCounts": d["tripCounts"]})


@tool
def device_health(from_date: str, to_date: str) -> str:
    """Health of e-lock devices on live trips (active + created): online/offline,
    moving vs halted, how long devices have been offline, battery levels,
    GPS fix, GSM signal and location type (GPS / LBS cell-tower / out of reach)."""
    keys = ["online", "offline", "battery", "gpsSignal", "gsmStatus", "locationType"]
    return _run(from_date, to_date, lambda d: {k: d[k] for k in keys})


@tool
def lock_and_alert_status(from_date: str, to_date: str) -> str:
    """Security status of e-locks on live trips: sealed vs unsealed, alerts,
    and lock states such as rope cut or case tampered. Also includes the
    summary of locks that reached the centre or were opened for exam."""
    def pick(d):
        distribution = [x for x in d["alerts"]["lockAlertDistribution"] if x["count"] > 0]
        return {
            "alerts": {"withAlerts": d["alerts"]["withAlerts"], "withoutAlerts": d["alerts"]["withoutAlerts"]},
            "lockStatus": d["lockStatus"],
            "lockStates": {x["label"]: x["count"] for x in distribution},
            "tamperedOrCut": sum(x["count"] for x in distribution
                                 if "tamper" in x["key"] or x["key"] == "rope_cut"),
            "summary": d["summary"],
        }
    return _run(from_date, to_date, pick)


@tool
def activity_trend(from_date: str, to_date: str) -> str:
    """How trip activity changed over time: trips per day, the busiest hours,
    and today's peak. Use for 'busiest day', 'peak time', 'trend', 'compare days'."""
    def pick(d):
        points = d["liveOperationsTrend"]["data"]
        per_day = defaultdict(int)
        for p in points:
            per_day[p["time"][:10]] += p["activeTrips"]
        busiest = sorted(points, key=lambda p: p["activeTrips"], reverse=True)[:5]
        return {
            "peakToday": d["liveOperationsTrend"]["peakToday"],
            "tripsPerDay": dict(sorted(per_day.items())),
            "busiestHours": [{"hour": p["time"][:13].replace("T", " ") + ":00",
                              "activeTrips": p["activeTrips"]} for p in busiest],
        }
    return _run(from_date, to_date, pick)


@tool
def top_locations(
    from_date: str,
    to_date: str,
    top_n: int = 10,
    density: Optional[Literal["high", "medium", "low"]] = None,
) -> str:
    """Locations with the most trips, from the heatmap. Returns at most top_n
    (default 10, max 25). Optionally filter by density (high / medium / low)."""
    def pick(d):
        sites = d["heatmap"]
        if density:
            sites = [s for s in sites if s["density"] == density]
        sites = sorted(sites, key=lambda s: s["tripCount"], reverse=True)
        n = max(1, min(top_n, 25))
        return {
            "totalLocations": len(sites),
            "top": [{"name": s["name"].strip(), "tripCount": s["tripCount"], "density": s["density"]}
                    for s in sites[:n]],
        }
    return _run(from_date, to_date, pick)


@tool
def search_location(name_contains: str, from_date: str, to_date: str) -> str:
    """Find LOCATIONS (sites) whose name contains some text (case-insensitive),
    e.g. 'Kolkata' or 'Dairy', with their trip counts. Only for place names:
    it cannot look up a trip id or a vehicle number."""
    def pick(d):
        q = name_contains.lower().strip()
        matches = [s for s in d["heatmap"] if q in s["name"].lower()]
        matches.sort(key=lambda s: s["tripCount"], reverse=True)
        return {
            "matches": len(matches),
            "totalTrips": sum(s["tripCount"] for s in matches),
            "locations": [{"name": s["name"].strip(), "tripCount": s["tripCount"]} for s in matches[:25]],
        }
    return _run(from_date, to_date, pick)


ALL_TOOLS = [get_current_time, trip_counts, device_health, lock_and_alert_status,
             activity_trend, top_locations, search_location]
