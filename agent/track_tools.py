"""Track playback tools, built on GET /track-data.

A trip's track can be thousands of GPS points. The model never sees them.
Code does every calculation (distance, stops, gaps, lock changes) and the
model gets a short summary. Rule: what code can compute, the LLM should not.

The device IMEI and account id needed for the API come from the raw trip and
are used only inside the tool; they are never sent to the model.
"""

import json
import math
import os
from datetime import datetime, timedelta
from typing import Optional

from langchain.tools import tool
from pydantic import BaseModel, Field

from agent import tools as base
from agent.trip_tools import CLIENT_ID, _parse_ist, find_trip_raw, normalize_trip_id, trip_device, trip_window

TRACK_MAX_HOURS = int(os.getenv("TRACK_MAX_HOURS", "24"))
GAP_MINUTES = 15            # no packet for this long = the device was offline
MAX_REASONABLE_KMPH = 150   # a jump faster than this between two points is a GPS glitch
JITTER_KM = 0.02            # 20 m: a parked truck's GPS wanders; don't count it as travel
FMT = "%Y-%m-%d %H:%M:%S"


def _km(lat1, lon1, lat2, lon2) -> float:
    """Haversine distance in km (not rounded, so many short segments add up correctly)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _fixed(p: dict) -> bool:
    return p.get("gnssFixStatus") == 1 and isinstance(p.get("latitude"), (int, float)) \
        and isinstance(p.get("longitude"), (int, float))


def summarize_track(payload: dict, min_stop_minutes: int = 10, now: Optional[datetime] = None) -> dict:
    """Turn a raw /track-data response into a small summary. Pure function: easy to test."""
    now = now or datetime.now(base.IST).replace(tzinfo=None)
    points = [p for p in (payload.get("data") or []) if _parse_ist(p.get("OtsIst"))]
    points.sort(key=lambda p: p["OtsIst"])
    if not points:
        return {"points": 0, "note": "No GPS data in this time window."}

    # Distance, speed and moving time, from GPS-fixed points only
    fixed = [p for p in points if _fixed(p)]
    distance = moving_hours = 0.0
    for a, b in zip(fixed, fixed[1:]):
        hours = (_parse_ist(b["OtsIst"]) - _parse_ist(a["OtsIst"])).total_seconds() / 3600
        d = _km(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
        if hours > 0 and d / hours > MAX_REASONABLE_KMPH:
            continue  # GPS glitch
        if d < JITTER_KM and (a.get("speed") or 0) < 3 and (b.get("speed") or 0) < 3:
            continue  # parked, GPS wandering
        # The truck moved during this segment (even across a data gap), so its time counts
        # as moving time too; otherwise average speed comes out too high.
        distance += d
        moving_hours += hours

    # Data gaps: device silent for too long
    gaps = []
    for a, b in zip(points, points[1:]):
        minutes = (_parse_ist(b["OtsIst"]) - _parse_ist(a["OtsIst"])).total_seconds() / 60
        if minutes > GAP_MINUTES:
            gaps.append({"from": a["OtsIst"], "to": b["OtsIst"], "minutes": round(minutes)})
    gaps.sort(key=lambda g: g["minutes"], reverse=True)

    # Stops: use the API's own stop list when it has one
    stops = []
    for s in payload.get("stops") or []:
        minutes = round((s.get("durationSec") or 0) / 60)
        stops.append({
            "from": s.get("startIST"), "to": s.get("endIST"), "minutes": minutes,
            "ongoing": bool(s.get("ongoing")),
            "address": s.get("address") or None,
            "latitude": round(s["latitude"], 4) if isinstance(s.get("latitude"), (int, float)) else None,
            "longitude": round(s["longitude"], 4) if isinstance(s.get("longitude"), (int, float)) else None,
        })
    # The API's stop list often has no address; borrow one from a point inside that stop
    for s in stops:
        if not s["address"] and s["from"] and s["to"]:
            s["address"] = next((p["address"] for p in points
                                 if p.get("address") and s["from"] <= p["OtsIst"] <= s["to"]), None)
    long_stops = sorted([s for s in stops if s["minutes"] >= min_stop_minutes],
                        key=lambda s: s["minutes"], reverse=True)

    # Lock state changes along the way
    lock_changes, last_state = [], None
    for p in points:
        state = p.get("deviceStatus")
        if state and last_state and state != last_state:
            lock_changes.append({"time": p["OtsIst"], "from": last_state, "to": state})
        last_state = state or last_state

    batteries = [p["batteryPercentage"] for p in points if isinstance(p.get("batteryPercentage"), (int, float))]
    last = points[-1]
    last_time = _parse_ist(last["OtsIst"])
    last_address = next((p["address"] for p in reversed(points) if p.get("address")), None) \
        or next((s["address"] for s in reversed(stops) if s.get("address")), None)
    speeds = [p["speed"] for p in fixed if isinstance(p.get("speed"), (int, float))]

    return {
        "points": len(points),
        "first_point_ist": points[0]["OtsIst"],
        "last_point_ist": last["OtsIst"],
        "distance_km": round(distance, 1),
        "max_speed_kmph": round(max(speeds), 1) if speeds else None,
        "avg_moving_speed_kmph": round(distance / moving_hours, 1) if moving_hours > 0.05 else None,
        "gps_not_fixed_points": len(points) - len(fixed),
        "stops": {
            "total": len(stops),
            "total_stopped_minutes": sum(s["minutes"] for s in stops),
            f"longer_than_{min_stop_minutes}_min": long_stops[:8],
        },
        "data_gaps": {"count": len(gaps), "longest": gaps[:5]},
        "lock_changes": lock_changes[:10],
        "battery": {"start": batteries[0], "end": batteries[-1], "min": min(batteries)} if batteries else None,
        "latest": {
            "time_ist": last["OtsIst"],
            "minutes_ago": round((now - last_time).total_seconds() / 60) if last_time else None,
            "status": last.get("status"),
            "speed_kmph": last.get("speed"),
            "lock_state": last.get("deviceStatus"),
            "gps_fixed": last.get("gnssFixStatus") == 1,
            "latitude": round(last["latitude"], 4) if _fixed(last) else None,
            "longitude": round(last["longitude"], 4) if _fixed(last) else None,
            "address": last_address,
        },
    }


def fetch_track(imei: str, account: Optional[str], start: datetime, end: datetime) -> dict:
    return base.get_json("/track-data", {
        "startDate": start.strftime(FMT), "endDate": end.strftime(FMT),
        "clientId": CLIENT_ID or None, "imei": imei, "accountId": account,
        "polyline": "false",  # the encoded map line is for the UI, not the model
    })


def _trip_device_or_error(trip_id: str):
    raw, searched_from = find_trip_raw(trip_id)
    if raw is None:
        return None, None, None, json.dumps({"found": False, "searched_from": searched_from})
    imei, account = trip_device(raw)
    if not imei:
        return None, None, None, "Error: this trip has no device attached, so there is no track."
    return raw, imei, account, None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
class TripRouteInput(BaseModel):
    trip_id: str = Field(description="Trip id, with or without the TRIP- prefix")
    min_stop_minutes: int = Field(10, ge=1, le=240, description="Only list stops at least this long")


@tool(args_schema=TripRouteInput)
def get_trip_route(trip_id: str, min_stop_minutes: int = 10) -> str:
    """Summary of the route a trip has taken so far, from its GPS track: distance
    travelled, max and average speed, where and how long it stopped, periods when the
    device sent no data, lock state changes, battery drain and the latest position.
    Use for 'where did it stop', 'how far has it gone', 'was it offline', 'did the
    lock open on the way'. Covers at most the last 24 hours of the trip."""
    try:
        raw, imei, account, early = _trip_device_or_error(trip_id)
        if early:
            return early
        start, end, capped = trip_window(raw, TRACK_MAX_HOURS)
        summary = summarize_track(fetch_track(imei, account, start, end), min_stop_minutes)
    except base.ToolError as e:
        return f"Error: {e}"
    except (KeyError, TypeError, ValueError) as e:
        return f"Error: unexpected API response shape ({e})"
    return json.dumps({
        "trip_id": raw.get("tripId"),
        "window": {"from": start.strftime(FMT), "to": end.strftime(FMT),
                   "note": f"capped to the last {TRACK_MAX_HOURS} hours" if capped else "whole trip"},
        **summary,
    }, ensure_ascii=False)


class PositionAtInput(BaseModel):
    trip_id: str = Field(description="Trip id, with or without the TRIP- prefix")
    time_ist: str = Field(description="IST time, 'YYYY-MM-DD HH:MM'. Use get_current_time for today's date.")


@tool(args_schema=PositionAtInput)
def trip_position_at(trip_id: str, time_ist: str) -> str:
    """Where a trip's truck was at a given time (IST), with its speed and lock state
    then. Use for 'where was trip X at 2 PM'."""
    when = _parse_ist(time_ist.strip()) or _parse_ist(time_ist.strip() + ":00")
    if not when:
        return "Error: use the format 'YYYY-MM-DD HH:MM'"
    try:
        _, imei, account, early = _trip_device_or_error(trip_id)
        if early:
            return early
        payload = fetch_track(imei, account, when - timedelta(minutes=15), when + timedelta(minutes=15))
    except base.ToolError as e:
        return f"Error: {e}"
    points = [p for p in payload.get("data") or [] if _parse_ist(p.get("OtsIst"))]
    if not points:
        return json.dumps({"found": False, "note": "No GPS data within 15 minutes of that time."})
    p = min(points, key=lambda p: abs((_parse_ist(p["OtsIst"]) - when).total_seconds()))
    return json.dumps({
        "trip_id": normalize_trip_id(trip_id), "asked_for": when.strftime(FMT), "closest_point_ist": p["OtsIst"],
        "status": p.get("status"), "speed_kmph": p.get("speed"), "lock_state": p.get("deviceStatus"),
        "gps_fixed": p.get("gnssFixStatus") == 1,
        "latitude": round(p["latitude"], 4) if _fixed(p) else None,
        "longitude": round(p["longitude"], 4) if _fixed(p) else None,
        "address": p.get("address") or None,
    }, ensure_ascii=False)


TRACK_TOOLS = [get_trip_route, trip_position_at]
