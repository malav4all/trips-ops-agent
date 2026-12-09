"""Tools for single trips, built on POST /trips/filter.

One raw trip from the API is ~650 lines of JSON: geofence polygons, template
settings, alert config... and secrets (the lock's dynamic password, SMS phone
numbers, SIM ICCID, driver name). The model needs none of that.

So every raw trip goes through `TripSummary.from_api`, a Pydantic model that
copies ONLY the fields we chose. Anything not copied, including every secret,
can never reach the model. This is "allow-list" data minimization: safer than
trying to delete bad fields, because a new secret field added to the API later
is ignored automatically.

Pydantic is used twice here:
  - input schemas (FindTripsInput, GetTripInput): what the model may send
  - output model (TripSummary): what the model may see
"""

import json
import math
import os
from datetime import datetime, timedelta
from typing import Literal, Optional

import httpx
from langchain.tools import tool
from pydantic import BaseModel, Field

from agent import tools as base  # shared HTTP client, time zone and errors

CLIENT_ID = os.getenv("CLIENT_ID", "")
TripStatus = Literal["created", "active", "completed", "cancelled"]
ALL_STATUSES = ["created", "active", "completed", "cancelled"]
STALE_AFTER_MINUTES = 30


# ---------------------------------------------------------------------------
# Output models: the ONLY trip data the model ever sees
# ---------------------------------------------------------------------------
class LiveStatus(BaseModel):
    last_update_ist: Optional[str] = None
    minutes_since_update: Optional[int] = None
    data_is_stale: Optional[bool] = Field(None, description=f"No update for over {STALE_AFTER_MINUTES} min")
    packet_status: Optional[str] = None
    lock_state: Optional[str] = None
    tampered: Optional[bool] = None
    battery_pct: Optional[int] = None
    gps_fixed: Optional[bool] = None
    satellites: Optional[int] = None
    gsm_signal: Optional[int] = Field(None, description="0-31, higher is better")
    moving: Optional[bool] = None
    speed_kmph: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    km_to_destination: Optional[float] = Field(None, description="Straight-line distance")


class TripSummary(BaseModel):
    trip_id: str
    status: Optional[str] = None
    trip_type: Optional[str] = None
    account: Optional[str] = None
    created_at_ist: Optional[str] = None
    source: Optional[str] = None
    destination: Optional[str] = None
    vehicle_number: Optional[str] = None
    vehicle_type: Optional[str] = None
    reached_destination: Optional[str] = None
    unlocked_for_exam: Optional[str] = None
    live: Optional[LiveStatus] = None

    @classmethod
    def from_api(cls, raw: dict, now: Optional[datetime] = None) -> "TripSummary":
        """Copy only allow-listed fields. Everything else, secrets included, is dropped."""
        now = now or datetime.now(base.IST).replace(tzinfo=None)
        locations = raw.get("locations") or {}
        track = raw.get("trackData") or {}
        vehicle = raw.get("vehicleInformation") or {}
        account = raw.get("tripAccountDetail") or raw.get("accountDetail") or {}
        created = ((raw.get("timestamps") or {}).get("create") or {}).get("timestamp")

        live = None
        if track:
            last = _parse_ist(track.get("OtsIst"))
            minutes = int((now - last).total_seconds() // 60) if last else None
            lat, lon = track.get("latitude"), track.get("longitude")
            dest_centre = _geofence_centre((locations.get("destination") or {}).get("geofenceData"))
            live = LiveStatus(
                last_update_ist=track.get("OtsIst"),
                minutes_since_update=minutes,
                data_is_stale=None if minutes is None else minutes > STALE_AFTER_MINUTES,
                packet_status=track.get("packetStatus"),
                lock_state=track.get("deviceStatus"),
                tampered=None if track.get("tamperValue") is None else track.get("tamperValue") != 0,
                battery_pct=track.get("batteryPercentage"),
                gps_fixed=None if track.get("gnssFixStatus") is None else track.get("gnssFixStatus") == 1,
                satellites=track.get("satelliteUsed"),
                gsm_signal=track.get("signalStrength"),
                moving=None if track.get("motion") is None else track.get("motion") == 1,
                speed_kmph=track.get("speed"),
                latitude=round(lat, 4) if isinstance(lat, (int, float)) else None,
                longitude=round(lon, 4) if isinstance(lon, (int, float)) else None,
                km_to_destination=(_km(lat, lon, *dest_centre)
                                   if dest_centre and isinstance(lat, (int, float)) and isinstance(lon, (int, float))
                                   else None),
            )

        return cls(
            trip_id=raw.get("tripId", "unknown"),
            status=raw.get("status"),
            trip_type=raw.get("tripType"),
            account=account.get("accountName"),
            created_at_ist=created,
            source=(locations.get("source") or {}).get("locationName"),
            destination=(locations.get("destination") or {}).get("locationName"),
            vehicle_number=vehicle.get("vehicleNumber"),
            vehicle_type=vehicle.get("vehicleType"),
            reached_destination=raw.get("reachedAt"),
            unlocked_for_exam=raw.get("unlockedForExam"),
            live=live,
        )


def _parse_ist(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _geofence_centre(geofence: Optional[dict]) -> Optional[tuple[float, float]]:
    """Average of the polygon points -> (lat, lon). GeoJSON stores [lon, lat]."""
    try:
        ring = geofence["features"][0]["geometry"]["coordinates"][0][:-1]  # last point repeats the first
        lon = sum(p[0] for p in ring) / len(ring)
        lat = sum(p[1] for p in ring) / len(ring)
        return lat, lon
    except (KeyError, IndexError, TypeError, ZeroDivisionError):
        return None


def _km(lat1, lon1, lat2, lon2) -> float:
    """Haversine: straight-line distance on Earth in km."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(a)), 1)


# ---------------------------------------------------------------------------
# Calling POST /trips/filter
# ---------------------------------------------------------------------------
def _default_range(from_date: Optional[str], to_date: Optional[str], days: int) -> tuple[str, str]:
    now = datetime.now(base.IST)
    start = from_date or (now - timedelta(days=days)).strftime("%Y-%m-%d")
    end = to_date or now.strftime("%Y-%m-%d %H:%M:%S")
    return base._to_api_dt(start, False), base._to_api_dt(end, True)


def filter_trips(search: Optional[str], statuses: list[str], from_dt: str, to_dt: str,
                 page: int, limit: int) -> dict:
    body = {
        "page": page, "limit": limit, "sortBy": "createdAt", "sortOrder": "desc",
        "fromDate": from_dt, "toDate": to_dt, "statuses": statuses,
    }
    if search:
        body["search"] = search
    if CLIENT_ID:
        body["clientId"] = CLIENT_ID

    try:
        response = base.api.post("/trips/filter", json=body)
    except httpx.HTTPError as e:
        raise base.ToolError(f"API not reachable ({type(e).__name__}). Is the API running?")
    if response.status_code == 401:
        raise base.ToolError("API says 401 Unauthorized: the API_TOKEN is missing or expired.")
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail") or response.json().get("message") or response.text
        except ValueError:
            detail = response.text
        raise base.ToolError(f"API error {response.status_code}: {detail}")
    return response.json()


def _summarize(payload: dict) -> dict:
    data = payload.get("data") or {}
    trips = [TripSummary.from_api(t).model_dump(exclude_none=True) for t in data.get("data") or []]
    pagination = data.get("pagination") or {}
    return {
        "total_matching": pagination.get("total", len(trips)),
        "showing": len(trips),
        "has_more": pagination.get("hasNext", False),
        "status_counts": data.get("statusTabCounts"),
        "trips": trips,
    }


def normalize_trip_id(trip_id: str) -> str:
    """'TRIP-26010112000001', 'trip 26010112000001' -> '26010112000001' (what search expects)."""
    cleaned = trip_id.strip().upper().replace("TRIP-", "").replace("TRIP", "").strip(" -#")
    return cleaned


# ---------------------------------------------------------------------------
# Tool input schemas (Pydantic): the model reads these descriptions
# ---------------------------------------------------------------------------
class FindTripsInput(BaseModel):
    search: Optional[str] = Field(
        None, description="Text to search: a trip id (digits), a vehicle number like MH12AB1234, "
                          "or a location name. Leave empty to list trips.")
    statuses: Optional[list[TripStatus]] = Field(
        None, description="Only these statuses. Leave empty for all statuses.")
    from_date: Optional[str] = Field(None, description="YYYY-MM-DD. Default: 7 days ago.")
    to_date: Optional[str] = Field(None, description="YYYY-MM-DD. Default: now.")
    limit: int = Field(10, ge=1, le=20, description="How many trips to return (max 20).")
    page: int = Field(1, ge=1, description="Page number for more results.")


class GetTripInput(BaseModel):
    trip_id: str = Field(description="Trip id, with or without the TRIP- prefix, e.g. TRIP-26010112000001")
    from_date: Optional[str] = Field(None, description="YYYY-MM-DD. Default: 30 days ago. "
                                                       "Set it if the trip is older.")


@tool(args_schema=FindTripsInput)
def find_trips(search: Optional[str] = None, statuses: Optional[list[str]] = None,
               from_date: Optional[str] = None, to_date: Optional[str] = None,
               limit: int = 10, page: int = 1) -> str:
    """Search and list individual trips: by trip id, vehicle number or location,
    filtered by status and date. Returns a short summary per trip, including the
    live device status (lock state, battery, GPS, last update, distance to destination)."""
    from_dt, to_dt = _default_range(from_date, to_date, days=7)
    try:
        payload = filter_trips(search, statuses or ALL_STATUSES, from_dt, to_dt, page, limit)
        result = {"range": {"from": from_dt, "to": to_dt}, **_summarize(payload)}
    except base.ToolError as e:
        return f"Error: {e}"
    except (KeyError, TypeError, ValueError) as e:
        return f"Error: unexpected API response shape ({e})"
    return json.dumps(result, ensure_ascii=False)


@tool(args_schema=GetTripInput)
def get_trip(trip_id: str, from_date: Optional[str] = None) -> str:
    """Get the current status of ONE trip by its trip id: where it is, lock state,
    battery, GPS, last update and distance to destination. Use for 'where is trip X'
    or 'what is the status of trip X'."""
    try:
        raw, searched_from = find_trip_raw(trip_id, from_date)
    except base.ToolError as e:
        return f"Error: {e}"
    except (KeyError, TypeError, ValueError) as e:
        return f"Error: unexpected API response shape ({e})"
    if raw is None:
        return json.dumps({"found": False, "searched_from": searched_from,
                           "note": "No trip with this id in the range. It may be older or the id may be wrong."})
    return json.dumps({"found": True, "trip": TripSummary.from_api(raw).model_dump(exclude_none=True)},
                      ensure_ascii=False)


def find_trip_raw(trip_id: str, from_date: Optional[str] = None) -> tuple[Optional[dict], str]:
    """Internal helper (NOT a tool): the full raw trip, for other tools that need
    fields the model must never see, such as the device IMEI and account id.
    Returns (raw trip or None, the from-date searched)."""
    wanted = normalize_trip_id(trip_id)
    if not wanted:
        raise base.ToolError("empty trip id")
    from_dt, to_dt = _default_range(from_date, None, days=30)
    payload = filter_trips(wanted, ALL_STATUSES, from_dt, to_dt, page=1, limit=5)
    trips = (payload.get("data") or {}).get("data") or []
    exact = [t for t in trips if normalize_trip_id(t.get("tripId", "")) == wanted]
    return (exact[0] if exact else None), from_dt


def trip_window(raw: dict, max_hours: int) -> tuple[datetime, datetime, bool]:
    """Trip start (creation, IST) to its end (close/cancel) or now, capped to the last
    `max_hours`. Returns (start, end, was_capped)."""
    now = datetime.now(base.IST).replace(tzinfo=None)
    stamps = raw.get("timestamps") or {}
    start = _parse_ist(((stamps.get("create") or {}).get("timestamp"))) or (now - timedelta(hours=max_hours))
    end = now
    for key in ("close", "cancel"):
        closed = stamps.get(key)
        if isinstance(closed, dict) and closed.get("timestamp"):
            end = _parse_utc_as_ist(closed["timestamp"]) or end
    capped = end - start > timedelta(hours=max_hours)
    if capped:
        start = end - timedelta(hours=max_hours)
    return start, end, capped


def _parse_utc_as_ist(value: str) -> Optional[datetime]:
    """'2026-12-07T16:25:38.361Z' (UTC) -> naive IST datetime."""
    try:
        utc = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return utc.astimezone(base.IST).replace(tzinfo=None)
    except ValueError:
        return _parse_ist(value)


def trip_device(raw: dict) -> tuple[Optional[str], Optional[str]]:
    """(primary device IMEI, account code like ACC9001). Internal only."""
    imei = ((raw.get("devices") or {}).get("primary") or {}).get("deviceId") \
        or (raw.get("trackData") or {}).get("deviceImei")
    account = (raw.get("deviceAccountDetails") or {}).get("accountId") \
        or (raw.get("tripAccountDetail") or {}).get("accountId") \
        or (raw.get("trackData") or {}).get("account")
    return imei, account


TRIP_TOOLS = [find_trips, get_trip]
