"""Trip alerts tool, built on GET /alerts/trip-alert-report.

A raw alert has ~40 fields, and some are secrets: the lock's dynamicPassword,
the SIM iccidCode, smsContacts (phone numbers), the driver's name in tripInfo,
and alertMessage (which contains the device IMEI). `AlertItem.from_api` copies
only allow-listed fields, so none of those can reach the model.

The model gets counts by type, the critical alerts, and a short timeline in
which repeats of the same alert are folded into one line.
"""

import json
import os
from collections import Counter
from datetime import datetime, timedelta
from typing import Optional

from langchain.tools import tool
from pydantic import BaseModel, Field

from agent import tools as base
from agent.trip_tools import CLIENT_ID, _parse_ist, find_trip_raw, trip_window

ALERTS_MAX_HOURS = int(os.getenv("ALERTS_MAX_HOURS", str(24 * 31)))
REPEAT_WINDOW_MINUTES = 10
FMT = "%Y-%m-%d %H:%M:%S"

# Plain-English names for alert types seen so far. Unknown types show as they come.
TYPE_LABELS = {
    "trip_created": "Trip created",
    "trip_activated": "Trip activated",
    "trip_start": "Trip started",
    "trip_end": "Trip ended",
    "trip_completed": "Trip completed",
    "trip_cancel": "Trip cancelled",
    "lock": "Locked (sealed)",
    "unlock": "Unlocked",
    "geo_in": "Entered a geofence",
    "geo_out": "Left a geofence",
}
# Words in an alert type that always mean a security problem, whatever the API's criticality says.
SECURITY_WORDS = ("tamper", "cut", "case", "sos", "break", "forced")


class AlertItem(BaseModel):
    """The ONLY alert fields the model sees."""
    type: str
    label: str
    time_ist: Optional[str] = None
    severity: Optional[str] = None
    critical: bool = False
    place: Optional[str] = None
    lock_state: Optional[str] = None
    battery_pct: Optional[int] = None
    speed_kmph: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None

    @classmethod
    def from_api(cls, raw: dict) -> "AlertItem":
        kind = (raw.get("alertType") or raw.get("eventName") or "unknown").strip()
        lat, lon = raw.get("latitude"), raw.get("longitude")
        security = any(w in kind.lower() for w in SECURITY_WORDS)
        return cls(
            type=kind,
            label=TYPE_LABELS.get(kind, kind.replace("_", " ").capitalize()),
            time_ist=raw.get("OtsIst") or raw.get("alertTimestamp"),
            severity=raw.get("alertSeverity"),
            critical=security or (raw.get("criticality") or "").lower() == "critical",
            place=raw.get("geofenceName"),
            lock_state=raw.get("deviceStatus"),
            battery_pct=raw.get("batteryPercentage"),
            speed_kmph=raw.get("speed"),
            latitude=round(lat, 4) if isinstance(lat, (int, float)) else None,
            longitude=round(lon, 4) if isinstance(lon, (int, float)) else None,
        )


def _alerts_list(payload: dict) -> list[dict]:
    data = payload.get("data")
    if isinstance(data, dict):
        return data.get("alerts") or data.get("data") or []
    return data if isinstance(data, list) else []


def summarize_alerts(payload: dict) -> dict:
    """Raw alert report -> counts, critical alerts and a folded timeline. Pure function."""
    items = [AlertItem.from_api(a) for a in _alerts_list(payload)]
    items.sort(key=lambda a: a.time_ist or "")
    if not items:
        return {"total": 0, "note": "No alerts for this trip in the window."}

    # Fold repeats: the same type again within REPEAT_WINDOW_MINUTES joins the previous line
    timeline: list[dict] = []
    for a in items:
        t = _parse_ist(a.time_ist)
        prev = timeline[-1] if timeline else None
        if prev and prev["type"] == a.type and t and prev["_last"] \
                and t - prev["_last"] <= timedelta(minutes=REPEAT_WINDOW_MINUTES):
            prev["repeats"] += 1
            prev["until_ist"] = a.time_ist
            prev["_last"] = t
            continue
        entry = a.model_dump(exclude_none=True)
        entry.update({"repeats": 1, "_last": t})
        timeline.append(entry)
    for entry in timeline:
        entry.pop("_last")
        if entry["repeats"] == 1:
            entry.pop("repeats")

    critical = [e for e in timeline if e.get("critical")]
    return {
        "total": len(items),
        "first_ist": items[0].time_ist,
        "last_ist": items[-1].time_ist,
        "by_type": dict(Counter(a.label for a in items).most_common()),
        "critical_count": sum(1 for a in items if a.critical),
        "critical": critical[:10],
        "timeline": timeline[-20:],
        "timeline_note": None if len(timeline) <= 20 else f"showing the last 20 of {len(timeline)} entries",
    }


class TripAlertsInput(BaseModel):
    trip_id: str = Field(description="Trip id, with or without the TRIP- prefix")
    alert_type: Optional[str] = Field(None, description="Only this alert type, e.g. geo_out, lock, unlock. "
                                                        "Leave empty for all.")


@tool(args_schema=TripAlertsInput)
def get_trip_alerts(trip_id: str, alert_type: Optional[str] = None) -> str:
    """Alerts raised during one trip: how many of each type, which ones are critical
    (tamper, rope cut, case open...), and a timeline in which repeated alerts are folded
    together. Use for 'what alerts did trip X get', 'was there any tampering',
    'when did it leave the geofence'."""
    try:
        raw, searched_from = find_trip_raw(trip_id)
        if raw is None:
            return json.dumps({"found": False, "searched_from": searched_from})
        start, end, capped = trip_window(raw, ALERTS_MAX_HOURS)
        payload = base.get_json("/alerts/trip-alert-report", {
            "clientId": CLIENT_ID or None, "tripId": raw.get("tripId"),
            "startDate": start.strftime(FMT), "endDate": end.strftime(FMT),
            "page": 1, "limit": 1000, "alertType": alert_type or None,
        })
        summary = summarize_alerts(payload)
    except base.ToolError as e:
        return f"Error: {e}"
    except (KeyError, TypeError, ValueError) as e:
        return f"Error: unexpected API response shape ({e})"
    result = {"trip_id": raw.get("tripId"),
              "window": {"from": start.strftime(FMT), "to": end.strftime(FMT)}, **summary}
    return json.dumps({k: v for k, v in result.items() if v is not None}, ensure_ascii=False)


ALERT_TOOLS = [get_trip_alerts]
