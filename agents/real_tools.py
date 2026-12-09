"""Real, zero-API-key tools for the scalable full-duplex voice agent registry.

Covers:
  - Live Weather (`tool_check_weather_live` via Open-Meteo Geocoding + Forecast API, any city worldwide!)
  - Live Web Search (`tool_web_search` via DuckDuckGo Instant Answer + Wikipedia OpenSearch)
  - Live Wikipedia Summary (`tool_wiki_summary` via Wikipedia REST API)
  - World Clock & Timezones (`tool_get_time` via Python stdlib `zoneinfo`)
  - Safe Math Calculator (`tool_calculate` via AST evaluator)
  - Unit Converter (`tool_convert_units`: miles/km, lbs/kg, F/C, gal/L, mph/kph, ft/m, oz/g)
  - Async Countdown Timer (`tool_set_timer`: interruptible real countdown with live remaining-time progress)
  - Persistent Voice Notes (`tool_save_note`, `tool_read_notes` -> `artifacts/voice_notes.json`)
  - Local Mac System Status (`tool_system_status`: CPU load, disk free, battery)
  - Workspace File Search (`tool_search_files`)
  - Highway Route Distance & HOS Estimate (`tool_estimate_route`)
"""

from __future__ import annotations

import ast
import datetime
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo


NOTES_PATH = Path("artifacts/voice_notes.json")

_WMO_CODES: Dict[int, str] = {
    0: "clear skies",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "freezing fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
}

_CITY_TIMEZONES: Dict[str, str] = {
    "pune": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "new delhi": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "jalna": "Asia/Kolkata",
    "india": "Asia/Kolkata",
    "new york": "America/New_York",
    "nyc": "America/New_York",
    "boston": "America/New_York",
    "atlanta": "America/New_York",
    "miami": "America/New_York",
    "chicago": "America/Chicago",
    "dallas": "America/Chicago",
    "houston": "America/Chicago",
    "austin": "America/Chicago",
    "denver": "America/Denver",
    "phoenix": "America/Phoenix",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "san diego": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "dubai": "Asia/Dubai",
    "singapore": "Asia/Singapore",
    "tokyo": "Asia/Tokyo",
    "sydney": "Australia/Sydney",
    "utc": "UTC",
}

_CITY_COORDS: Dict[str, Tuple[float, float]] = {
    "dallas": (32.7767, -96.7970),
    "atlanta": (33.7490, -84.3880),
    "chicago": (41.8781, -87.6298),
    "denver": (39.7392, -104.9903),
    "miami": (25.7617, -80.1918),
    "los angeles": (34.0522, -118.2437),
    "phoenix": (33.4484, -112.0740),
    "austin": (30.2672, -97.7431),
    "houston": (29.7604, -95.3698),
    "seattle": (47.6062, -122.3321),
    "new york": (40.7128, -74.0060),
    "san francisco": (37.7749, -122.4194),
    "boston": (42.3601, -71.0589),
    "pune": (18.5204, 73.8567),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "jalna": (19.8347, 75.8800),
    "hyderabad": (17.3850, 78.4867),
}


def _http_get_json(url: str, timeout: float = 3.5) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "FullDuplexVoiceAgent/1.0 (local-mac-assistant)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def tool_check_weather_live(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Live weather via Open-Meteo (geocoding + current & daily forecast, zero API key, graceful offline fallback)."""
    raw_loc = str(args.get("route", args.get("city", args.get("location", "")))).strip()
    if not raw_loc:
        return {"error": "No city or location provided."}

    # Extract clean city name if caller passed e.g. "I-70 Denver to Atlanta" or "Pune, India"
    query_city = re.sub(r"\bI-\d+\b", "", raw_loc, flags=re.IGNORECASE).strip()
    if " to " in query_city.lower():
        query_city = query_city.split(" to ", 1)[0].strip()
    query_city = query_city.split(",")[0].strip() or raw_loc

    if progress_cb:
        progress_cb(f"locating {query_city}")
    if cancel_event.is_set():
        return {"cancelled": True}

    # Map common US state names to their primary metro so Open-Meteo doesn't match tiny foreign villages
    _STATE_TO_CITY = {
        "new jersey": "Newark",
        "jersey": "Newark",
        "california": "Los Angeles",
        "texas": "Dallas",
        "florida": "Miami",
        "illinois": "Chicago",
        "georgia": "Atlanta",
        "massachusetts": "Boston",
        "colorado": "Denver",
        "arizona": "Phoenix",
        "maharashtra": "Mumbai",
        "karnataka": "Bengaluru",
        "tamil nadu": "Chennai",
    }
    lookup_city = _STATE_TO_CITY.get(query_city.lower(), query_city)
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": lookup_city, "count": 5, "language": "en", "format": "json"})
    )
    geo = _http_get_json(geo_url, timeout=3.0)
    lat = lon = None
    resolved_name = query_city
    if geo and geo.get("results"):
        # Pick the highest-population match so major cities beat obscure hamlets
        r0 = max(geo["results"], key=lambda r: int(r.get("population") or 0))
        lat, lon = float(r0["latitude"]), float(r0["longitude"])
        admin = r0.get("admin1") or ""
        country = r0.get("country") or ""
        resolved_name = ", ".join(p for p in [r0.get("name", query_city), admin, country] if p)
    elif lookup_city.lower() in _CITY_COORDS:
        lat, lon = _CITY_COORDS[lookup_city.lower()]

    if cancel_event.is_set():
        return {"cancelled": True}

    if lat is not None and lon is not None:
        if progress_cb:
            progress_cb(f"fetching live forecast for {query_city}")
        wx_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                }
            )
        )
        wx = _http_get_json(wx_url, timeout=3.5)
        if wx and wx.get("current"):
            cur = wx["current"]
            temp_c = float(cur.get("temperature_2m", 22.0))
            temp_f = temp_c * 9.0 / 5.0 + 32.0
            feels_c = float(cur.get("apparent_temperature", temp_c))
            wind_kph = float(cur.get("wind_speed_10m", 0.0))
            humidity = int(cur.get("relative_humidity_2m", 50))
            cond = _WMO_CODES.get(int(cur.get("weather_code", 0)), "fair conditions")
            daily = wx.get("daily") or {}
            hi_c = daily.get("temperature_2m_max", [temp_c])[0]
            lo_c = daily.get("temperature_2m_min", [temp_c])[0]
            rain_p = daily.get("precipitation_probability_max", [0])[0]
            return {
                "location": resolved_name,
                "live": True,
                "condition": cond,
                "temperature": f"{round(temp_c)}°C ({round(temp_f)}°F)",
                "feels_like": f"{round(feels_c)}°C",
                "humidity": f"{humidity}%",
                "wind": f"{round(wind_kph)} km/h",
                "today_range": f"{round(lo_c)}°C to {round(hi_c)}°C",
                "rain_chance": f"{rain_p}%",
            }

    # Offline fallback when network is unavailable
    return {
        "location": resolved_name,
        "live": False,
        "forecast": f"Live weather service is unreachable right now; no weather alerts cached for {resolved_name}.",
    }


def tool_web_search(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Live factual web search via DuckDuckGo Instant Answer + Wikipedia OpenSearch (zero API key)."""
    query = str(args.get("query", args.get("topic", ""))).strip()
    if not query:
        return {"error": "No search query provided."}
    if progress_cb:
        progress_cb(f"searching web for {query}")
    if cancel_event.is_set():
        return {"cancelled": True}

    ddg_url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
    )
    ddg = _http_get_json(ddg_url, timeout=3.5)
    snippets: List[str] = []
    if ddg:
        if ddg.get("AbstractText"):
            snippets.append(str(ddg["AbstractText"])[:420])
        elif ddg.get("Answer"):
            snippets.append(str(ddg["Answer"])[:260])
        for rel in (ddg.get("RelatedTopics") or [])[:3]:
            if isinstance(rel, dict) and rel.get("Text"):
                snippets.append(str(rel["Text"])[:220])

    if not snippets and not cancel_event.is_set():
        # Fall back to Wikipedia OpenSearch -> REST summary
        wiki_s = _http_get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({"action": "opensearch", "search": query, "limit": 2, "format": "json"}),
            timeout=3.0,
        )
        if isinstance(wiki_s, list) and len(wiki_s) >= 2 and wiki_s[1]:
            title = str(wiki_s[1][0])
            summ = _http_get_json(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}",
                timeout=3.0,
            )
            if summ and summ.get("extract"):
                snippets.append(f"{title}: {str(summ['extract'])[:420]}")

    if snippets:
        return {"query": query, "live": True, "results": snippets[:3]}
    return {"query": query, "live": False, "summary": f"No live instant answer found for '{query}'."}


def tool_wiki_summary(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Fetch a concise Wikipedia summary for a topic, place, or person."""
    topic = str(args.get("topic", args.get("query", ""))).strip()
    if not topic:
        return {"error": "No topic provided."}
    if progress_cb:
        progress_cb(f"looking up {topic} on Wikipedia")
    if cancel_event.is_set():
        return {"cancelled": True}

    summ = _http_get_json(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic.replace(' ', '_'))}",
        timeout=3.0,
    )
    if not summ or not summ.get("extract"):
        # Search for closest title
        sr = _http_get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({"action": "opensearch", "search": topic, "limit": 1, "format": "json"}),
            timeout=3.0,
        )
        if isinstance(sr, list) and len(sr) >= 2 and sr[1]:
            summ = _http_get_json(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(str(sr[1][0]).replace(' ', '_'))}",
                timeout=3.0,
            )
    if summ and summ.get("extract"):
        return {
            "title": summ.get("title", topic),
            "summary": str(summ["extract"])[:450],
        }
    return {"topic": topic, "summary": f"Could not find a Wikipedia article for '{topic}'."}


def tool_get_time(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Return exact current local time and date for any city or timezone."""
    loc = str(args.get("city", args.get("timezone", args.get("location", "")))).strip()
    if not loc:
        now = datetime.datetime.now().astimezone()
        return {
            "location": "local time",
            "time": now.strftime("%I:%M %p").lstrip("0"),
            "date": now.strftime("%A, %B %d, %Y"),
            "timezone": str(now.tzinfo),
        }
    tz_name = _CITY_TIMEZONES.get(loc.lower()) or loc
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = datetime.datetime.now().astimezone().tzinfo
        tz_name = str(tz)
    now = datetime.datetime.now(tz)
    return {
        "location": loc,
        "timezone": tz_name,
        "time": now.strftime("%I:%M %p").lstrip("0"),
        "date": now.strftime("%A, %B %d, %Y"),
    }


_SAFE_OPS: Dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS: Dict[str, Any] = {
    "sqrt": math.sqrt,
    "round": round,
    "abs": abs,
    "pow": pow,
    "min": min,
    "max": max,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_math_node(node.left), _eval_math_node(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_math_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn_args = [_eval_math_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*fn_args))
    raise ValueError("Unsupported math expression")


def tool_calculate(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Evaluate a mathematical expression safely (arithmetic, percentages, margins, rates per mile)."""
    expr = str(args.get("expression", args.get("expr", ""))).strip()
    if not expr:
        return {"error": "No math expression provided."}
    clean = expr.replace(",", "").replace("$", "").replace("%", "/100").replace("^", "**")
    try:
        tree = ast.parse(clean, mode="eval")
        val = _eval_math_node(tree.body)
        formatted = f"{int(val):,}" if abs(val - round(val)) < 1e-9 else f"{val:,.4f}".rstrip("0").rstrip(".")
        return {"expression": expr, "result": formatted}
    except Exception as exc:
        return {"expression": expr, "error": f"Could not evaluate expression: {exc}"}


def tool_convert_units(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Convert between common length, weight, volume, speed, and temperature units."""
    try:
        val = float(args.get("value", 0.0))
    except Exception:
        return {"error": "Invalid numeric value."}
    frm = str(args.get("from_unit", args.get("from", ""))).strip().lower()
    to = str(args.get("to_unit", args.get("to", ""))).strip().lower()

    aliases = {
        "mile": "mi", "miles": "mi", "mi": "mi",
        "km": "km", "kilometer": "km", "kilometers": "km", "kilometres": "km",
        "ft": "ft", "foot": "ft", "feet": "ft",
        "m": "m", "meter": "m", "meters": "m", "metre": "m",
        "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
        "kg": "kg", "kilogram": "kg", "kilograms": "kg",
        "oz": "oz", "ounce": "oz", "ounces": "oz",
        "g": "g", "gram": "g", "grams": "g",
        "gal": "gal", "gallon": "gal", "gallons": "gal",
        "l": "l", "liter": "l", "liters": "l", "litre": "l",
        "mph": "mph", "kph": "kph", "km/h": "kph", "kmh": "kph",
        "f": "f", "fahrenheit": "f", "°f": "f",
        "c": "c", "celsius": "c", "°c": "c",
    }
    u1, u2 = aliases.get(frm, frm), aliases.get(to, to)

    if u1 == "f" and u2 == "c":
        res = (val - 32.0) * 5.0 / 9.0
    elif u1 == "c" and u2 == "f":
        res = val * 9.0 / 5.0 + 32.0
    else:
        factors: Dict[Tuple[str, str], float] = {
            ("mi", "km"): 1.609344, ("km", "mi"): 1.0 / 1.609344,
            ("ft", "m"): 0.3048, ("m", "ft"): 1.0 / 0.3048,
            ("lb", "kg"): 0.45359237, ("kg", "lb"): 1.0 / 0.45359237,
            ("oz", "g"): 28.349523, ("g", "oz"): 1.0 / 28.349523,
            ("gal", "l"): 3.785411784, ("l", "gal"): 1.0 / 3.785411784,
            ("mph", "kph"): 1.609344, ("kph", "mph"): 1.0 / 1.609344,
        }
        if u1 == u2:
            res = val
        elif (u1, u2) in factors:
            res = val * factors[(u1, u2)]
        else:
            return {"error": f"Unsupported unit conversion from '{frm}' to '{to}'."}
    return {"input": f"{val} {frm}", "result": f"{round(res, 2)} {to}"}


def tool_set_timer(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run a real interruptible background countdown timer and notify when complete."""
    raw_sec = args.get("seconds", args.get("duration_seconds", 0))
    raw_min = args.get("minutes", 0)
    try:
        total_sec = float(raw_sec or 0) + 60.0 * float(raw_min or 0)
    except Exception:
        total_sec = 10.0
    total_sec = max(1.0, min(total_sec, 3600.0))
    label = str(args.get("label", "Timer")).strip() or "Timer"

    t0 = time.monotonic()
    while True:
        rem = total_sec - (time.monotonic() - t0)
        if rem <= 0.0:
            break
        if progress_cb:
            progress_cb(f"{int(math.ceil(rem))}s remaining on {label}")
        if cancel_event.wait(timeout=min(1.0, rem)):
            return {"cancelled": True, "label": label}
    return {"label": label, "status": "Timer finished!", "duration_seconds": int(round(total_sec))}


def tool_save_note(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Save a quick persistent note or reminder locally to `artifacts/voice_notes.json`."""
    content = str(args.get("text", args.get("note", args.get("content", "")))).strip()
    if not content:
        return {"error": "No note text provided."}
    NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    notes: List[Dict[str, str]] = []
    if NOTES_PATH.exists():
        try:
            notes = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
        except Exception:
            notes = []
    entry = {
        "id": f"note_{len(notes) + 1}",
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "text": content,
    }
    notes.append(entry)
    NOTES_PATH.write_text(json.dumps(notes[-50:], indent=2), encoding="utf-8")
    return {"saved": True, "note": entry, "total_notes": len(notes)}


def tool_read_notes(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Read saved persistent voice notes/reminders."""
    limit = int(args.get("limit", 5))
    if not NOTES_PATH.exists():
        return {"count": 0, "notes": []}
    try:
        notes = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
    except Exception:
        notes = []
    return {"count": len(notes), "notes": notes[-max(1, limit) :]}


def tool_system_status(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Check local Mac CPU load, free disk space, and battery level."""
    load1, _, _ = os.getloadavg()
    disk = shutil.disk_usage("/")
    free_gb = round(disk.free / (1024.0 ** 3), 1)
    battery = "unknown"
    try:
        out = subprocess.check_output(["pmset", "-g", "batt"], timeout=1.5).decode(errors="ignore")
        m = re.search(r"(\d+%[^;\n]*)", out)
        if m:
            battery = m.group(1).strip()
    except Exception:
        pass
    return {
        "cpu_load_1m": round(load1, 2),
        "disk_free": f"{free_gb} GB",
        "battery": battery,
    }


def tool_search_files(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Find files in the current workspace matching a keyword or filename pattern."""
    query = str(args.get("query", args.get("pattern", ""))).strip().lower()
    root = Path(".")
    matches: List[str] = []
    for p in root.rglob("*"):
        if cancel_event.is_set():
            return {"cancelled": True}
        if any(part.startswith(".") or part in {"__pycache__", "artifacts"} for part in p.parts):
            continue
        if p.is_file() and (not query or query in p.name.lower() or query in str(p).lower()):
            matches.append(str(p))
            if len(matches) >= 10:
                break
    return {"query": query, "count": len(matches), "files": matches}


def _haversine_miles(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
    r = 3958.8
    p1, p2 = math.radians(c1[0]), math.radians(c2[0])
    dp = math.radians(c2[0] - c1[0])
    dl = math.radians(c2[1] - c1[1])
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def tool_estimate_route(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Estimate highway road distance, driving hours, and commercial HOS days between two cities."""
    orig = str(args.get("origin", "")).strip()
    dest = str(args.get("destination", "")).strip()
    c1 = _CITY_COORDS.get(orig.split(",")[0].strip().lower())
    c2 = _CITY_COORDS.get(dest.split(",")[0].strip().lower())
    if not c1 or not c2:
        return {"origin": orig, "destination": dest, "error": "One or both cities not in local coordinate table."}
    road_miles = int(round(_haversine_miles(c1, c2) * 1.18))
    road_km = int(round(road_miles * 1.60934))
    drive_hrs = round(road_miles / 58.0, 1)
    hos_days = max(1, int(math.ceil(drive_hrs / 10.5)))
    return {
        "origin": orig,
        "destination": dest,
        "estimated_distance": f"{road_miles:,} miles ({road_km:,} km)",
        "estimated_drive_time": f"{drive_hrs} hours",
        "hos_driving_days": hos_days,
    }
