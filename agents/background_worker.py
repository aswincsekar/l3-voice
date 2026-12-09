"""Generic Meta-Tool Registry & Async Background Worker for Full-Duplex Voice Agents.

Instead of hardcoding domain-specific tools into the voice model's prompt/LoRA weights,
exposes a tiny, universal 3-tool (+ cancel) meta-protocol that generalizes to any tool set:

  Instant metadata tools (< 1 ms, synchronous):
    - <TOOL name="get_tools" args='{"query": "load"}' />
    - <TOOL name="get_tool_detail" args='{"name": "find_loads"}' />
    - <TOOL name="cancel" args='{"task_id": "all"}' />

  Async background execution (non-blocking, interruptible):
    - <TOOL name="execute" args='{"name": "find_loads", "params": {"origin": "Dallas", "destination": "Atlanta", "equipment": "flatbed"}, "replace_active": false}' />

Full-duplex model-driven control tags (parsed & stripped from TTS):
    - <WAIT />      : silence, noise, echo, or incomplete user utterance -> keep listening
    - <CONTINUE />  : user backchannel ("uh-huh", "yeah") while speaking -> do not stop TTS
    - <STOP />      : genuine user barge-in -> fade out TTS immediately & pivot
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents.real_tools import (
    tool_calculate,
    tool_check_weather_live,
    tool_convert_units,
    tool_estimate_route,
    tool_get_time,
    tool_read_notes,
    tool_save_note,
    tool_search_files,
    tool_set_timer,
    tool_system_status,
    tool_web_search,
    tool_wiki_summary,
)


# Sample freight load-board catalog for realistic local testing (swap with live DAT/Truckstop/REST API)
SAMPLE_LOAD_BOARD: List[Dict[str, Any]] = [
    {
        "load_id": "LD-4821",
        "origin": "Dallas, TX",
        "destination": "Atlanta, GA",
        "equipment": "flatbed",
        "rate_usd": 2450,
        "miles": 781,
        "weight_lbs": 42000,
        "pickup": "tomorrow at 8 AM",
        "broker": "LoneStar Freight",
    },
    {
        "load_id": "LD-4829",
        "origin": "Dallas, TX",
        "destination": "Atlanta, GA",
        "equipment": "reefer",
        "rate_usd": 2890,
        "miles": 781,
        "weight_lbs": 38500,
        "pickup": "tomorrow at 6 AM",
        "broker": "ColdChain Express",
    },
    {
        "load_id": "LD-4834",
        "origin": "Dallas, TX",
        "destination": "Atlanta, GA",
        "equipment": "dry van",
        "rate_usd": 2150,
        "miles": 781,
        "weight_lbs": 40000,
        "pickup": "today at 5 PM",
        "broker": "Sunbelt Logistics",
    },
    {
        "load_id": "LD-5102",
        "origin": "Chicago, IL",
        "destination": "Dallas, TX",
        "equipment": "dry van",
        "rate_usd": 2600,
        "miles": 925,
        "weight_lbs": 43000,
        "pickup": "tomorrow at 9 AM",
        "broker": "Midwest Direct",
    },
    {
        "load_id": "LD-5118",
        "origin": "Chicago, IL",
        "destination": "Miami, FL",
        "equipment": "reefer",
        "rate_usd": 3950,
        "miles": 1380,
        "weight_lbs": 39000,
        "pickup": "tomorrow at 7 AM",
        "broker": "FreshLine Freight",
    },
    {
        "load_id": "LD-5204",
        "origin": "Los Angeles, CA",
        "destination": "Phoenix, AZ",
        "equipment": "flatbed",
        "rate_usd": 1450,
        "miles": 373,
        "weight_lbs": 44000,
        "pickup": "today at 4 PM",
        "broker": "Desert Haul Co",
    },
    {
        "load_id": "LD-5310",
        "origin": "Denver, CO",
        "destination": "Atlanta, GA",
        "equipment": "flatbed",
        "rate_usd": 3350,
        "miles": 1402,
        "weight_lbs": 41000,
        "pickup": "tomorrow at 7 AM",
        "broker": "Rocky Mountain Haul",
    },
    {
        "load_id": "LD-5314",
        "origin": "Denver, CO",
        "destination": "Atlanta, GA",
        "equipment": "reefer",
        "rate_usd": 3820,
        "miles": 1402,
        "weight_lbs": 39500,
        "pickup": "tomorrow at 6 AM",
        "broker": "FrontRange Cold",
    },
]


def _interruptible_sleep(seconds: float, cancel_event: threading.Event) -> bool:
    """Sleep up to `seconds`, returning True immediately if cancelled."""
    return cancel_event.wait(timeout=seconds)


def _format_load(row: Dict[str, Any]) -> Dict[str, Any]:
    """Return human-readable formatted strings so small LLMs never misread raw integers."""
    return {
        "load_id": row["load_id"],
        "origin": row["origin"],
        "destination": row["destination"],
        "equipment": row["equipment"],
        "rate": f"${row['rate_usd']:,}",
        "miles": f"{row['miles']:,} miles",
        "weight": f"{row['weight_lbs']:,} lbs",
        "pickup": row["pickup"],
        "broker": row["broker"],
    }


def tool_find_loads(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulated async freight load-board search (~4.5s, 2-stage progress, interruptible)."""
    if progress_cb:
        progress_cb("scanning load boards")
    if _interruptible_sleep(2.2, cancel_event):
        return {"cancelled": True}
    if progress_cb:
        progress_cb("checking broker availability")
    if _interruptible_sleep(2.3, cancel_event):
        return {"cancelled": True}

    origin = str(args.get("origin", "")).strip().lower()
    dest = str(args.get("destination", "")).strip().lower()
    equip = str(args.get("equipment", "")).strip().lower()

    matches = []
    for row in SAMPLE_LOAD_BOARD:
        if origin and origin not in row["origin"].lower():
            continue
        if dest and dest not in row["destination"].lower():
            continue
        if equip and equip not in row["equipment"].lower():
            continue
        matches.append(row)

    exact = bool(matches)
    if not matches and equip:
        matches = [r for r in SAMPLE_LOAD_BOARD if equip in r["equipment"].lower()][:2]
    if not matches:
        matches = SAMPLE_LOAD_BOARD[:2]

    matches = sorted(matches, key=lambda r: r["rate_usd"], reverse=True)[:3]
    out: Dict[str, Any] = {
        "query": {"origin": origin or "any", "destination": dest or "any", "equipment": equip or "any (all trailer types)"},
        "exact_match": exact,
        "count": len(matches),
        "loads": [_format_load(r) for r in matches],
    }
    if not equip:
        out["note"] = "Showing all trailer types because the user did not specify an equipment type."
    elif not exact:
        out["note"] = "No exact lane match found; returning closest available loads."
    return out


def tool_book_load(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulated async broker hold/booking confirmation (~2.5s latency)."""
    if progress_cb:
        progress_cb("contacting broker desk")
    if _interruptible_sleep(2.5, cancel_event):
        return {"cancelled": True}
    load_id = str(args.get("load_id", "LD-4821"))
    return {
        "load_id": load_id,
        "status": "hold_confirmed",
        "hold_expires_minutes": 15,
        "confirmation_code": f"CONF-{load_id[-4:]}",
    }


def tool_check_weather(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Simulated async route/city weather check (~4.0s latency, ideal for parallel testing)."""
    location = str(args.get("route", args.get("location", args.get("city", "requested route")))).strip()
    if progress_cb:
        progress_cb(f"fetching forecast for {location}")
    if _interruptible_sleep(4.0, cancel_event):
        return {"cancelled": True}
    loc_l = location.lower()
    if "denver" in loc_l or "i-70" in loc_l:
        summary = "Clear and crisp around Denver at 48 degrees, light crosswinds through Kansas, and dry roads into Atlanta."
    elif "dallas" in loc_l or "i-20" in loc_l or "atlanta" in loc_l:
        summary = "Clear skies from Dallas through Louisiana around 66 degrees, with scattered light rain near Birmingham tomorrow morning."
    elif "chicago" in loc_l or "miami" in loc_l:
        summary = "Chilly and overcast leaving Chicago at 39 degrees, warming up to 74 and sunny approaching Miami."
    else:
        summary = f"Mostly clear skies and normal highway driving conditions reported for {location}."
    return {"location": location, "forecast": summary}


def tool_deep_research(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Long-running multi-stage background analysis (~14s, 3 progress checkpoints, interruptible)."""
    topic = str(args.get("topic", args.get("query", "freight lane market analysis"))).strip()
    stages = [
        (4.5, "stage 1 of 3: pulling spot-market rate history"),
        (4.5, "stage 2 of 3: comparing diesel prices and broker margins"),
        (5.0, "stage 3 of 3: finalizing summary"),
    ]
    for sec, label in stages:
        if progress_cb:
            progress_cb(label)
        if _interruptible_sleep(sec, cancel_event):
            return {"cancelled": True}
    return {
        "topic": topic,
        "summary": (
            f"Deep market analysis for {topic} is complete: spot rates are up 6 percent week over week, "
            "reefer lanes are averaging $2.75 per mile, and morning pickups under 40,000 pounds are booking fastest."
        ),
    }


def tool_background_lookup(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Generic slow background agent hook (replace with live web/DB/frontier-LLM agent)."""
    topic = str(args.get("query", args.get("topic", "general request")))
    if progress_cb:
        progress_cb(f"looking up {topic}")
    if _interruptible_sleep(3.5, cancel_event):
        return {"cancelled": True}
    return {
        "query": topic,
        "summary": f"Finished checking {topic}. Everything looks clear and ready whenever you want to proceed.",
    }


ToolFn = Callable[..., Dict[str, Any]]
ResultCallback = Callable[[str, str, Dict[str, Any]], None]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    example_params: Dict[str, Any]
    fn: ToolFn
    category: str = "general"
    tags: List[str] = field(default_factory=list)
    signature: str = ""


@dataclass
class ActiveTask:
    task_id: str
    tool_name: str
    params: Dict[str, Any]
    cancel_event: threading.Event
    started_at: float
    progress: str = "starting"


def _compact_params(params: Dict[str, Any]) -> str:
    if not params:
        return ""
    parts = [f"{k}={v}" for k, v in list(params.items())[:4]]
    return ", ".join(parts)


_TOOL_SYNONYMS: Dict[str, List[str]] = {
    "weather": ["forecast", "temperature", "rain", "climate", "wind", "temp"],
    "forecast": ["weather", "temperature", "rain"],
    "truck": ["load", "freight", "flatbed", "reefer", "van", "shipment", "hauling"],
    "loads": ["load", "freight", "shipment", "truck", "lane"],
    "load": ["loads", "freight", "shipment", "truck", "lane"],
    "book": ["hold", "reserve", "confirm", "load"],
    "clock": ["time", "timezone", "date", "hour"],
    "time": ["clock", "timezone", "date"],
    "math": ["calculate", "compute", "multiply", "divide", "percent", "margin"],
    "convert": ["unit", "miles", "kilometers", "celsius", "fahrenheit", "pounds", "kg"],
    "alarm": ["timer", "countdown", "remind"],
    "timer": ["alarm", "countdown", "minutes", "seconds"],
    "reminder": ["note", "todo", "save", "remember"],
    "note": ["notes", "todo", "reminder", "save", "read"],
    "google": ["web", "search", "internet", "lookup", "wiki"],
    "search": ["web", "find", "lookup", "files"],
    "distance": ["route", "miles", "drive", "hours", "hos"],
    "battery": ["system", "mac", "cpu", "disk", "status"],
    "cpu": ["system", "mac", "status", "disk", "battery"],
    "file": ["files", "workspace", "code", "search"],
}


def _build_signature(name: str, parameters: Dict[str, Any]) -> str:
    props = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    req = set(parameters.get("required", []) or []) if isinstance(parameters, dict) else set()
    parts: List[str] = []
    for k, meta in props.items():
        mark = "*" if k in req else "?"
        enum = meta.get("enum") if isinstance(meta, dict) else None
        if enum:
            parts.append(f"{k}{mark}[{'|'.join(str(x) for x in enum)}]")
        else:
            parts.append(f"{k}{mark}")
    return f"{name}({', '.join(parts)})"


class AsyncTaskManager:
    """Generic meta-tool registry (`get_tools`, `get_tool_detail`, `execute`, `cancel`) + parallel async runner."""

    def __init__(self, on_result: Optional[ResultCallback] = None) -> None:
        self._specs: Dict[str, ToolSpec] = {}
        self._on_result = on_result
        self._lock = threading.Lock()
        self._active_tasks: Dict[str, ActiveTask] = {}
        self._counter = 0

    def register_tool(
        self,
        name: str,
        fn: ToolFn,
        description: str = "",
        parameters: Optional[Dict[str, Any]] = None,
        example_params: Optional[Dict[str, Any]] = None,
        category: str = "general",
        tags: Optional[List[str]] = None,
    ) -> None:
        params = parameters or {"type": "object", "properties": {}}
        self._specs[name] = ToolSpec(
            name=name,
            description=description or f"Execute {name}.",
            parameters=params,
            example_params=example_params or {},
            fn=fn,
            category=category,
            tags=list(tags or []),
            signature=_build_signature(name, params),
        )

    def set_result_callback(self, callback: ResultCallback) -> None:
        self._on_result = callback

    def list_tools(self) -> List[str]:
        return sorted(self._specs.keys())

    # --- Generic Meta-Tool 1: get_tools (instant BM25 retrieval, scales to 100+ tools!) ---
    def get_tools(self, query: str = "", top_k: int = 5) -> Dict[str, Any]:
        """Return top-K matching tools with compact inline signatures (`*`=required, `?`=optional)."""
        q = query.strip().lower()
        # Overview query (e.g. user asked "What can you do?") — keep compact so prompt stays lean!
        if not q or q in {"all", "list", "help", "capabilities", "short keywords", "tools", "everything"}:
            cats: Dict[str, List[str]] = {}
            for s in self._specs.values():
                cats.setdefault(s.category, []).append(s.name)
            return {
                "total_tools": len(self._specs),
                "categories": cats,
            }

        raw_terms = [t for t in re.split(r"\W+", q) if t]
        expanded: List[Tuple[str, float]] = [(t, 1.0) for t in raw_terms]
        for t in raw_terms:
            for syn in _TOOL_SYNONYMS.get(t, []):
                expanded.append((syn, 0.55))

        # BM25-style IDF + field-weighted scoring across name, tags, category, description
        docs: List[Tuple[ToolSpec, List[str], str]] = []
        df: Dict[str, int] = {}
        for spec in self._specs.values():
            doc_str = f"{spec.name.replace('_', ' ')} {spec.name.replace('_', ' ')} {' '.join(spec.tags)} {spec.category} {spec.description}".lower()
            toks = re.findall(r"[a-z0-9]+", doc_str)
            docs.append((spec, toks, doc_str))
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1

        N = max(len(docs), 1)
        avg_dl = sum(len(t) for _, t, _ in docs) / float(N)
        k1, b = 1.2, 0.75

        scored: List[Tuple[float, ToolSpec]] = []
        for spec, toks, doc_str in docs:
            dl = max(len(toks), 1)
            tf_map: Dict[str, int] = {}
            for tok in toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            score = 0.0
            for term, w in expanded:
                tf = tf_map.get(term, 0)
                if tf == 0 and len(term) >= 4 and term in doc_str:
                    tf = 1  # partial stem/substring match
                if tf > 0:
                    idf = math.log(1.0 + (N - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
                    score += w * idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0)))
                if term in spec.name.lower():
                    score += 1.5 * w
            if score > 0.0:
                scored.append((score, spec))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [s for _, s in scored[:top_k]] if scored else list(self._specs.values())[:top_k]
        return {
            "total_tools": len(self._specs),
            "tools": [
                {"name": s.name, "sig": s.signature, "description": s.description}
                for s in chosen
            ],
        }

    # --- Generic Meta-Tool 2: get_tool_detail (instant, synchronous) ---
    def get_tool_detail(self, name: str) -> Dict[str, Any]:
        """Return full parameter schema and usage example for a specific tool."""
        spec = self._specs.get(name)
        if spec is None:
            return {
                "error": f"Unknown tool '{name}'",
                "available_tools": self.list_tools(),
            }
        return {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
            "example_params": spec.example_params,
        }

    @property
    def has_active_tasks(self) -> bool:
        with self._lock:
            return len(self._active_tasks) > 0

    def list_active(self) -> List[ActiveTask]:
        with self._lock:
            return list(self._active_tasks.values())

    def active_tasks_summary(self) -> str:
        now = time.monotonic()
        with self._lock:
            if not self._active_tasks:
                return ""
            parts = []
            for t in self._active_tasks.values():
                elapsed = int(round(now - t.started_at))
                p_str = _compact_params(t.params)
                desc = f"{t.task_id}:{t.tool_name}({p_str} | {elapsed}s | {t.progress})"
                parts.append(desc)
            return "; ".join(parts)

    def cancel_task(self, task_id: str = "all", reason: str = "user_cancelled") -> int:
        if task_id == "all" or not task_id:
            return self.cancel_all(reason=reason)
        cancelled: List[ActiveTask] = []
        with self._lock:
            exact = self._active_tasks.pop(task_id, None)
            if exact is not None:
                cancelled.append(exact)
            else:
                # Also allow cancelling selectively by tool name (e.g. task_id="check_weather")
                target_l = task_id.strip().lower()
                match_ids = [
                    tid for tid, t in self._active_tasks.items()
                    if target_l in t.tool_name.lower()
                ]
                for tid in match_ids:
                    cancelled.append(self._active_tasks.pop(tid))
        for t in cancelled:
            t.cancel_event.set()
            print(f"  [BG-Agent] Cancelled {t.task_id} ({t.tool_name}) ({reason})", flush=True)
        return len(cancelled)

    def cancel_tool(self, tool_name: str, reason: str = "replaced") -> int:
        cancelled: List[ActiveTask] = []
        with self._lock:
            match_ids = [
                tid for tid, t in self._active_tasks.items()
                if t.tool_name == tool_name
            ]
            for tid in match_ids:
                cancelled.append(self._active_tasks.pop(tid))
        for t in cancelled:
            t.cancel_event.set()
            print(f"  [BG-Agent] Cancelled {t.task_id} ({t.tool_name}) ({reason})", flush=True)
        return len(cancelled)

    def cancel_all(self, reason: str = "user_cancelled") -> int:
        with self._lock:
            tasks = list(self._active_tasks.values())
            for t in tasks:
                t.cancel_event.set()
            self._active_tasks.clear()
        if tasks:
            print(f"  [BG-Agent] Cancelled {len(tasks)} in-flight task(s) ({reason})", flush=True)
        return len(tasks)

    # --- Generic Meta-Tool 3: execute (async background execution) ---
    def execute(
        self,
        tool_name: str,
        params: Dict[str, Any],
        replace_active: bool = False,
    ) -> str:
        return self.dispatch(tool_name=tool_name, args=params, replace_active=replace_active)

    def dispatch(
        self,
        tool_name: str,
        args: Dict[str, Any],
        replace_active: bool = False,
    ) -> str:
        # When replace_active=True, cancel in-flight tasks of the SAME tool first (preserving
        # unrelated parallel tasks like weather/deep_research!).
        if replace_active:
            n_same = self.cancel_tool(tool_name, reason=f"replaced_by_{tool_name}")
            if n_same == 0:
                self.cancel_all(reason=f"replaced_by_{tool_name}")

        spec = self._specs.get(tool_name)
        if spec is None:
            spec = self._specs.get("background_lookup")
            args = {"query": f"{tool_name}: {args}"}

        with self._lock:
            self._counter += 1
            task_id = f"task_{self._counter}"
            cancel_ev = threading.Event()
            task_obj = ActiveTask(
                task_id=task_id,
                tool_name=tool_name,
                params=dict(args),
                cancel_event=cancel_ev,
                started_at=time.monotonic(),
                progress="running",
            )
            self._active_tasks[task_id] = task_obj

        print(f"  [BG-Agent] Dispatched {task_id}: execute({tool_name}, {json.dumps(args)})", flush=True)

        def _update_progress(msg: str) -> None:
            with self._lock:
                if task_id in self._active_tasks:
                    self._active_tasks[task_id].progress = msg

        def _runner() -> None:
            t0 = time.monotonic()
            try:
                assert spec is not None
                try:
                    result = spec.fn(args, cancel_ev, _update_progress)
                except TypeError:
                    result = spec.fn(args, cancel_ev)
            except Exception as exc:
                result = {"error": str(exc)}
            elapsed = time.monotonic() - t0

            with self._lock:
                self._active_tasks.pop(task_id, None)

            if cancel_ev.is_set() or result.get("cancelled"):
                print(f"  [BG-Agent] {task_id} ({tool_name}) aborted after {elapsed:.2f}s", flush=True)
                return

            print(f"  [BG-Agent] Completed {task_id} ({tool_name}) in {elapsed:.2f}s", flush=True)
            if self._on_result is not None:
                self._on_result(task_id, tool_name, result)

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        return task_id

    def handle_meta_command(self, cmd: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Execute a parsed command dict.

        Returns:
            (sync_result_or_None, is_async_dispatched)
            - For `get_tools` and `get_tool_detail`, returns `(result_dict, False)` synchronously (<1 ms)
              so the model can immediately inspect the schema and call `execute` in the same turn!
            - For `execute` / `DISPATCH` / `UPDATE_TASK`, spawns async background worker and returns `(None, True)`.
            - For `cancel` / `CANCEL_TASK`, cancels in-flight tasks immediately and returns `(status_dict, False)`.
        """
        action = cmd.get("action", "").upper()
        name = cmd.get("name", "")
        args = cmd.get("args", {}) or {}

        if action == "CANCEL_TASK" or (action == "TOOL" and name == "cancel"):
            n = self.cancel_task(str(args.get("task_id", "all")))
            return {"cancelled_count": n}, False

        if action == "TOOL" and name == "get_tools":
            res = self.get_tools(str(args.get("query", "")))
            names = [t["name"] for t in res.get("tools", [])] or list((res.get("categories") or {}).keys())
            print(f"  [Meta-Tool] get_tools({args.get('query', '')!r}) -> {names}", flush=True)
            return res, False

        if action == "TOOL" and name == "get_tool_detail":
            target = str(args.get("name", args.get("tool", "")))
            res = self.get_tool_detail(target)
            print(f"  [Meta-Tool] get_tool_detail({target!r}) -> keys={list(res.keys())}", flush=True)
            return res, False

        if action == "TOOL" and name == "execute":
            target = str(args.get("name", args.get("tool", ""))).strip()
            params = args.get("params", args.get("arguments", {}))
            if not isinstance(params, dict):
                params = {"value": params}
            # Gracefully unwrap if an LLM accidentally nests get_tools / get_tool_detail inside execute
            if target == "get_tools":
                res = self.get_tools(str(params.get("query", "")))
                names = [t["name"] for t in res.get("tools", [])] or list((res.get("categories") or {}).keys())
                print(f"  [Meta-Tool] get_tools({params.get('query', '')!r}) -> {names}", flush=True)
                return res, False
            if target == "get_tool_detail":
                detail_t = str(params.get("name", params.get("tool", "")))
                res = self.get_tool_detail(detail_t)
                print(f"  [Meta-Tool] get_tool_detail({detail_t!r}) -> keys={list(res.keys())}", flush=True)
                return res, False
            if target not in self._specs:
                err = {
                    "error": f"Unknown tool '{target}'. Only execute registered tools.",
                    "available_tools": self.list_tools(),
                }
                print(f"  [Meta-Tool] Rejected unknown tool {target!r} -> available={self.list_tools()}", flush=True)
                return err, False
            replace = bool(args.get("replace_active", False))
            self.execute(target, params, replace_active=replace)
            return None, True

        # Gracefully dispatch direct `<TOOL name="check_weather" args='{"route": "Pune"}' />` calls too!
        if action == "TOOL" and name in self._specs:
            call_args = dict(args) if isinstance(args, dict) else {"value": args}
            replace = bool(call_args.pop("replace_active", False))
            params = call_args.get("params", call_args)
            if not isinstance(params, dict):
                params = {"value": params}
            self.execute(name, params, replace_active=replace)
            return None, True

        # Backward compatibility with legacy <DISPATCH> / <UPDATE_TASK> tags
        if action == "DISPATCH":
            self.dispatch(name, args, replace_active=False)
            return None, True
        if action == "UPDATE_TASK":
            self.dispatch(name, args, replace_active=True)
            return None, True

        return None, False


def build_default_task_manager(on_result: Optional[ResultCallback] = None) -> AsyncTaskManager:
    mgr = AsyncTaskManager(on_result=on_result)

    # 1. Live Weather (real Open-Meteo worldwide!)
    mgr.register_tool(
        name="check_weather",
        fn=tool_check_weather_live,
        category="weather",
        tags=["weather", "forecast", "temperature", "rain", "wind", "climate", "city", "route"],
        description="Get live current weather, temperature, wind, and today's forecast for any city or route worldwide.",
        parameters={
            "type": "object",
            "properties": {
                "route": {"type": "string", "description": "City name or highway route, e.g. Pune, Mumbai, Denver"},
            },
            "required": ["route"],
        },
        example_params={"route": "Pune"},
    )

    # 2. Live Web Search
    mgr.register_tool(
        name="web_search",
        fn=tool_web_search,
        category="web_and_knowledge",
        tags=["web", "search", "internet", "google", "facts", "news", "answer"],
        description="Search the live web for factual answers, definitions, or quick summaries.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concise search query"},
            },
            "required": ["query"],
        },
        example_params={"query": "capital of Maharashtra"},
    )

    # 3. Live Wikipedia Summary
    mgr.register_tool(
        name="wiki_summary",
        fn=tool_wiki_summary,
        category="web_and_knowledge",
        tags=["wikipedia", "wiki", "encyclopedia", "biography", "history", "explain", "topic"],
        description="Fetch a concise Wikipedia summary for any topic, person, place, or concept.",
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic or entity name"},
            },
            "required": ["topic"],
        },
        example_params={"topic": "Pune"},
    )

    # 4. World Clock / Timezones
    mgr.register_tool(
        name="get_time",
        fn=tool_get_time,
        category="time_and_math",
        tags=["time", "clock", "timezone", "date", "today", "hour"],
        description="Get the exact current local time and date for any city or timezone.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Optional city or timezone (omit for local time)"},
            },
        },
        example_params={"city": "New York"},
    )

    # 5. Safe Math Calculator
    mgr.register_tool(
        name="calculate",
        fn=tool_calculate,
        category="time_and_math",
        tags=["math", "calculate", "calculator", "arithmetic", "percent", "margin", "rate", "multiply", "divide"],
        description="Evaluate math expressions accurately (arithmetic, percentages, margins, rate per mile).",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression, e.g. '2890 / 781'"},
            },
            "required": ["expression"],
        },
        example_params={"expression": "2890 / 781"},
    )

    # 6. Unit Converter
    mgr.register_tool(
        name="convert_units",
        fn=tool_convert_units,
        category="time_and_math",
        tags=["convert", "units", "miles", "kilometers", "km", "celsius", "fahrenheit", "pounds", "kg", "gallons", "liters"],
        description="Convert between miles/km, lbs/kg, Fahrenheit/Celsius, gallons/liters, feet/meters, or mph/kph.",
        parameters={
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Numeric amount to convert"},
                "from_unit": {"type": "string", "description": "Source unit, e.g. miles, F, lbs"},
                "to_unit": {"type": "string", "description": "Target unit, e.g. km, C, kg"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
        example_params={"value": 781, "from_unit": "miles", "to_unit": "km"},
    )

    # 7. Background Countdown Timer
    mgr.register_tool(
        name="set_timer",
        fn=tool_set_timer,
        category="timers_and_notes",
        tags=["timer", "alarm", "countdown", "minutes", "seconds", "remind"],
        description="Start a real non-blocking countdown timer in the background and announce when it finishes.",
        parameters={
            "type": "object",
            "properties": {
                "seconds": {"type": "number", "description": "Duration in seconds"},
                "minutes": {"type": "number", "description": "Optional duration in minutes"},
                "label": {"type": "string", "description": "Optional short timer label"},
            },
        },
        example_params={"seconds": 30, "label": "tea"},
    )

    # 8 & 9. Persistent Voice Notes
    mgr.register_tool(
        name="save_note",
        fn=tool_save_note,
        category="timers_and_notes",
        tags=["note", "notes", "reminder", "todo", "save", "remember", "jot"],
        description="Save a quick note or reminder to local persistent storage.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Note or reminder text"},
            },
            "required": ["text"],
        },
        example_params={"text": "Call broker back at 3 PM"},
    )
    mgr.register_tool(
        name="read_notes",
        fn=tool_read_notes,
        category="timers_and_notes",
        tags=["note", "notes", "reminder", "todo", "read", "list", "saved"],
        description="Read recently saved local notes and reminders.",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Optional max notes to return (default 5)"},
            },
        },
        example_params={},
    )

    # 10 & 11. Local Mac & Workspace Tools
    mgr.register_tool(
        name="system_status",
        fn=tool_system_status,
        category="mac_system",
        tags=["system", "mac", "battery", "cpu", "disk", "storage", "status"],
        description="Check this Mac's live battery percentage, CPU load, and free disk space.",
        parameters={"type": "object", "properties": {}},
        example_params={},
    )
    mgr.register_tool(
        name="search_files",
        fn=tool_search_files,
        category="mac_system",
        tags=["file", "files", "workspace", "find", "code", "project"],
        description="Search for files in the current local workspace by filename or keyword.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Filename or keyword to match"},
            },
            "required": ["query"],
        },
        example_params={"query": "duplex"},
    )

    # 12–16. Freight & Logistics + Deep Research
    mgr.register_tool(
        name="find_loads",
        fn=tool_find_loads,
        category="freight_and_logistics",
        tags=["freight", "load", "loads", "truck", "trailer", "flatbed", "reefer", "dry van", "lane", "dispatch"],
        description=(
            "Search freight load boards by origin and destination. "
            "IMPORTANT: `equipment` is OPTIONAL — NEVER guess flatbed/reefer/dry van if the user did not specify one; "
            "either ask what trailer type they want OR omit `equipment` to see all options."
        ),
        parameters={
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "Pickup city/state, e.g. Dallas"},
                "destination": {"type": "string", "description": "Dropoff city/state, e.g. Atlanta"},
                "equipment": {
                    "type": "string",
                    "enum": ["flatbed", "reefer", "dry van"],
                    "description": "Optional trailer type; omit unless explicitly stated by the user",
                },
            },
            "required": ["origin", "destination"],
        },
        example_params={"origin": "Dallas", "destination": "Atlanta"},
    )
    mgr.register_tool(
        name="book_load",
        fn=tool_book_load,
        category="freight_and_logistics",
        tags=["book", "hold", "reserve", "freight", "load", "broker"],
        description="Place a 15-minute broker hold or booking confirmation on a specific freight load ID.",
        parameters={
            "type": "object",
            "properties": {
                "load_id": {"type": "string", "description": "Load identifier such as LD-4821"},
            },
            "required": ["load_id"],
        },
        example_params={"load_id": "LD-4821"},
    )
    mgr.register_tool(
        name="estimate_route",
        fn=tool_estimate_route,
        category="freight_and_logistics",
        tags=["route", "distance", "miles", "drive", "hours", "hos", "trip"],
        description="Estimate highway distance, drive time, and commercial HOS driving days between two cities.",
        parameters={
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "Starting city"},
                "destination": {"type": "string", "description": "Destination city"},
            },
            "required": ["origin", "destination"],
        },
        example_params={"origin": "Dallas", "destination": "Atlanta"},
    )
    mgr.register_tool(
        name="deep_research",
        fn=tool_deep_research,
        category="research",
        tags=["deep", "research", "market", "analysis", "diesel", "rates", "report"],
        description="Run a multi-stage (~14s) deep market rate, diesel cost, and lane analysis in the background.",
        parameters={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Lane or topic for deep market analysis"},
            },
            "required": ["topic"],
        },
        example_params={"topic": "Denver to Atlanta reefer market rates"},
    )
    mgr.register_tool(
        name="background_lookup",
        fn=tool_background_lookup,
        category="research",
        tags=["lookup", "background", "check", "broker", "credit"],
        description="Run a general asynchronous lookup in the background.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query or task description"},
            },
            "required": ["query"],
        },
        example_params={"query": "broker credit score for ColdChain Express"},
    )
    return mgr


_TAG_RE = re.compile(
    r"[<\[]\s*(?P<tag>TOOL|DISPATCH|UPDATE_TASK|CANCEL_TASK|WAIT|CONTINUE|STOP)(?P<attrs>[^>\]]*?)/?\s*[>\]](?:\s*</(?:TOOL|DISPATCH|UPDATE_TASK|CANCEL_TASK)>)?",
    re.IGNORECASE,
)
_THOUGHT_RE = re.compile(
    r"(?:<\|channel>?thought[\s\S]*?<channel\|>|<think>[\s\S]*?</think>)",
    re.IGNORECASE,
)
_NAME_RE = re.compile(r'name\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_ARGS_RE = re.compile(r"args\s*=\s*(?:'([^']*)'|\"([^\"]*)\")", re.IGNORECASE)


class ToolAwareClauseParser:
    """Incrementally parses streamed LLM text into clean spoken clauses + control/meta-tool commands.

    Strips:
      - Gemma 4 `<|channel>thought ... <channel|>` internal reasoning blocks
      - Full-duplex control tags (`<WAIT />`, `<CONTINUE />`, `<STOP />`)
      - Generic meta-tool tags (`<TOOL name="get_tools|get_tool_detail|execute|cancel" args='...' />`)
      - Legacy tags (`<DISPATCH>`, `<UPDATE_TASK>`, `<CANCEL_TASK>`)
    so none of them ever leak into Kokoro TTS!
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_thought = False

    @staticmethod
    def _clean_spoken(text: str) -> str:
        text = _THOUGHT_RE.sub(" ", text)
        text = re.sub(r"\[(?:interrupted by user|ACTIVE_TASKS[^\]]*|TOOL_(?:META_)?RESULT[^\]]*)\]", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"</?think>|<\|?channel\|?>|thought\b\s*:", " ", text, flags=re.IGNORECASE)
        # Strip emojis / pictographs so TTS never chokes on them
        text = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]+", "", text)
        text = re.sub(r"(?:^|\n)\s*\d+\.\s*", " ", text)
        text = re.sub(r"[*_`#>\[\]]+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _parse_tag(match: re.Match) -> Dict[str, Any]:
        tag = match.group("tag").upper()
        attrs = match.group("attrs") or ""
        if tag in ("WAIT", "CONTINUE", "STOP", "CANCEL_TASK"):
            return {"action": tag, "name": "", "args": {}}

        name_m = _NAME_RE.search(attrs)
        args_m = _ARGS_RE.search(attrs)
        tool_name = name_m.group(1).strip() if name_m else "background_lookup"
        raw_args = (args_m.group(1) or args_m.group(2) or "{}") if args_m else "{}"
        try:
            parsed_args = json.loads(raw_args)
            if not isinstance(parsed_args, dict):
                parsed_args = {"value": parsed_args}
        except Exception:
            parsed_args = {"raw": raw_args}

        return {"action": tag, "name": tool_name, "args": parsed_args}

    def feed(self, piece: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Feed newly streamed text; returns (ready_spoken_clauses, ready_commands)."""
        self._buf += piece
        clauses: List[str] = []
        commands: List[Dict[str, Any]] = []

        # 0. Suppress Gemma 4 <|channel>thought ... <channel|> internal reasoning blocks
        while True:
            if self._in_thought:
                end_idx = self._buf.find("<channel|>")
                if end_idx == -1:
                    if len(self._buf) > 16:
                        self._buf = self._buf[-16:]
                    return clauses, commands
                self._buf = self._buf[end_idx + len("<channel|>") :]
                self._in_thought = False
            else:
                start_idx = self._buf.find("<|channel")
                if start_idx == -1:
                    break
                before = self._clean_spoken(self._buf[:start_idx])
                if before:
                    clauses.append(before)
                self._buf = self._buf[start_idx:]
                end_idx = self._buf.find("<channel|>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("<channel|>") :]
                else:
                    self._in_thought = True
                    return clauses, commands

        # 1. Extract complete inline control & meta-tool tags
        while True:
            m = _TAG_RE.search(self._buf)
            if not m:
                break
            before = self._clean_spoken(self._buf[: m.start()])
            if before:
                clauses.append(before)
            commands.append(self._parse_tag(m))
            self._buf = self._buf[m.end() :]

        # 2. Hold back any incomplete '<' or '[' tag prefix so partial tool tags never leak to TTS
        open_indices = [i for i in (self._buf.find("<"), self._buf.find("[")) if i != -1]
        lt_idx = min(open_indices) if open_indices else -1
        safe_prefix = self._buf[:lt_idx] if lt_idx != -1 else self._buf
        remainder = self._buf[lt_idx:] if lt_idx != -1 else ""

        # 3. Emit complete spoken clauses from safe_prefix (never split decimals like 2.75 or commas like 2,450!)
        if re.search(r"(?:(?<!\d)\.|\.\s+|[!?;:])\s*$", safe_prefix) or (
            re.search(r",\s+$", safe_prefix) and len(safe_prefix.split()) >= 7
        ):
            cleaned = self._clean_spoken(safe_prefix)
            if cleaned:
                clauses.append(cleaned)
            self._buf = remainder

        return clauses, commands

    def flush(self) -> Tuple[List[str], List[Dict[str, Any]]]:
        clauses: List[str] = []
        commands: List[Dict[str, Any]] = []
        if self._in_thought:
            self._buf = ""
            self._in_thought = False
            return clauses, commands

        while True:
            m = _TAG_RE.search(self._buf)
            if not m:
                break
            before = self._clean_spoken(self._buf[: m.start()])
            if before:
                clauses.append(before)
            commands.append(self._parse_tag(m))
            self._buf = self._buf[m.end() :]

        leftover = re.sub(r"<[^>]*$", "", self._buf)
        cleaned = self._clean_spoken(leftover)
        if cleaned:
            clauses.append(cleaned)
        self._buf = ""
        return clauses, commands
