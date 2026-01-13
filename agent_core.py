# agent_core.py
from __future__ import annotations
import os
import json
import math
import time
from typing import Optional, TypedDict, Dict, Any, List, Literal

from sentence_transformers import SentenceTransformer, util
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

from tools_tb import (
    TBClient,
    list_devices,
    latest_timeseries,
    timeseries_window,
    fetch_thresholds_for_keys,
    get_dashboard,
    propose_dashboard_delta,
)

# -----------------------
# Singletons (perf)
# -----------------------
_EMB: Optional[SentenceTransformer] = None
def get_embed():
    global _EMB
    if _EMB is None:
        _EMB = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMB

_LLM: Optional[ChatOllama] = None
def get_llm(model_name: str):
    global _LLM
    if _LLM is None or getattr(_LLM, "_model_name", None) != model_name:
        _LLM = ChatOllama(
            model=model_name,
            model_kwargs={"num_ctx": 2048, "num_predict": 128},  # memory-safe defaults
        )
        _LLM._model_name = model_name  # type: ignore
    return _LLM

# -----------------------
# State
# -----------------------
class AppState(TypedDict, total=False):
    user_query: str
    intent: Literal["simple", "trend", "dashboard", "control"]
    selected_device_id: Optional[str]
    selected_device_name: Optional[str]
    selected_key: Optional[str]
    selected_keys: Optional[List[str]]
    time_window: Optional[Dict[str, int]]   # {"startTs":..., "endTs":..., "interval": ...}
    thresholds: Optional[Dict[str, Dict[str, Any]]]
    telemetry_raw: Optional[Dict[str, Any]]
    telemetry_window: Optional[Dict[str, Any]]
    dashboard_plan: Optional[Dict[str, Any]]
    answer: Optional[str]

# -----------------------
# Utility
# -----------------------
def _now_ms() -> int:
    return int(time.time() * 1000)

def build_time_window(hours: int = 24, interval_minutes: int = 5) -> Dict[str, int]:
    end_ts = _now_ms()
    start_ts = end_ts - hours * 3600 * 1000
    interval = interval_minutes * 60 * 1000
    return {"startTs": start_ts, "endTs": end_ts, "interval": interval}

def get_best_matching_key(tb: TBClient, device_id: str, query: str) -> Optional[str]:
    latest = latest_timeseries(tb, device_id)
    keys = list(latest.keys())
    if not keys:
        return None
    emb = get_embed()
    kvec = emb.encode(keys, normalize_embeddings=True)
    qvec = emb.encode(query, normalize_embeddings=True)
    scores = util.cos_sim(qvec, kvec)[0]
    idx = scores.argmax().item()
    return keys[idx]

# -----------------------
# Prompts
# -----------------------
ANALYSIS_PROMPT = PromptTemplate(
    input_variables=["name", "val", "val_type", "user_query", "unit"],
    template=(
        "You are an industrial machine assistant.\n"
        "Telemetry key: {name}\n"
        "Value type: {val_type}\n"
        "Current value: {val} {unit}\n\n"
        "User question: {user_query}\n\n"
        "Rules:\n"
        "- If categorical (e.g., 'Running', 'Stopped'), answer directly using that term.\n"
        "- If numeric, state the exact value plainly with unit if provided.\n"
        "- Do not invent thresholds. If thresholds are provided elsewhere, mention them only if they are known.\n"
        "- One short sentence."
    ),
)

TREND_PROMPT = PromptTemplate(
    input_variables=["name", "summary", "user_query", "unit"],
    template=(
        "You are an industrial machine assistant.\n"
        "Key: {name}\n"
        "Trend summary: {summary}\n"
        "Unit: {unit}\n\n"
        "User question: {user_query}\n\n"
        "Rules:\n"
        "- Summarize trend concisely (rising/falling/flat) and mention min/max if available.\n"
        "- One short sentence."
    ),
)

# -----------------------
# Nodes
# -----------------------
def route_intent(state: AppState) -> AppState:
    q = (state.get("user_query") or "").lower()
    if any(t in q for t in ["trend", "last 24", "last day", "past", "history", "compare"]):
        state["intent"] = "trend"
    elif any(t in q for t in ["dashboard", "widget", "add", "improve", "plan"]):
        state["intent"] = "dashboard"
    elif any(t in q for t in ["turn on", "turn off", "rpc", "control"]):
        state["intent"] = "control"
    else:
        state["intent"] = "simple"
    return state

def make_select_device(tb: TBClient, default_device_id: Optional[str] = None):
    def select_device(state: AppState) -> AppState:
        if state.get("selected_device_id"):
            return state
        if default_device_id:
            state["selected_device_id"] = default_device_id
            return state
        # fallback: pick first device
        devs = list_devices(tb, page_size=50)
        if devs:
            state["selected_device_id"] = devs[0]["id"]["id"]
            state["selected_device_name"] = devs[0].get("name")
        return state
    return select_device

def make_pick_key(tb: TBClient):
    def pick_key(state: AppState) -> AppState:
        did = state.get("selected_device_id")
        if not did:
            return state
        k = get_best_matching_key(tb, did, state["user_query"])
        state["selected_key"] = k
        state["selected_keys"] = [k] if k else []
        return state
    return pick_key

def make_fetch_latest(tb: TBClient):
    def fetch_latest(state: AppState) -> AppState:
        did = state.get("selected_device_id")
        key = state.get("selected_key")
        if not (did and key):
            return state
        # reuse latest_timeseries to keep network small
        data = latest_timeseries(tb, did)
        state["telemetry_raw"] = data
        raw_list = data.get(key, [])
        val = raw_list[0]["value"] if raw_list else None
        if val is None:
            state["answer"] = f"No recent value for {key}."
            return state
        # detect type
        val_type = "numeric"
        try:
            float(val)
        except Exception:
            val_type = "categorical"
        # store minimal info for analyzer
        state["selected_keys"] = [key]
        state["thresholds"] = {}  # filled by dedicated node if you add it
        # patch for unit if thresholds exist later
        unit = ""
        if state.get("thresholds", {}).get(key, {}).get("unit"):
            unit = state["thresholds"][key]["unit"] or ""
        # produce final sentence via LLM
        llm = get_llm(state.get("model_name", "llama3.2:3b"))  # set by run_agent
        prompt = ANALYSIS_PROMPT.format(
            name=key,
            val=val,
            val_type=val_type,
            unit=unit,
            user_query=state["user_query"],
        )
        out = llm.invoke(prompt)
        state["answer"] = out.content.strip()
        return state
    return fetch_latest

def make_fetch_trend(tb: TBClient):
    def fetch_trend(state: AppState) -> AppState:
        did = state.get("selected_device_id")
        key = state.get("selected_key")
        if not (did and key):
            return state
        tw = state.get("time_window") or build_time_window(24, 10)
        window = timeseries_window(
            tb, did, [key], tw["startTs"], tw["endTs"], tw.get("interval"), agg="AVG"
        )
        state["telemetry_window"] = window
        # simple trend calc
        series = window.get(key, [])
        nums = []
        for item in series:
            try:
                nums.append(float(item["value"]))
            except Exception:
                pass
        if len(nums) < 2:
            state["answer"] = f"Not enough numeric data for {key} trend."
            return state
        slope = (nums[-1] - nums[0]) / max(1, len(nums) - 1)
        direction = "rising" if slope > 0 else "falling" if slope < 0 else "flat"
        summary = f"{direction}; min={min(nums):.2f}, max={max(nums):.2f}"
        unit = ""
        if state.get("thresholds", {}).get(key, {}).get("unit"):
            unit = state["thresholds"][key]["unit"] or ""
        llm = get_llm(state.get("model_name", "llama3.2:3b"))
        out = llm.invoke(TREND_PROMPT.format(name=key, summary=summary, user_query=state["user_query"], unit=unit))
        state["answer"] = out.content.strip()
        return state
    return fetch_trend

def make_dashboard_introspect(tb: TBClient, dashboard_id: Optional[str] = None):
    def dashboard_node(state: AppState) -> AppState:
        # If you know a target dashboard, pass it; otherwise pick first.
        dash = None
        if dashboard_id:
            dash = get_dashboard(tb, dashboard_id)
        else:
            # no-op if none available (kept simple for PoC)
            pass
        keys = state.get("selected_keys") or ([state["selected_key"]] if state.get("selected_key") else [])
        plan = propose_dashboard_delta(dash or {}, keys)
        state["dashboard_plan"] = plan
        # append plan to answer for demo
        base = state.get("answer") or ""
        add_count = len(plan.get("add", []))
        state["answer"] = (base + ("" if base.endswith(".") or base == "" else ".") + f" Proposed dashboard changes: {add_count} items to add.").strip()
        return state
    return dashboard_node

# -----------------------
# Graph assembly
# -----------------------
def build_graph(tb: TBClient, model_name: str):
    graph = StateGraph(AppState)

    graph.add_node("route_intent", route_intent)
    graph.add_node("select_device", make_select_device(tb))
    graph.add_node("pick_key", make_pick_key(tb))
    graph.add_node("fetch_latest", make_fetch_latest(tb))
    graph.add_node("fetch_trend", make_fetch_trend(tb))
    graph.add_node("dashboard", make_dashboard_introspect(tb))

    graph.set_entry_point("route_intent")
    graph.add_edge("route_intent", "select_device")
    graph.add_edge("select_device", "pick_key")

    def branch_after_key(state: AppState):
        intent = state.get("intent")
        if intent == "trend":
            return "fetch_trend"
        if intent == "dashboard":
            return "dashboard"
        return "fetch_latest"

    graph.add_conditional_edges("pick_key", branch_after_key, {
        "fetch_trend": "fetch_trend",
        "dashboard": "dashboard",
        "fetch_latest": "fetch_latest",
    })

    # end from any of these
    graph.add_edge("fetch_latest", END)
    graph.add_edge("fetch_trend", END)
    graph.add_edge("dashboard", END)

    return graph.compile()

# -----------------------
# Public entrypoint
# -----------------------
def run_agent(
    tb_url: str,
    username: str,
    password: str,
    model_name: str,
    user_query: str,
    selected_device_id: Optional[str] = None,
    hours: Optional[int] = None,
    interval_minutes: Optional[int] = None,
) -> AppState:
    tb = TBClient(tb_url, username, password)

    app = build_graph(tb, model_name)
    state_in: AppState = {
        "user_query": user_query,
        "selected_device_id": selected_device_id,
        "time_window": build_time_window(hours or 24, interval_minutes or 10),
        "answer": None,
        "model_name": model_name,  # injected for LLM getter
    }  # type: ignore
    result: AppState = app.invoke(state_in)
    # keep a little metadata for UI
    return {
        **result,
        "selected_device_id": result.get("selected_device_id", selected_device_id),
    }
