# streamlit_app.py
import os
import json
import time
import streamlit as st
from agent_core import run_agent
from tools_tb import TBClient, list_devices

st.set_page_config(page_title="ThingsBoard Agent", layout="centered")
st.title("ThingsBoard Agent")

# -----------------------
# Config (secrets/env)
# -----------------------
def get_secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)

with st.sidebar:
    st.header("Configuration")
    tb_url = st.text_input("ThingsBoard URL", get_secret("TB_URL", "https://demo.thingsboard.io"))
    username = st.text_input("Username", get_secret("TB_USERNAME", ""))
    password = st.text_input("Password", get_secret("TB_PASSWORD", ""), type="password")
    model_name = st.text_input("LLM Model (Ollama)", get_secret("LLM_MODEL", "llama3.2:3b"))
    st.caption("Tip: Run `ollama pull llama3.2:3b` and ensure Ollama is running. If you get memory errors, this small model is safe.")

    st.divider()
    st.subheader("Device selection")
    device_options = []
    selected_device_name = None
    selected_device_id = st.session_state.get("selected_device_id", "")

    colA, colB = st.columns([1,1])
    with colA:
        refresh = st.button("Load devices")

    if refresh and tb_url and username and password:
        try:
            tb = TBClient(tb_url, username, password)
            devices = list_devices(tb, page_size=100)
            device_options = [ (d.get("name",""), d["id"]["id"]) for d in devices ]
            st.session_state["device_options"] = device_options
            st.success(f"Loaded {len(device_options)} devices")
        except Exception as e:
            st.error(f"Device list error: {e}")

    device_options = st.session_state.get("device_options", [])

    if device_options:
        names = [n for (n, _) in device_options]
        choice = st.selectbox("Pick a device", ["(use manual ID)"] + names, index=0)
        if choice != "(use manual ID)":
            idx = names.index(choice)
            selected_device_id = device_options[idx][1]
            st.session_state["selected_device_id"] = selected_device_id

    selected_device_id = st.text_input("Device ID (optional if selected above)", selected_device_id or get_secret("TB_DEVICE_ID", ""))

st.divider()

q = st.text_input(
    "Ask something (e.g., 'what is the machine doing now?', 'trend of temperature last 24h', 'what addition should be made to the dashboard?')",
    "",
)

adv = st.expander("Advanced (time window for trends)")
with adv:
    hours = st.number_input("Hours back", min_value=1, max_value=168, value=24, step=1)
    interval_minutes = st.number_input("Aggregation interval (minutes)", min_value=1, max_value=120, value=10, step=1)

col1, col2 = st.columns([1,1])
with col1:
    run_btn = st.button("Run", type="primary")
with col2:
    show_raw = st.checkbox("Show raw data (latest/window)", value=True)

if run_btn:
    if not (tb_url and username and password and q.strip()):
        st.error("Please fill URL, username, password, and your question.")
    else:
        with st.spinner("Contacting ThingsBoard and thinking..."):
            t0 = time.time()
            try:
                result = run_agent(
                    tb_url=tb_url,
                    username=username,
                    password=password,
                    model_name=model_name,
                    user_query=q.strip(),
                    selected_device_id=(selected_device_id or None),
                    hours=int(hours),
                    interval_minutes=int(interval_minutes),
                )
                t1 = time.time()

                st.subheader("Answer")
                st.success(result.get("answer", "No answer produced."))

                meta_cols = st.columns(4)
                meta_cols[0].metric("Intent", result.get("intent", ""))
                meta_cols[1].metric("Key", result.get("selected_key", ""))
                meta_cols[2].metric("Device ID", (result.get("selected_device_id") or "")[:8] + "…")
                meta_cols[3].metric("Latency (s)", f"{t1 - t0:.1f}")

                if show_raw:
                    raw = result.get("telemetry_raw")
                    window = result.get("telemetry_window")
                    plan = result.get("dashboard_plan")

                    if raw:
                        st.subheader("Raw (latest)")
                        st.code(json.dumps(raw, indent=2), language="json")
                    if window:
                        st.subheader("Windowed series (trend)")
                        st.code(json.dumps(window, indent=2), language="json")
                    if plan:
                        st.subheader("Dashboard plan (delta)")
                        st.code(json.dumps(plan, indent=2), language="json")
            except Exception as e:
                st.error(f"Error: {e}")

st.caption("Use .streamlit/secrets.toml for credentials. The agent uses LangGraph for flow + Ollama for local LLM.")
