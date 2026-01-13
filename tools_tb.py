# tools_tb.py
from __future__ import annotations
import time
import requests
from typing import Any, Dict, List, Optional

# -----------------------
# ThingsBoard HTTP Client
# -----------------------
class TBClient:
    def __init__(self, tb_url: str, username: str, password: str):
        self.tb_url = tb_url.rstrip("/")
        self.username = username
        self.password = password
        self.token = self._login()
        self.headers = {"X-Authorization": f"Bearer {self.token}"}

    def _login(self) -> str:
        r = requests.post(
            f"{self.tb_url}/api/auth/login",
            json={"username": self.username, "password": self.password},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["token"]

    def request(self, method: str, path: str, **kw) -> requests.Response:
        """HTTP with token refresh + simple retries for 5xx."""
        url = f"{self.tb_url}{path}"
        for attempt in range(3):
            r = requests.request(method, url, headers=self.headers, timeout=30, **kw)
            if r.status_code == 401 and attempt == 0:
                # refresh once
                self.token = self._login()
                self.headers = {"X-Authorization": f"Bearer {self.token}"}
                continue
            if r.status_code >= 500:
                time.sleep(0.4 * (2 ** attempt))
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()

# -----------------------
# Devices
# -----------------------
def list_devices(tb: TBClient, text_search: str = "", page_size: int = 100, page: int = 0) -> List[Dict]:
    params = {"textSearch": text_search, "pageSize": page_size, "page": page}
    r = tb.request("GET", "/api/tenant/devices", params=params)
    data = r.json()
    return data.get("data", [])

def resolve_device_by_name(tb: TBClient, name: str) -> Optional[Dict]:
    # PoC: exact name match within first page
    for d in list_devices(tb, text_search=name, page_size=100):
        if d.get("name", "").lower() == name.lower():
            return d
    return None

# -----------------------
# Attributes (thresholds/units/tags)
# -----------------------
def get_device_attributes(tb: TBClient, device_id: str, scopes=("SERVER_SCOPE", "SHARED_SCOPE")) -> Dict:
    out: Dict[str, Any] = {}
    for scope in scopes:
        r = tb.request(
            "GET",
            f"/api/plugins/telemetry/DEVICE/{device_id}/values/attributes",
            params={"scope": scope},
        )
        if not r.text:
            continue
        payload = r.json()
        # payload: { "key": [ { "lastUpdateTs":..., "key": "key", "value": ... } ], ... }
        for k, arr in payload.items():
            if arr:
                out[k] = arr[0].get("value")
    return out

def put_device_attributes(tb: TBClient, device_id: str, updates: Dict, scope="SERVER_SCOPE") -> None:
    tb.request(
        "POST",
        f"/api/plugins/telemetry/DEVICE/{device_id}/attributes/{scope}",
        json=updates or {},
    )

def fetch_thresholds_for_keys(tb: TBClient, device_id: str, keys: List[str]) -> Dict[str, Dict]:
    attrs = get_device_attributes(tb, device_id)
    result: Dict[str, Dict] = {}
    for k in keys:
        kmin = attrs.get(f"{k}.min")
        kmax = attrs.get(f"{k}.max")
        unit = attrs.get(f"{k}.unit")
        if kmin is not None or kmax is not None or unit is not None:
            result[k] = {"min": kmin, "max": kmax, "unit": unit}
    return result

# -----------------------
# Telemetry
# -----------------------
def latest_timeseries(tb: TBClient, device_id: str) -> Dict:
    r = tb.request("GET", f"/api/plugins/telemetry/DEVICE/{device_id}/values/timeseries")
    return r.json()

def timeseries_window(
    tb: TBClient,
    device_id: str,
    keys: List[str],
    start_ts: int,
    end_ts: int,
    interval: Optional[int] = None,
    limit: int = 1000,
    agg: str = "NONE",
) -> Dict:
    params = {
        "keys": ",".join(keys),
        "startTs": start_ts,
        "endTs": end_ts,
        "limit": limit,
        "agg": agg,
    }
    if interval:
        params["interval"] = interval
    r = tb.request(
        "GET",
        f"/api/plugins/telemetry/DEVICE/{device_id}/values/timeseries",
        params=params,
    )
    return r.json()

# -----------------------
# Alarms
# -----------------------
def list_device_alarms(tb: TBClient, device_id: str, page_size: int = 100, page: int = 0) -> List[Dict]:
    params = {
        "pageSize": page_size,
        "page": page,
        "sortProperty": "createdTime",
        "sortOrder": "DESC",
    }
    r = tb.request("GET", f"/api/alarm/DEVICE/{device_id}", params=params)
    data = r.json()
    return data.get("data", [])

# -----------------------
# Dashboards (read + plan-only helper)
# -----------------------
def list_dashboards(tb: TBClient, text_search: str = "", page_size: int = 50, page: int = 0) -> List[Dict]:
    params = {"textSearch": text_search, "pageSize": page_size, "page": page}
    r = tb.request("GET", "/api/dashboards", params=params)
    data = r.json()
    return data.get("data", [])

def get_dashboard(tb: TBClient, dashboard_id: str) -> Dict:
    r = tb.request("GET", f"/api/dashboard/{dashboard_id}")
    return r.json()

def propose_dashboard_delta(current_dash_json: Dict, needed_keys: List[str]) -> Dict:
    """PoC: scan widget configs for keys; propose adds for missing ones."""
    existing = set()
    try:
        widgets = (current_dash_json.get("configuration") or {}).get("widgets") or {}
        for _, w in widgets.items():
            try:
                ds = w["config"]["datasources"][0]
                dks = ds.get("dataKeys", [])
                for dk in dks:
                    nm = dk.get("name")
                    if nm:
                        existing.add(nm)
            except Exception:
                continue
    except Exception:
        pass

    add = []
    for k in needed_keys:
        if k not in existing:
            add.append({"type": "status-badge", "key": k, "title": f"{k} status"})
            add.append({"type": "time-series", "key": k, "title": f"{k} (24h)", "window": "24h", "agg": "AVG"})
    return {"add": add, "update": [], "remove": []}

# -----------------------
# RPC (safe)
# -----------------------
ALLOWED_RPC = {"fan_on", "fan_off", "reset_alarm"}

def rpc_oneway(tb: TBClient, device_id: str, method: str, params: Optional[Dict] = None) -> None:
    assert method in ALLOWED_RPC, f"RPC '{method}' not allowed"
    payload = {"method": method, "params": params or {}}
    tb.request("POST", f"/api/plugins/rpc/oneway/{device_id}", json=payload)

# -----------------------
# Rule chain metadata/export (for threshold parsing)
# -----------------------
def export_rule_chain_metadata(tb: TBClient, rule_chain_id: str) -> Dict:
    r = tb.request("GET", f"/api/ruleChain/metadata/{rule_chain_id}")
    return r.json()

def extract_thresholds_from_rule_chain(meta: Dict) -> Dict[str, Dict]:
    """Naive example: scan configuration dicts for keys that look like thresholds."""
    thresholds: Dict[str, Dict] = {}
    for node in meta.get("nodes", []):
        cfg = node.get("configuration", {})
        hit = {}
        for k, v in cfg.items():
            lk = str(k).lower()
            if any(t in lk for t in ("min", "max", "threshold", "limit", "upper", "lower")):
                hit[k] = v
        if hit:
            thresholds[node.get("name", "node")] = hit
    return thresholds
