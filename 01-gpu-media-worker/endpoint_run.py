"""Start, time and stop a Nebius Serverless AI Endpoint from a notebook, through the `nebius` CLI.

One cold start is split the way lesson 05 splits it:
- startup_s: from the `start` call until the Endpoint reports RUNNING (VM, image pull, container start);
- load_s:    from RUNNING until /v1/models answers with a model (weights loaded, server ready).
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone

from common import wait_ready


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _nebius(*args: str) -> str:
    result = subprocess.run(["nebius", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nebius {' '.join(args)} failed: {result.stderr.strip()[-500:]}")
    return result.stdout


def endpoint_status(endpoint_id: str) -> dict:
    """status block of the Endpoint: state and public_endpoints."""
    return json.loads(_nebius("ai", "endpoint", "get", endpoint_id, "--format", "json"))["status"]


def endpoint_spec(endpoint_id: str) -> dict:
    return json.loads(_nebius("ai", "endpoint", "get", endpoint_id, "--format", "json"))["spec"]


def spot_price(platform: str, region: str = "eu-north1") -> dict:
    """Current preemptible price per GPU-hour for a platform in a region."""
    out = _nebius("billing", "v1alpha1", "spot-price", "list", "--all", "--format", "json")
    data = json.loads(out[out.find("{"):])
    for item in data.get("items", []):
        if item.get("region") == region and item.get("compute_instance", {}).get("platform") == platform:
            return {
                "usd_per_gpu_hour": float(item["price"]["value"]),
                "product": item.get("product_title"),
                "effective_time": item.get("effective_time"),
                "checked_at": _now(),
            }
    raise LookupError(f"No spot price for {platform} in {region}")


def start_and_time(endpoint_id: str, token: str, deadline_s: int = 1800, poll_s: float = 3.0) -> dict:
    """Start a STOPPED Endpoint and time startup and model load. Returns a timeline dict."""
    state = endpoint_status(endpoint_id)["state"]
    if state != "STOPPED":
        raise RuntimeError(f"Endpoint is {state}, expected STOPPED: a warm start would not measure a cold start")

    t0 = time.monotonic()
    timeline = {"start_called_at": _now(), "states": []}
    _nebius("ai", "endpoint", "start", endpoint_id, "--async")

    last = None
    while True:
        if time.monotonic() - t0 > deadline_s:
            raise TimeoutError(f"Not RUNNING after {deadline_s} s (last state {last}): check logs, then stop it")
        status = endpoint_status(endpoint_id)
        state = status["state"]
        if state != last:
            elapsed = round(time.monotonic() - t0, 1)
            timeline["states"].append({"state": state, "at": _now(), "elapsed_s": elapsed})
            print(f"{elapsed:7.1f} s  {state}")
            last = state
        if state == "RUNNING":
            break
        if state in ("ERROR", "FAILED"):
            raise RuntimeError(f"Endpoint went to {state}: run `nebius ai endpoint logs {endpoint_id}`, then stop it")
        time.sleep(poll_s)
    t1 = time.monotonic()

    # public_endpoints also lists a raw "ip:port" entry; use the https tunnel URL
    base = next(u for u in status["public_endpoints"] if u.startswith("https://")).rstrip("/")
    models = wait_ready(base, token, deadline_s=max(60, int(deadline_s - (t1 - t0))))
    t2 = time.monotonic()
    print(f"{t2 - t0:7.1f} s  model ready: {[m.get('id') for m in models['data']]}")

    timeline.update(
        base_url=base,
        running_at_s=round(t1 - t0, 1),
        ready_at=_now(),
        startup_s=round(t1 - t0, 1),
        load_s=round(t2 - t1, 1),
    )
    return timeline


def stop(endpoint_id: str) -> str:
    _nebius("ai", "endpoint", "stop", endpoint_id)
    state = endpoint_status(endpoint_id)["state"]
    print("Endpoint state:", state)
    return state
