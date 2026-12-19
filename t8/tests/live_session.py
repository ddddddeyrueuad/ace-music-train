"""Exercise the actual GPU workflow against a disposable ComfyUI instance.
AMF_TEST_URL and COMFY_USER can override the local test server and account.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import requests


BASE = os.environ.get("AMF_TEST_URL", "http://127.0.0.1:8297").rstrip("/")
server = requests.Session()
user = os.getenv("COMFY_USER") or next(iter(server.get(BASE + "/users", timeout=5).json().get("users", {})), None)
if user:
    server.headers.update({"Comfy-User": user})


def api(route, data=None):
    method = "GET" if data is None else "POST"
    response = server.request(method, BASE + "/api/amf/api/" + route, json=data, timeout=1800)
    if not response.ok:
        raise RuntimeError(f"{route}: {response.status_code} {response.text[:300]}")
    if "octet-stream" in response.headers.get("Content-Type", ""):
        return response.content
    return response.json()


def until(fn, seconds=1800):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = fn()
        if result:
            return result
        time.sleep(0.2)
    raise TimeoutError("Test deadline exceeded")


def status(ident):
    details = api("sessions/" + ident)
    if details["status"] == "failed":
        raise RuntimeError(details.get("error"))
    return details


def finish(ident, expected="complete"):
    until(lambda: status(ident)["status"] in ("complete", "stopped", "paused"))
    until(lambda: ident not in api("info")["running"])
    d = status(ident)
    print(ident, d["status"], d["samples"], d.get("warnings"), flush=True)
    assert d["status"] == expected
    return d


def pcm(ident, end):
    parts = []
    for i in range(0, end, 480000):
        data = api(f"sessions/{ident}/pcm?start={i}&end={min(i + 480000, end)}&mix=preview")
        assert len(data) == min(end - i, 480000) * 8
        assert np.isfinite(np.frombuffer(data, dtype="<f4")).all()
        parts.append(data)
    return b"".join(parts)


def check_events(ident, total):
    last = cursor = 0
    chunks = []
    while True:
        updates = api(f"sessions/{ident}/events?since={cursor}")["events"]
        for event in updates:
            cursor += 1
            assert event["seq"] == cursor
            if event["event"] == "audio":
                assert event["start"] == last
                last = event["end"]
                chunks.append(last)
        if len(updates) < 256:
            break
    assert last == total
    return chunks


def live():
    report = {}
    out = Path(".dev/live.json")
    out.parent.mkdir(exist_ok=True)
    case = dict(
        caption="Bright instrumental jazz trio, syncopated piano, walking double bass and brushes",
        duration=66,
        seed=42,
        streaming=True,
        steps=8,
    )
    start = time.monotonic()
    sid = api("sessions", case)["id"]
    report["source"] = sid
    print("started", sid, flush=True)
    until(lambda: status(sid)["samples"])
    d = status(sid)
    report["first"] = [d["samples"], round(time.monotonic() - start, 2), d["status"]]
    print("first", report["first"], flush=True)
    assert d["status"] == "running"
    api(f"sessions/{sid}/pause", {})
    paused = finish(sid, "paused")
    before = pcm(sid, paused["samples"])
    assert before
    api(f"sessions/{sid}/resume", {})
    original = finish(sid)
    samples = original["samples"]
    audio = pcm(sid, samples)
    assert audio.startswith(before) and samples > 30 * 48000
    report.update(samples=samples, chunks=check_events(sid, samples), sha256=hashlib.sha256(audio).hexdigest())
    out.write_text(json.dumps(report, indent=2))
    child = api(f"sessions/{sid}/retake", dict(seconds=30, seed=456))["id"]
    branch = finish(child)
    seconds = branch["fork"]["seconds"]
    n = round(seconds * 48000)
    assert seconds == 30.0 and pcm(child, n) == audio[: n * 8]
    assert audio == pcm(sid, samples)
    report.update(child=child, seconds=seconds, retained=n)
    out.write_text(json.dumps(report, indent=2))
    stopped = api("sessions", dict(case, seed=44))["id"]
    until(lambda: status(stopped)["samples"])
    api(f"sessions/{stopped}/stop", {})
    stopped_job = finish(stopped, "stopped")
    assert stopped_job["samples"] and pcm(stopped, stopped_job["samples"])
    report["stopped"] = [stopped, stopped_job["samples"]]
    out.write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    live()
