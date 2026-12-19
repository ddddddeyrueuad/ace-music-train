"""Run against a disposable ComfyUI host. Does not submit model generation."""

import json
import time
from pathlib import Path
import os

import requests

base = os.getenv("AMF_TEST_URL", "http://127.0.0.1:8297").rstrip("/") + "/"
s = requests.Session()
users = list(s.get(base + "users", timeout=10).json().get("users", {}))
if users:
    s.headers["Comfy-User"] = users[0]
api = base + "api/amf/api/"
schema = s.get(base + "api/object_info").json()
nodes = {k: v for k, v in schema.items() if k.startswith("AMF_")}
assert len(nodes) == 31
assert not nodes["AMF_Generate"]["output_node"]
assert not any(n["deprecated"] for n in nodes.values() if "deprecated" in n)
assert not any("/amf.js" in u for u in s.get(base + "api/extensions").json())
assert s.get(api + "studio").status_code == 404
assert s.get(base + "api/amf/studio/test/").status_code == 404
assert s.get(api + "info").json()["readiness"] == "cold"
print("Native extension only", len(nodes), flush=True)


def load(n):
    return json.loads(next(Path("examples/api").glob(f"{n:02d}-*.json")).read_text("utf-8"))


def execute(label, prompt):
    r = s.post(base + "api/prompt", json={"prompt": prompt}, timeout=90)
    assert r.ok, (label, r.text[:500])
    pid = r.json()["prompt_id"]
    deadline = time.monotonic() + 200
    while time.monotonic() < deadline:
        h = s.get(base + "api/history/" + pid, timeout=30).json().get(pid)
        if h:
            assert h["status"]["status_str"] == "success", str(h["status"]["messages"][-1])[:1300]
            print("PASS", label, sorted(h["outputs"]), flush=True)
            return h["outputs"]
        time.sleep(0.4)
    raise TimeoutError(label)


def text(source, slot):
    return dict(class_type="PreviewAny", inputs=dict(source=[source, slot]))


def value(result, node):
    return result[node]["text"][0]


def simple(cls, **inputs):
    return {"class_type": cls, "inputs": inputs}


if __name__ == "__main__":
    d = execute("diagnostics", load(11))
    assert json.loads(value(d, "2"))["model"]["ready"]
    d = execute("library", load(16))
    assert json.loads(value(d, "2"))["workspaces"]
    g = load(15)
    for view in ("staff", "piano roll"):
        g["2"]["inputs"]["view"] = view
        d = execute(view, g)
        assert d["3"]["images"] and d["4"]["audio"]
    g = load(6)
    g = {"1": g["1"], "2": text("1", 0), "3": text("1", 1)}
    d = execute("example", g)
    assert value(d, "2") and value(d, "3")
    g = load(9)
    g["1"]["inputs"]["keyword"] = "no matches 6f89b9e0"
    d = execute("empty matches", g)
    assert "没有匹配" in value(d, "4")
    existing = os.getenv("AMF_TEST_SESSION")
    if existing:
        g = load(9)
        g["1"]["inputs"]["keyword"] = existing
        d = execute("read native preview and cover", g)
        assert existing in value(d, "4") and d["3"]["audio"] and d["6"]["images"]
        g = load(1)
        g["1"] = simple("AMF_ReadSession", session=existing)
        d = execute("native FLAC and ID", g)
        assert d["3"]["audio"][0]["filename"].endswith(".flac") and value(d, "4") == existing
        g = load(14)
        g["1"]["inputs"]["session"] = existing
        d = execute("wait and export", g)
        assert value(d, "2") == "complete"
        if len(users) > 1:
            s.headers["Comfy-User"] = users[1]
            assert s.get(api + "sessions/" + existing).status_code == 404
            s.headers["Comfy-User"] = users[0]
            print("PASS user isolation")
    # Leave an unconnected generation on the graph. Only diagnostics may run.
    g = load(11)
    g["3"] = load(1)["1"]
    g["3"]["inputs"]["caption"] = ""
    d = execute("unused generator", g)
    assert "3" not in d
    assert s.get(api + "info").json()["readiness"] == "cold"
    print("ALL PASSED")
