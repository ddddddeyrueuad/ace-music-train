"""Twenty native worker reuse and recovery checks on the disposable CPU host."""

import json
from pathlib import Path
import time

from native_smoke import api, base, execute, load, s, simple, text, value


def get(path):
    r = s.get(api + path, timeout=30)
    r.raise_for_status()
    return r.json()


def post(path, obj, status=200):
    r = s.post(api + path, json=obj, timeout=30)
    assert r.status_code == status, (path, r.text[:500])
    return r.json()


def loader(**changes):
    node = load(2)["1"]
    node["inputs"].update(device="cpu", runtime="transformers", precision="bf16", load="load now")
    node["inputs"].update(changes)
    return node


def apply(**changes):
    graph = {"1": loader(**changes), "2": text("1", 1)}
    cfg = json.loads(value(execute("load", graph), "2"))
    assert get("info")["readiness"] == "ready"
    active = get("diagnostics")["config"]
    assert {k: v for k, v in active.items() if k != "fingerprint"} == cfg
    return cfg


def control(sid, action):
    result = execute(action, {"1": simple("AMF_Control", session=sid, action=action), "2": text("1", 2)})
    state = json.loads(value(result, "2"))
    assert state["id"] == sid
    return state


def release():
    result = execute("release", {"1": simple("AMF_Release"), "2": text("1", 0)})
    assert value(result, "2") == "released" and get("info")["readiness"] == "cold"


def queue(caption, seed, **changes):
    graph = load(13)
    graph["1"]["inputs"].update(caption=caption, seed=seed, duration=1.28, runtime=["3", 0])
    graph["3"] = loader(**changes)
    return value(execute("queue", graph), "2")


def run(trace, settings):
    def starts():
        return [int(n) for n in trace.read_text("ascii").splitlines()]

    draft = dict(runtime="vllm", precision="int8", drafter=True)
    node = loader(**draft, device="auto", load="on demand")
    graph = {"1": node, "2": simple("AMF_Diagnostics", runtime=["1", 0], verify=False), "3": text("2", 0)}
    model = json.loads(value(execute("missing cache", graph), "3"))["model"]
    assert not model["ready"] and "--prepare-drafter" in model["hint"]
    for name in ("model.safetensors", "config.json", "prepared-v1.json"):
        assert f"lm-int8/.acemusic/drafter/{name}" in model["missing"]
    assert not starts() and get("info")["readiness"] == "cold"
    print("ROUND 1 cold diagnostics list all missing draft artifacts")

    initial = apply()
    original = starts()
    assert len(original) == 1 and initial["tier"] == "CPU"
    print("ROUND 2 one CPU model start", original)
    assert apply() == initial and starts() == original
    print("ROUND 3 replay reuses process")
    cfg = apply(kv_mib=1200, gpu_share=0.4)
    assert cfg["kv_mib"] == 1200 and cfg["gpu_share"] == 0.4 and starts() == original
    print("ROUND 4 inactive vLLM budgets")
    cfg = apply(draft_music=4, draft_text=5)
    assert cfg["draft_music"] == 4 and cfg["draft_text"] == 5 and "kv_mib" not in cfg and starts() == original
    print("ROUND 5 inactive draft lengths and reset budgets")
    cfg = apply(gpu=8)
    assert cfg["gpu"] == 8 and starts() == original
    print("ROUND 6 CPU ignores unused GPU selector")

    g = load(1)
    g["1"]["inputs"].update(runtime=["5", 0], duration=1.28, seed=166)
    g["5"] = loader(load="on demand", draft_music=19)
    g["3"] = text("1", 6)
    result = execute("on demand generation", g)
    song = json.loads(value(result, "3"))
    assert song["status"] == "complete" and song["samples"] == 61440 and song["config"]["draft_music"] == 19
    assert result["2"]["audio"] and starts() == original
    print("ROUND 7 on demand generation records the selected options")
    assert post("settings", settings) == {"restarting": False} and get("settings") == settings
    assert get("info")["readiness"] == "ready" and starts() == original
    print("ROUND 8 save unmodified settings without unloading")

    a = queue("hold first attempt", 371, draft_text=1)
    for _ in range(100):
        if get("sessions/" + a)["samples"] == 30720:
            break
        time.sleep(0.05)
    assert get("info")["running"] == [a] and get("sessions/" + a)["samples"] == 30720 and starts() == original
    print("ROUND 9 active song retains executor")
    b = queue("second", 372, gpu=5, kv_mib=256, draft_music=9)
    state = get("info")
    assert state["running"] == [a] and state["queued"] == [b] and starts() == original
    assert (
        get("sessions/" + a + "/json")["config"]["draft_text"] == 1
        and get("sessions/" + b + "/json")["config"]["gpu"] == 5
    )
    print("ROUND 10 queue accepts different inactive controls and isolates metadata")
    assert not post("settings", settings)["restarting"] and get("info")["running"] == [a]
    print("ROUND 11 repeated save while running")
    assert "Wait for ACE jobs" in post("shutdown", {}, 503)["error"]
    assert "Wait for ACE jobs" in post("settings", {"launch": {"loop_depth": 3}}, 503)["error"]
    assert get("settings") == settings and get("info")["queued"] == [b] and starts() == original
    print("ROUND 12 reject release and real switch while busy")

    assert control(a, "pause")["status"] == "paused"
    assert control(b, "wait")["status"] == "complete" and starts() == original
    print("ROUND 13 paused song yields to queued song")
    control(a, "resume")
    restored = control(a, "wait")
    assert restored["status"] == "complete" and restored["samples"] == 61440
    assert get("sessions/" + a + "/json")["config"]["draft_text"] == 1 and starts() == original
    print("ROUND 14 resume uses the original configuration and process")

    cfg = apply(loop_depth=3)
    assert len(starts()) == 2 and cfg["loop_depth"] == 3 and starts()[1] != original[0]
    print("ROUND 15 changed loop depth replaces worker")
    cfg = apply(loop_depth=3, load="warm up")
    assert cfg["full_warmup"] and len(starts()) == 3
    assert get("startup")["warmup_metrics"]["seed"] == 831001
    print("ROUND 16 full warmup runs after load only")
    assert apply(loop_depth=3, load="verify and warm up") == cfg and len(starts()) == 3
    assert get("startup")["warmup_metrics"]["readiness"] == "ready"
    print("ROUND 17 verified replay keeps warm worker")
    release()
    assert "warmup_metrics" not in get("startup") and not get("info")["busy"]
    print("ROUND 18 release clears warmup state")

    assert post("settings", {"launch": draft})["restarting"]
    audio = Path("examples/input/AMF-Riff.wav").read_bytes()
    upload = s.post(api + "library/upload", data=audio, timeout=40)
    upload.raise_for_status()
    assert upload.json()["samples"] > 0 and get("info")["readiness"] == "cold" and len(starts()) == 3
    print("ROUND 19 audio import works with unprepared saved drafter")
    assert "--prepare-drafter" in post("model/wake", {}, 503)["error"]
    assert get("info")["readiness"] == "cold" and len(starts()) == 3
    assert apply() == initial and len(starts()) == 4
    release()
    print("ROUND 20 failed preflight can recover on valid loader")


if __name__ == "__main__":
    library = Path(".dev/native-sandbox/user/ACE/default/library").resolve()
    if base != "http://127.0.0.1:8298/" or Path(get("settings")["audio"]).resolve() != library:
        raise RuntimeError("Use the isolated CPU host only")
    saved = get("settings")
    original = dict(saved["launch"])
    models = original.pop("models", "auto")
    trace = library / "test-engine-starts"
    trace.touch(exist_ok=False)
    try:
        run(trace, saved)
    finally:
        trace.unlink(missing_ok=True)
        post("settings", dict(models=models, launch=original))
    assert get("settings") == saved and get("info")["readiness"] == "cold"
    print("All 20 engine rounds passed")
