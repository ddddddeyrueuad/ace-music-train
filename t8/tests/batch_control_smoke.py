"""Twenty checks of isolated per-song control using native ComfyUI queues."""

import json
from pathlib import Path
import time

from native_smoke import api, base, execute, load, s, simple, text, value

sandbox = Path(".dev/native-sandbox").resolve()
if (
    base != "http://127.0.0.1:8298/"
    or Path(s.get(api + "settings", timeout=10).json()["audio"]).resolve() != sandbox / "user/ACE/default/library"
):
    raise RuntimeError("This script is only for the isolated CPU host")


def fetch(route, **query):
    resp = s.get(api + route, params=query, timeout=20)
    resp.raise_for_status()
    return resp


def info():
    return fetch("info").json()


def job(sid):
    return fetch("sessions/" + sid).json()


def prefix(sid):
    return fetch("sessions/" + sid + "/pcm", mix="preview", start=0, end=30720).content


def until(predicate):
    end = time.monotonic() + 20
    while not predicate():
        if time.monotonic() > end:
            raise TimeoutError(info())
        time.sleep(0.05)


def pair(seed, count=2):
    g = load(13)
    g["3"] = load(6)["2"]
    g["3"]["inputs"]["concurrency"] = 2
    g["1"]["inputs"].update(caption="hold first attempt", batch=count, duration=1.28, seed=seed, sampling=["3", 0])
    ids = execute("queue batch", g)["2"]["text"]
    assert len(set(ids)) == len(ids) == count
    until(lambda: all(job(sid)["samples"] == 30720 for sid in ids[:2]))
    state = info()
    assert state["running"] == ids[:2] and state["queued"] == ids[2:]
    assert [job(sid)["options"]["seed"] for sid in ids] == [(seed + i) & 0xFFFFFFFF for i in range(count)]
    return ids


def control(sid, action, expected):
    out = execute(
        action, {"1": simple("AMF_Control", session=sid, action=action), "2": text("1", 1), "3": text("1", 2)}
    )
    result = json.loads(value(out, "3"))
    assert result["id"] == sid and result["status"] == value(out, "2") == expected, (action, result["status"])
    return result


def done(sid, original):
    assert control(sid, "wait", "complete")["samples"] == 61440
    assert prefix(sid) == original
    history = fetch("sessions/" + sid + "/events").json()["events"]
    segments = [(e["start"], e["end"]) for e in history if e["event"] == "audio"]
    assert segments == [(0, 30720), (30720, 61440)], segments
    assert [e["seq"] for e in history] == list(range(1, len(history) + 1))
    assert sum(e.get("status") == "complete" for e in history) == 1


def release():
    until(lambda: not info()["busy"])
    result = execute("release", {"1": simple("AMF_Release"), "2": text("1", 0)})
    assert value(result, "2") == "released" and info()["readiness"] == "cold"


def main():
    a, b = pair(42)
    old = prefix(a)
    print("ROUND 1 concurrent pair")
    control(a, "pause", "paused")
    assert info()["running"] == [b] and info()["current"] == b and info()["busy"]
    print("ROUND 2 paused member removed from running list")
    assert control(a, "wait", "paused")["samples"] == 30720
    assert job(b)["status"] == "running"
    print("ROUND 3 wait returns before sibling finishes")
    control(a, "resume", "queued")
    assert info()["queued"] == [a] and info()["running"] == [b]
    print("ROUND 4 resume during active sibling")
    control(b, "stop", "stopped")
    done(a, old)
    assert job(b)["samples"] == 30720
    print("ROUND 5 preserved prefix after sibling stop")

    a, b = pair(56)
    old = prefix(b)
    control(b, "pause", "paused")
    assert info()["current"] == a
    print("ROUND 6 pause second member")
    control(b, "resume", "queued")
    control(b, "pause", "paused")
    assert info()["queued"] == [] and info()["running"] == [a] and prefix(b) == old
    print("ROUND 7 withdraw queued resume")
    prev = job(b)["seq"]
    control(b, "pause", "paused")
    assert job(b)["seq"] == prev
    print("ROUND 8 repeated pause is a no-op")
    control(b, "resume", "queued")
    control(b, "stop", "stopped")
    assert not info()["queued"] and job(a)["status"] == "running"
    print("ROUND 9 stop requeued member")
    control(a, "stop", "stopped")
    assert prefix(b) == old and job(b)["status"] == "stopped"
    release()
    print("ROUND 10 stopped member remains stopped after release")

    a, b = pair(72)
    g = load(13)
    g["1"]["inputs"].update(caption="pending", duration=1.28, seed=74)
    q = value(execute("queue outside batch", g), "2")
    assert job(q)["status"] == "queued" and info()["queued"] == [q]
    print("ROUND 11 separate submission queued")
    assert control(q, "pause", "paused")["samples"] == 0
    assert info()["running"] == [a, b] and not info()["queued"]
    print("ROUND 12 pause before assignment")
    control(q, "resume", "queued")
    assert info()["queued"] == [q]
    print("ROUND 13 restore waiting song")
    control(a, "stop", "stopped")
    assert job(q)["status"] == "queued" and info()["current"] == b
    print("ROUND 14 stop first member without premature assignment")
    control(b, "stop", "stopped")
    assert control(q, "wait", "complete")["samples"] == 61440
    assert not info()["busy"]
    print("ROUND 15 pending song finishes once")

    a, b, c, d = pair(0xFFFFFFFF, 4)
    old = prefix(a)
    print("ROUND 16 seed wrap and two waiting members")
    control(c, "pause", "paused")
    control(d, "stop", "stopped")
    assert not info()["queued"] and job(c)["samples"] == job(d)["samples"] == 0
    print("ROUND 17 cancel both waiting members independently")
    control(a, "pause", "paused")
    control(b, "stop", "stopped")
    release()
    assert job(a)["status"] == "paused" and prefix(a) == old
    print("ROUND 18 release after pausing with recorded audio")
    result = execute(
        "cold resume",
        {"1": simple("AMF_Resume", session=a), "2": simple("PreviewAudio", audio=["1", 0]), "3": text("1", 5)},
    )
    assert result["2"]["audio"] and value(result, "3") == a
    done(a, old)
    print("ROUND 19 cold resume and native audio preview")
    graph = load(14)
    graph["1"]["inputs"]["session"] = a
    graph["6"] = text("5", 0)
    result = execute("wait and export", graph)
    path = Path(value(result, "6")).resolve()
    assert path.is_relative_to(sandbox / "output") and path.read_bytes().startswith(b"fLaC")
    data = json.loads(path.with_suffix(".json").read_text("utf8"))
    assert data["id"] == a and data["samples"] == 61440
    assert [job(sid)["status"] for sid in (b, c, d)] == ["stopped", "paused", "stopped"]
    control(c, "stop", "stopped")
    release()
    print("ROUND 20 export resumed song and check siblings")
    print("All 20 batch control rounds passed")


if __name__ == "__main__":
    main()
