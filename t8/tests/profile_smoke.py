"""20 local profile API and native queue checks. Requires the isolated CPU profile fixture."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from native_smoke import api, base, execute, load, s, simple, text, value

root = Path(".dev/native-sandbox/user/ACE/default/library").resolve()
if base != "http://127.0.0.1:8298/" or Path(s.get(api + "settings", timeout=15).json()["audio"]).resolve() != root:
    raise RuntimeError("Only run against the isolated native sandbox")


def get(route, **query):
    response = s.get(api + route, params=query, timeout=30)
    response.raise_for_status()
    return response.json()


def post(route, status=200, **data):
    response = s.post(api + route, json=data, timeout=30)
    assert response.status_code == status, (route, response.status_code, response.text[:400])
    return response.json()


def wait(pid, *, phase=None):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        report = get("profile", id=pid)
        if phase:
            if (report.get("progress") or {}).get("phase") == phase:
                return report
            assert report["status"] == "running", report.get("error")
        elif report["status"] != "running":
            assert report["progress"] is None and not get("info")["busy"]
            return report
        time.sleep(0.1)
    raise TimeoutError(pid)


def diagnostics():
    return json.loads(value(execute("native diagnostics", load(11)), "2"))


def prepare(tmp):
    for i, name in enumerate("abcd"):
        pid = name * 32
        path = tmp / "profiles" / pid / "report.json"
        path.parent.mkdir(parents=True)
        d = dict(
            id=pid,
            started_at=10 - i,
            status="running",
            progress=dict(phase="generate"),
            rows=[dict(index=0, status="running", samples=[]), dict(index=1, status="pending", samples=[])],
        )
        if name == "c":
            d.update(status="complete", rows=[], progress=None)
        if name == "d":
            d["suite"] = []
        path.write_text(json.dumps(d), "utf-8")
        os.utime(path, (1000 + i, 1000 + i))
    return path


def run(tmp):
    invalid = prepare(tmp)
    bad = invalid.read_bytes()
    post("settings", audio=str(tmp))
    assert get("profile")["id"] == "a" * 32
    history = get("profile/history")
    assert [(p["id"][0], p["status"]) for p in history] == [
        ("a", "interrupted"),
        ("b", "interrupted"),
        ("c", "complete"),
    ]
    print("ROUND 1 restart recovers all active reports in start order")

    for pid in ("a" * 32, "b" * 32):
        report = get("profile", id=pid)
        assert report["progress"] is None and [r["status"] for r in report["rows"]] == ["interrupted"] * 2
        assert "interrupted" in (tmp / "profiles" / pid / "report.md").read_text("utf-8")
    print("ROUND 2 interrupted rows and Markdown persisted")

    assert s.get(api + "profile", params=dict(id="d" * 32, compare="reference"), timeout=15).status_code == 404
    assert "d" * 32 in diagnostics()["report_errors"] and invalid.read_bytes() == bad
    print("ROUND 3 bad report isolated by native diagnostics")

    for data in (dict(full="false"), dict(full=1), dict(selection={}), dict(selection=[]), dict(selection=False)):
        assert post("profile", 400, **data)["error"]
    assert len(get("profile/history")) == 3 and get("info")["readiness"] == "cold"
    print("ROUND 4 invalid mode or empty selection creates no task")

    catalog = get("profile/options")
    device = catalog["devices"][0]
    assert device["name"] == "AMF CPU fixture" and device["lm"] == "fixture", "Missing test-only profile backend"
    assert catalog["defaults"] == ["01", "03", "07", "10"] and len(catalog["samples"]) == 10
    selected = dict(
        device=device["id"], samples=["01", "03"], bits=[8, 16], modes=["stream", "whole"], concurrency=[1]
    )
    for mismatch in (dict(concurrency=[True]), dict(bits=[4]), dict(samples=["unknown"]), dict(modes=["bad"])):
        assert post("profile", 400, selection={**selected, **mismatch})["error"]
    assert len(get("profile/history")) == 3
    print("ROUND 5 catalog and invalid custom choices")

    ref = get("profile", id="reference")
    assert ref["id"] == "reference" and ref["rows"][0]["statistics"]["rtf"]["mean"] > 0
    md = s.get(api + "profile/report.md", params={"id": "reference"}, timeout=15)
    assert md.ok and "reference" in md.text and "10 / 10" in md.text
    print("ROUND 6 bundled reference report and download")

    pid = post("profile", full=False)["id"]
    first = wait(pid)
    assert first["status"] == "complete" and first["profile_mode"] == "quick", first.get("error")
    assert first["completed_samples"] == first["resolved_samples"] == first["total_samples"] == 4
    assert get("profile")["id"] == pid
    print("ROUND 7 quick run with four fixed songs")

    row = first["rows"][0]
    stats = row["statistics"]
    assert stats["rtf"] == dict(n=4, mean=0.5, sd=0) and stats["speed"] == 2
    assert stats["ar_seconds"]["mean"] == 3 and stats["dit_seconds"]["mean"] == 2
    assert stats["decoder_seconds"]["mean"] == 0.25
    assert stats["ar_stages"]["music"]["first_token_seconds"]["mean"] == 0.125
    print("ROUND 8 RTF, stage, timing and decoder statistics")

    small = get("profile", id=pid, compact=1)["rows"][0]
    assert small["sample_count"] == 4 and len(small["song_rates"]) == 4
    assert "samples" not in small and "series" not in small["memory"]
    assert get("profile", id=pid) == first
    print("ROUND 9 compact form leaves full report untouched")

    export = s.get(api + "profile/report.md", params={"id": pid}, timeout=15)
    assert export.ok and "attachment" in export.headers["Content-Disposition"]
    folder = tmp / "profiles" / pid
    assert json.loads((folder / "report.json").read_text("utf-8")) == first
    assert (folder / "report.md").read_text("utf-8") == export.text and "ok | 4 / 4" in export.text
    assert not list(folder.glob("*.tmp"))
    print("ROUND 10 JSON and Markdown agree on disk and over HTTP")

    custom = wait(post("profile", selection=selected)["id"])
    assert custom["profile_mode"] == "custom" and custom["status"] == "complete"
    assert {(r["bits"], r["mode"]) for r in custom["rows"]} == {
        (b, m) for b in (8, 16) for m in ("stream", "whole")
    }
    assert custom["total_samples"] == custom["completed_samples"] == 8
    print("ROUND 11 two songs, two precisions and both playback modes")

    other = wait(post("profile", selection=selected)["id"])
    compared = get("profile", id=other["id"], compare=custom["id"], compact=1)
    assert compared["comparison"]["compatible"]
    for r in compared["rows"]:
        assert r["delta_realtime_percent"] == r["delta_device_peak_increase_mib"] == 0
        assert r["delta_stage_tok_s"] == {"plan": 0, "abc": 0, "music": 0}
    print("ROUND 12 compatible historical comparison")

    different = get("profile", id=pid, compare=custom["id"])
    assert not different["comparison"]["compatible"] and "delta_stage_tok_s" not in different["rows"][0]
    assert not get("profile", id=pid, compare="reference")["comparison"]["compatible"]
    print("ROUND 13 incompatible suites produce no deltas")

    running = post("profile", full=True)["id"]
    try:
        live = wait(running, phase="generate")
        assert live["profile_mode"] == "full" and get("info")["busy"]
        assert diagnostics()["readiness"] == "profiling"
        print("ROUND 14 native diagnostics show live profiling")

        for route, data in (
            ("profile", {}),
            ("model/wake", {}),
            ("sessions", dict(caption="blocked")),
            ("shutdown", {}),
        ):
            assert post(route, 503, **data)["error"]
        assert not get("sessions")["sessions"] and get("info")["readiness"] == "profiling"
        print("ROUND 15 overlapping wake, generate, release and second run blocked")

        assert post("profile/stop", 400, id=pid)["error"]
        assert get("profile", id=running)["status"] == "running"
        print("ROUND 16 wrong cancellation ID does not stop the active run")
    finally:
        if get("profile", id=running)["status"] == "running":
            assert post("profile/stop", id=running)["stopping"]
        stopped = wait(running)
    assert stopped["status"] == "stopped" and get("info")["readiness"] == "cold"
    assert not any(r["status"] in ("running", "pending") for r in stopped["rows"])
    assert "Stopped by user" in (tmp / "profiles" / running / "report.md").read_text("utf-8")
    print("ROUND 17 cancellation preserves partial report and clears busy state")

    graph = load(1)
    graph["1"]["inputs"].update(duration=1.28, seed=41)
    graph["3"] = text("1", 6)
    out = execute("generation after cancellation", graph)
    assert out["2"]["audio"] and json.loads(value(out, "3"))["samples"] == 61440
    assert get("info")["readiness"] == "ready"
    print("ROUND 18 native generation can start after cancellation")

    execute("release", {"1": simple("AMF_Release", after=value(out, "4"))})
    assert get("info")["readiness"] == "cold"
    post("settings", audio=str(root))
    assert not get("profile/history")
    post("settings", audio=str(tmp))
    assert get("profile")["id"] == running and get("profile")["status"] == "stopped"
    assert get("profile", id=pid) == first and invalid.read_bytes() == bad
    assert "d" * 32 in diagnostics()["report_errors"]
    print("ROUND 19 release and library switch retain historical results")


def main():
    assert not get("profile/history") and get("info")["readiness"] == "cold"
    settings = get("settings")
    launch = dict(settings["launch"])
    models = launch.pop("models", "auto")
    with TemporaryDirectory(dir=root.parent, prefix="profile-test-") as name:
        try:
            run(Path(name))
        finally:
            if Path(get("settings")["audio"]).resolve() != root:
                post("settings", audio=str(root), models=models, launch=launch)
    assert get("settings") == settings and not get("profile/history")
    assert get("info")["readiness"] == "cold" and "d" * 32 not in diagnostics()["report_errors"]
    print("ROUND 20 clean return to isolated host library")
    print("All 20 profile rounds passed")


if __name__ == "__main__":
    main()
