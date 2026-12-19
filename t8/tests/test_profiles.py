"""Isolated failure, restart and comparison tests for local performance reports."""

import json
import os
from unittest.mock import Mock

import pytest

from amf.controller import Controller
from amf.profile import enrich, markdown
from test_controller import service as service
from test_edges import cold as cold


def write_report(root, token, started=1, **values):
    pid = token * 32
    f = root / "profiles" / pid / "report.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    report = dict(id=pid, status="complete", rows=[], started_at=started)
    report.update(values)
    f.write_text(json.dumps(report), encoding="utf-8")
    return f


def test_recover_all_and_sort_by_start(tmp_path):
    rows = [
        dict(status="ok", samples=[dict(id="01", status="ok", audio_seconds=2, generation_seconds=1)]),
        dict(status="running"),
        dict(status="pending"),
        dict(status="error"),
    ]
    paths = [
        write_report(tmp_path, t, started, status="running", rows=rows, progress={"phase": "load"})
        for t, started in (("a", 8), ("b", 9))
    ]
    other = write_report(tmp_path, "c", 7)
    os.utime(other, (2000000000, 2000000000))
    original = other.read_bytes()
    stamps = []
    for attempt in range(2):
        c = Controller(tmp_path)
        try:
            assert c.profile()["id"] == "b" * 32
            assert [(x["id"][0], x["status"]) for x in c.history()] == [
                ("b", "interrupted"),
                ("a", "interrupted"),
                ("c", "complete"),
            ]
            for path in paths:
                data = json.loads(path.read_text(encoding="utf-8"))
                assert data["progress"] is None
                assert [row["status"] for row in data["rows"]] == ["ok", "interrupted", "interrupted", "error"]
                assert data["rows"][0]["statistics"]["rtf"]["mean"] == 0.5
                assert "interrupted" in path.with_suffix(".md").read_text(encoding="utf-8")
            assert other.read_bytes() == original
            stamps.append([p.stat().st_mtime_ns for p in paths])
        finally:
            c.store.close()
    assert stamps[0] == stamps[1]


@pytest.mark.parametrize(
    "bad",
    [
        {"suite": []},
        {"suite": {"samples": None}},
        {"rows": [dict(status="ok", summary=55)]},
        {"rows": [dict(status="ok", summary={"realtime": "bad"})]},
        {"rows": [dict(status="ok", summary={"stages": {"abc": []}})]},
        {"rows": [dict(status="ok", summary={"stages": {"abc": dict(tok_s=True)}})]},
        {"rows": [dict(status="ok", memory={"device_peak_increase_mib": "bad"})]},
        {"rows": [dict(status="ok", samples=[{"status": "ok"}])]},
        {"rows": [dict(status="ok", statistics="oops")]},
        {"note": "\ud800"},
        {"started_at": float("nan")},
    ],
)
def test_corrupt_report_not_returned_or_rewritten(tmp_path, bad):
    f = write_report(tmp_path, "a", **bad)
    existing = f.read_bytes()
    write_report(tmp_path, "b", 3)
    c = Controller(tmp_path)
    try:
        assert c.profile()["id"] == "b" * 32
        assert len(c.history()) == 1 and "a" * 32 in c.report_errors
        with pytest.raises(KeyError):
            c.profile("a" * 32, compare="reference")
        assert existing == f.read_bytes()
    finally:
        c.store.close()


@pytest.mark.parametrize(
    "args",
    [
        {"full": "false"},
        {"full": 1},
        {"full": None},
        {"full": {}},
        {"selection": {}},
        {"selection": []},
        {"selection": False},
        {"selection": ""},
        {"selection": 0},
    ],
)
def test_invalid_modes_before_opening_executor(cold, args):
    with pytest.raises(ValueError):
        cold.benchmark(args)
    assert not cold.snapshot()["busy"] and cold.profile() is None
    assert not list(cold.report_dir.iterdir())


def test_profile_while_warming_or_waking(cold):
    cold.warm_waiters = 1
    with pytest.raises(RuntimeError, match="current task"):
        cold.benchmark({})
    cold.warm_waiters = 0
    cold.profile_id = "a" * 32
    with pytest.raises(RuntimeError, match="benchmark"):
        cold.ready()
    cold.profile_id = None
    assert cold.engine is None and not cold.profile()


def test_table_preserves_partial_and_failure_info():
    row = dict(
        backend="cpu",
        precision="fp32",
        mode="whole",
        concurrency=1,
        status="error",
        reason="disk | full\r\nretry",
        memory=dict(device_peak_increase_mib=None),
        samples=[
            dict(id="a", status="ok", audio_seconds=4, generation_seconds=2),
            dict(id="b", status="failed", audio_seconds=40, generation_seconds=500),
        ],
    )
    enrich(row)
    result = markdown(dict(id="abc", status="failed", rows=[row], error="child exited"))
    assert row["statistics"]["rtf"]["mean"] == 0.5
    assert r"disk \| full retry" in result and "child exited" in result
    assert "error | 1 / 2" in result and "0.5 | —" in result


def test_dont_compare_memory_between_unidentified_devices(cold):
    row = dict(index=0, status="ok", summary={"realtime": 1}, memory={"device_peak_increase_mib": 1})
    for t in "ab":
        write_report(cold.out, t, rows=[row], suite={"sha256": "same"})
    r = cold.profile("a" * 32, "b" * 32)
    assert r["comparison"]["compatible"] and r["rows"][0]["delta_realtime_percent"] == 0
    assert "delta_device_peak_increase_mib" not in r["rows"][0]


def test_thread_start_failure_never_traps_engine(cold, monkeypatch):
    monkeypatch.setattr(cold, "open_engine", Mock())
    monkeypatch.setattr("amf.profile.Thread", Mock(side_effect=RuntimeError("thread unavailable")))
    with pytest.raises(RuntimeError, match="thread unavailable"):
        cold.benchmark({})
    assert not cold.snapshot()["busy"] and cold.profile()["status"] == "failed"
    assert cold.history()[0]["status"] == "failed"


def test_failed_packets_keep_valid_rows_and_do_not_poison_executor(service, monkeypatch):
    c = service
    engine = c.ready()
    call = engine.call

    def fake(op, data=None):
        if op != "profile":
            return call(op, data)
        pid = data["id"]

        def send(event, **fields):
            engine.events.put(dict(kind="profile", id=pid, event=event, data=fields))

        send(
            "plan",
            suite={"samples": [{"id": "01"}]},
            rows=[dict(index=0, status="pending"), dict(index=1, status="pending")],
        )
        send(
            "row", index=0, status="ok", samples=[dict(id="01", status="ok", audio_seconds=2, generation_seconds=1)]
        )
        if issue == "worker":
            raise RuntimeError("worker crashed")
        if issue == "bad reply":
            return None
        if issue == "malformed nested values":
            send("row", index=1, status="ok", summary={"realtime": "bad"})
        elif issue == "bad sample":
            send("row", index=1, status="ok", samples=[{"status": "ok"}])
        else:
            send("row", index=issue, status="ok")
        return {"status": "complete"}

    monkeypatch.setattr(engine, "call", fake)
    for issue in [-1, True, 3, "worker", "bad reply", "malformed nested values", "bad sample"]:
        pid = c.benchmark({})["id"]
        with c.changed:
            assert c.changed.wait_for(lambda: c.profile_id is None, timeout=10)
        report = c.profile(pid)
        assert report["status"] == "failed" and report.get("error"), (issue, report)
        assert [r["status"] for r in report["rows"]] == ["ok", "interrupted"]
        assert report["completed_samples"] == 1 and report["progress"] is None
        assert report["rows"][0]["statistics"]["rtf"]["mean"] == 0.5
        assert c.snapshot()["readiness"] == "ready" and c.ready() is engine
        if issue == "worker":
            assert "worker crashed" in report["error"]


def test_midrun_write_failure_stops_only_the_report(service, monkeypatch):
    c = service
    engine = c.ready()
    actual = c._save_report

    def save():
        if c.report["rows"]:
            raise OSError("disk full")
        actual()

    monkeypatch.setattr(c, "_save_report", save)

    def fake(op, data):
        assert op == "profile"
        engine.events.put(
            dict(kind="profile", id=data["id"], event="plan", data=dict(rows=[{"status": "pending"}]))
        )
        return {"status": "complete"}

    monkeypatch.setattr(engine, "call", fake)
    pid = c.benchmark({})["id"]
    with c.changed:
        assert c.changed.wait_for(lambda: c.profile_id is None, timeout=10)
    assert c.snapshot()["readiness"] == "ready" and not c.snapshot()["busy"]
    assert (c.report_dir / pid / "cancel").exists()
    assert c.profile(pid)["status"] == c.history()[0]["status"] == "failed"
    assert c.report_errors[pid] == "disk full"
