"""Model selection, service switching, protocol and queue regressions."""

import io
import json
import os
import queue
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from amf import assets, host
from amf.controller import Controller
from amf.runtime import Executor, resolve
from amf.store import Store
from test_controller import service as service, run


def test_setup_honors_empty_explicit_directory(tmp_path):
    fallback = tmp_path / "runtime" / "models"
    (fallback / "dit").mkdir(parents=True)
    (fallback / "config.json").write_text("{}")
    wanted = tmp_path / "指定的空目录"
    result = subprocess.run(
        [sys.executable, str(assets.ROOT / "setup.py"), "--models", str(wanted), "--precision", "int8", "--verify"],
        env=dict(os.environ, AMF_HOME=str(fallback.parent), PYTHONUTF8="1"),
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode != 0
    state = json.loads(result.stdout.split("\n", 1)[1])
    assert state["root"] == str(wanted.resolve()) and state["missing"] and not state["ready"]
    assert not wanted.exists() and not (fallback / "lm-int8").exists()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    one, two = tmp_path / "first", tmp_path / "second"
    for r in [one, two]:
        for d in ("dit", "decoder", "lm", "lm-int8"):
            (r / d).mkdir(parents=True)
        (r / "config.json").write_bytes(b'{"model":"ace-music-v1-flash"}')
    (two / "lm-int8" / "test").write_bytes(b"ok")
    monkeypatch.delenv("AMF_MODELS", raising=False)
    monkeypatch.setattr(assets, "model_roots", lambda: [one, two])
    monkeypatch.setattr(
        assets,
        "MANIFEST",
        [
            dict(name="config.json", size=(one / "config.json").stat().st_size),
            *[dict(name=n, size=2) for n in ("lm/test", "lm-int8/test", "drafter/test")],
        ],
    )
    return one, two


def test_auto_ignores_incomplete_earlier_root(roots):
    one, two = roots
    hw = dict(gpus=[dict(index=0, total_bytes=24 << 30, vendor="nvidia", name="nvidia")])
    cfg = resolve({}, hw=hw)
    assert cfg["models"] == str(two) and cfg["disk_precision"] == "int8"
    (one / "lm" / "test").write_bytes(b"x")
    assert resolve({}, hw=hw)["models"] == str(two)
    (one / "lm" / "test").write_bytes(b"ok")
    assert resolve({}, hw=hw)["models"] == str(one)


def test_auto_rejects_empty_preferred_precision(roots):
    _, two = roots
    assert assets.select_weights(str(two), ["bf16", "int8"]) == (two, "int8")
    assert assets.select_weights(str(two), ["bf16"]) == (two, "bf16")


def test_env_and_manual_root_stay_authoritative(roots, monkeypatch):
    one, two = roots
    monkeypatch.setenv("AMF_MODELS", str(one))
    assert assets.select_weights("auto", ["int8"]) == (one, "int8")
    assert assets.select_weights(str(two), ["int8"]) == (two, "int8")
    with pytest.raises(ValueError):
        assets.choose_root(str(two / "unknown"))


def test_drafter_must_belong_to_same_root(roots):
    one, two = roots
    (one / "lm-int8" / "test").write_bytes(b"ok")
    (two / "drafter").mkdir()
    (two / "drafter" / "test").write_bytes(b"ok")
    assert assets.select_weights("auto", ["int8"], True) == (two, "int8")


@pytest.mark.parametrize(
    "body", [{}, {"error": "bad", "result": 12}, {"version": 7}, {"version": 1, "request": []}]
)
def test_reader_invalid_reply_wakes_pending_callers(body):
    fake = Executor.__new__(Executor)
    fake.log = "engine.log"
    fake.lock = threading.Lock()
    fake.events = queue.Queue()
    first, second = Future(), Future()
    fake.replies = {"x": first, "y": second}
    payload = {"version": 1, "request": "x", **body}
    fake.proc = SimpleNamespace(stdout=io.BytesIO(json.dumps(payload).encode() + b"\n"))
    fake._read()
    for f in (first, second):
        assert f.done()
        with pytest.raises(RuntimeError):
            f.result(timeout=0.1)
    assert fake.closed and not fake.replies and fake.events.get_nowait()["kind"] == "exit"


def test_bad_database_does_not_keep_lock(tmp_path):
    db = tmp_path / "amf.sqlite"
    db.write_bytes(b"not sqlite")
    with pytest.raises(sqlite3.DatabaseError) as held:
        Store(tmp_path)
    # Keep the traceback alive while recovering so cleanup cannot rely on GC.
    assert held.value
    db.replace(tmp_path / "preserved")
    s = Store(tmp_path)
    s.close()
    assert (tmp_path / "preserved").read_bytes() == b"not sqlite"


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "_services", {})
    monkeypatch.setattr(host, "home", lambda *_: tmp_path)
    monkeypatch.setattr(host, "resolve", lambda config: dict(models=config["models"]))
    c = host.service("default")
    try:
        yield c
    finally:
        for item in host._services.values():
            item.release(force=True)
            item.store.close()


def test_switch_failure_preserves_original_and_target(owner, tmp_path, monkeypatch):
    c = owner
    out = tmp_path / "目标"
    target = Store(out)
    target.write("settings", {"models": "old"})
    target.close()
    marker = tmp_path / "current"
    marker.write_text("library")
    with monkeypatch.context() as context:
        context.setattr(type(marker), "replace", Mock(side_effect=OSError("pointer failure")))
        with pytest.raises(OSError) as held:
            host.save_settings("default", c, dict(audio=str(out)))
        assert held.value
    assert host.service("default") is c and marker.read_text() == "library"
    assert not c.store.all() and not list(tmp_path.glob("current-*.tmp"))
    other = Store(out)
    try:
        assert other.read("settings") == {"models": "old"}
    finally:
        other.close()


def test_locked_target_leaves_running_library(owner, tmp_path):
    out = tmp_path / "next"
    other = Store(out)
    owner.engine = Mock()
    try:
        with pytest.raises(RuntimeError, match="Another instance"):
            host.save_settings("default", owner, dict(audio=str(out)))
        assert owner.engine is not None and not owner.engine.close.called
    finally:
        other.close()


def test_switch_and_reopen_keep_settings_and_download(owner, tmp_path):
    out = tmp_path / "other"
    previous_download = owner.download
    host.save_settings("default", owner, dict(audio=str(out), launch=dict(loop_depth=1)))
    replacement = host.service("default")
    assert replacement.download is previous_download and replacement.out == out
    assert replacement.settings() == dict(models="auto", loop_depth=1)
    assert (tmp_path / "current").read_text() == "other"
    with pytest.raises(RuntimeError, match="changed"):
        host.save_settings("default", owner, dict(audio=str(out)))


def test_wake_failure_releases_process(tmp_path, monkeypatch):
    engine = Mock(info={"readiness": "cold"}, events=queue.Queue(), closed=False)
    engine.call.side_effect = RuntimeError("wake failed")
    engine.close.side_effect = lambda: engine.events.put(dict(kind="exit", message="closed"))
    c = Controller(tmp_path, factory=lambda *_: engine, check=lambda *_: "ok")
    monkeypatch.setattr(c, "select", lambda _: dict(models="test"))
    try:
        with pytest.raises(RuntimeError, match="wake failed"):
            c.ready()
        assert c.engine is None and c.config is None
        assert c.snapshot()["readiness"] == "failed" and not c.snapshot()["busy"]
        engine.close.assert_called_once()
    finally:
        c.release(force=True)
        c.store.close()


def test_retake_records_own_parameters_and_original(service):
    c = service
    j = run(c, batch=2, seed=99, abc=True)[0]
    branch = c.control(j["id"], "retake", dict(seed=151, seconds=0.31))
    (child,) = c.wait(branch["batch"])
    saved = json.loads(c.export(child["id"], "json").read_text("utf-8"))
    assert saved["request"]["seed"] == 151 and saved["request"]["batch"] == 1
    assert saved["source"] == saved["request"]["source"] == j["id"]
    assert saved["request"]["retake"] == dict(seconds=0.31) and saved["fork"]["seconds"] == 0.24
    assert c.store.get(j["id"]) == j
    for sid in [j["id"], child["id"]]:
        assert [e["status"] for e in c.store.events(sid)["events"] if e["event"] == "status"] == [
            "queued",
            "running",
            "complete",
        ]


def pending(c, group):
    j = c.store.new({"seed": 1, "caption": "testing"}, {}, {})
    j.update(capacity=1, group_key=group, attempt="abc")
    c.store.save(j, status="queued")
    return j["id"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(kind="started", sequence=2),
        dict(kind="progress", data={"event": "audio", "start": 12, "end": 14}),
        dict(kind="checkpoint", file="unknown", samples=0),
        dict(kind="checkpoint", file="state.npz", samples=3),
    ],
)
def test_bad_event_fails_only_its_own_song(tmp_path, bad):
    c = Controller(tmp_path)
    engine = Mock(events=queue.Queue(), closed=False)
    c.engine = engine
    c.info["readiness"] = "ready"
    a, b = pending(c, 1), pending(c, 1)
    c.active.extend([a, b])
    engine.events.put({"sequence": 1, "job": a, "attempt": "abc", **bad})
    for sid in [a, b]:
        engine.events.put(dict(kind="finished", job=sid, sequence=1, attempt="abc", outcome="complete"))
    signal = threading.Event()
    engine.events.put(dict(kind="idle"))
    engine.events.put(dict(kind="barrier", signal=signal))
    reader = threading.Thread(target=c._pump, args=(engine,), daemon=True)
    reader.start()
    try:
        assert signal.wait(4)
        assert c.store.get(a)["status"] == "failed"
        assert c.store.get(b)["status"] == "complete"
        assert c.info["readiness"] == "ready" and not c.snapshot()["busy"]
    finally:
        c.release(force=True)
        engine.events.put({"kind": "exit"})
        reader.join(2)
        c.store.close()


def test_rejected_start_keeps_other_groups(tmp_path):
    c = Controller(tmp_path)
    c.engine = Mock(closed=False)
    c.info["readiness"] = "ready"
    c.engine.call.side_effect = [ValueError("Bad saved state"), dict(accepted=True)]
    a, b = pending(c, 1), pending(c, 2)
    c.waiting.extend([a, b])
    try:
        with c.changed:
            c._schedule()
        assert c.store.get(a)["status"] == "failed" and c.active == [b] and not c.waiting
        assert c.store.get(b)["status"] == "queued"
    finally:
        c.release(force=True)
        c.store.close()
