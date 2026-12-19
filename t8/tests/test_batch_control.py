"""Interleavings between per-song completion and the executor's group-idle event."""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from test_controller import service as service
from test_edges import cold as cold
from test_startup import pending


def start_pair(c):
    ids = c.submit(dict(caption="hold first attempt", seed=9, batch=2, concurrency=2))["batch"]
    with c.changed:
        assert c.changed.wait_for(lambda: all(c.store.get(sid)["samples"] == 30720 for sid in ids), timeout=12)
    return ids


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_queue_position_survives_failed_write(cold, monkeypatch, action):
    ids = [pending(cold, i) for i in range(3)]
    cold.waiting.extend(ids)
    with monkeypatch.context() as m:
        m.setattr(cold.store, "save", Mock(side_effect=OSError("disk busy")))
        with pytest.raises(OSError, match="disk busy"):
            cold.control(ids[1], action)
    assert cold.snapshot()["queued"] == ids and cold.store.get(ids[1])["status"] == "queued"
    cold.control(ids[1], action)
    assert cold.snapshot()["queued"] == [ids[0], ids[2]]


def test_finished_member_stays_reserved_until_idle(cold):
    c = cold
    a, b = pending(c, 1), pending(c, 1)
    c.engine = Mock(closed=False)
    c.active.append(a)
    c.waiting.append(b)
    c.info["readiness"] = "ready"
    with c.changed:
        c._apply(dict(job=a, attempt="abc", sequence=1, kind="finished", outcome="paused"))
        state = c.snapshot()
        assert state["busy"] and state["running"] == [] and state["current"] is None
        assert state["queued"] == [b]
        c._schedule()
        c.engine.call.assert_not_called()
        with pytest.raises(RuntimeError, match="jobs"):
            c.release()


def test_early_resume_is_queued_once(service):
    c = service
    a, b = start_pair(c)
    c.control(a, "pause")
    (frozen,) = c.wait([a], drain_group=False)
    assert frozen["status"] == "paused"
    before = c.playback(a, 0, 30720)
    assert c.snapshot()["current"] == b and c.snapshot()["running"] == [b]
    assert c.control(a, "resume")["status"] == "queued"
    with pytest.raises(ValueError, match="paused"):
        c.control(a, "resume")
    with c.changed:
        c._apply(
            dict(
                job=a,
                attempt=frozen["attempt"],
                sequence=frozen["engine_seq"] + 1,
                kind="finished",
                outcome="failed",
            )
        )
    assert c.store.get(a)["status"] == "queued"
    assert c.snapshot()["queued"] == [a] and c.snapshot()["running"] == [b]
    c.control(b, "stop")
    resumed, stopped = c.wait([a, b])
    assert (resumed["status"], stopped["status"]) == ("complete", "stopped")
    assert resumed["attempt"] != frozen["attempt"] and resumed["samples"] == 61440
    assert c.playback(a, 0, 30720) == before and not c.snapshot()["busy"]
    assert [e["status"] for e in c.store.events(a)["events"] if e["event"] == "status"] == [
        "queued",
        "running",
        "pausing",
        "paused",
        "queued",
        "running",
        "complete",
    ]


def test_concurrent_resumes_only_assign_once(service):
    c = service
    a, b = start_pair(c)
    c.control(b, "pause")
    assert c.wait([b], drain_group=False)[0]["status"] == "paused"

    def resume(_):
        try:
            return c.control(b, "resume")["status"]
        except ValueError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(resume, range(4)))
    assert replies.count("queued") == 1 and replies.count("rejected") == 3
    assert c.snapshot()["queued"] == [b] and c.snapshot()["running"] == [a]
    c.control(b, "stop")
    c.control(a, "stop")
    assert [j["status"] for j in c.wait([a, b])] == ["stopped", "stopped"]


@pytest.mark.parametrize("action", ["resume", "retake"])
def test_cold_restart_supports_interrupt(service, monkeypatch, action):
    c = service
    a, b = start_pair(c)
    c.control(a, "pause")
    c.control(b, "stop")
    old = c.wait([a, b])[0]
    c.release()
    checkpoints = c.store.all()
    warming = Mock(events=queue.Queue(), info={"readiness": "cold"}, closed=False)
    warming.close.side_effect = lambda: warming.events.put(dict(kind="exit", message="interrupted"))
    monkeypatch.setattr(c, "factory", lambda *_: warming)

    def interrupt():
        raise InterruptedError("native cancel")

    with pytest.raises(InterruptedError, match="native cancel"):
        c.control(a, action, interrupt=interrupt)
    warming.close.assert_called_once()
    assert c.store.get(a) == old and c.store.all() == checkpoints
    assert c.snapshot()["readiness"] == "cold" and not c.snapshot()["busy"]


def test_idle_after_early_finish_does_not_mark_requeued_member_failed(cold, monkeypatch):
    c = cold
    engine = Mock(events=queue.Queue(), closed=False)
    c.engine = engine
    c.info["readiness"] = "ready"
    a, b = pending(c, 1), pending(c, 1)
    c.active.extend([a, b])
    monkeypatch.setattr(c, "_restart", lambda *_: engine)
    started = threading.Event()
    engine.call.side_effect = lambda *args: started.set()
    reader = threading.Thread(target=c._pump, args=(engine,), daemon=True)
    reader.start()
    try:
        engine.events.put(dict(job=a, attempt="abc", sequence=1, kind="finished", outcome="paused"))
        with c.changed:
            assert c.changed.wait_for(lambda: a in c.draining, timeout=3)
        c.control(a, "resume")
        assert not started.is_set()
        engine.events.put(dict(job=b, attempt="abc", sequence=1, kind="finished", outcome="complete"))
        engine.events.put(dict(kind="idle"))
        assert started.wait(3)
        assert c.store.get(a)["status"] == "queued" and c.store.get(b)["status"] == "complete"
        assert c.active == [a] and not c.waiting and not c.draining
        engine.call.assert_called_once()
    finally:
        c.release(force=True)
        engine.events.put(dict(kind="exit", message="closed"))
        reader.join(2)


def test_failure_reports_worker_cause(service):
    (service.out / "model" / "dit" / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="patch_size") as failure:
        service.ready()
    assert str(failure.value).count("engine.log") == 1 and service.engine is None
    assert service.snapshot()["readiness"] == "failed"
    (service.out / "model" / "dit" / "config.json").write_text('{"patch_size":1}')
    service.ready()
    assert service.snapshot()["readiness"] == "ready"
