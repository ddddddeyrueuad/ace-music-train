"""Failure isolation, interrupted loading, effects of repeated native inputs."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from queue import Queue
import sqlite3
from threading import Event, Thread
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from amf.assets import ROOT
from amf.controller import Controller
from amf.runtime import resolve
from test_controller import service as service, run


@pytest.fixture
def cold(tmp_path):
    c = Controller(tmp_path)
    try:
        yield c
    finally:
        c.release(force=True)
        c.store.close()


def queued(c):
    j = c.store.new({"caption": "a", "seed": 12}, {}, {})
    j.update(attempt="a", capacity=1, group_key="same")
    c.store.save(j, status="running")
    c.active.append(j["id"])
    return j


def test_cpu_ignores_unrelated_gpu_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    nvidia = dict(index=0, total_bytes=8 << 30, vendor="nvidia", name="RTX 40")
    for runtime in ("auto", "transformers"):
        cfg = resolve(dict(device="cpu", runtime=runtime), hw={"gpus": [nvidia]})
        assert cfg["tier"] == "CPU" and cfg["runtime"] == "transformers" and cfg["precision"] == "bf16"
        assert not cfg["decoder_half"] and not cfg["low_vram"] and not cfg["split_vocab"]
        assert "gpu_share" not in cfg


@pytest.mark.parametrize(
    "key,value", [("kv_mib", 2.75), ("draft_music", 65), ("draft_text", -2), ("draft_music", True)]
)
def test_no_silent_integer_truncation(tmp_path, monkeypatch, key, value):
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    with pytest.raises(ValueError, match=key):
        resolve({key: value}, hw={"gpus": []})


def test_rating_bool_is_not_like(cold):
    j = queued(cold)
    with pytest.raises(ValueError, match="rating"):
        cold.store.change_song(j["id"], dict(rating=True))
    assert cold.store.get(j["id"])["song"]["rating"] == 0


def test_workspace_delete_rollback(cold):
    s = cold.store
    group = s.collections({"action": "create_workspace", "name": "中文"})["workspaces"][-1]
    for _ in range(3):
        j = s.new({"caption": "song"}, {"workspace": group["id"]}, {})
        s.save(j, status="complete")
    before = s.all()
    s.db.execute(
        "CREATE TRIGGER fail_update BEFORE INSERT ON kv WHEN new.name='library' BEGIN SELECT RAISE(ABORT,'disk full'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="disk full"):
        s.collections({"action": "delete_workspace", "id": group["id"]})
    assert s.all() == before and group in s.collections()["workspaces"]
    s.db.execute("DROP TRIGGER fail_update")
    s.collections({"action": "delete_workspace", "id": group["id"]})
    assert all(j["song"]["workspace"] == "default" for j in s.all())


def test_forced_idle_unblocks_without_failing_sibling(cold):
    c = cold
    a, b = queued(c), queued(c)
    engine = Mock(events=Queue())
    c.engine = engine
    c.info["readiness"] = "ready"
    engine.events.put(dict(kind="finished", attempt="a", sequence=1, job=b["id"], outcome="complete"))
    engine.events.put(dict(kind="idle"))
    done = Event()
    engine.events.put(dict(kind="barrier", signal=done))
    thread = Thread(target=c._pump, args=(engine,), daemon=True)
    thread.start()
    try:
        assert done.wait(3)
        assert c.store.get(a["id"])["status"] == "failed"
        assert c.store.get(b["id"])["status"] == "complete"
        assert not c.snapshot()["busy"] and c.info["readiness"] == "ready"
    finally:
        c.release()
        engine.events.put({"kind": "exit"})
        thread.join(3)


@pytest.mark.parametrize("case", ["missing", "corrupt", "wrong_id", "wrong_length", "bad_outcome"])
def test_checkpoint_damage_isolated(cold, case):
    c = cold
    first, second = queued(c), queued(c)
    first["checkpoint"] = "state.npz"
    c.store.save(first)
    p = c.store.directory(first["id"]) / "state.npz"
    if case == "corrupt":
        p.write_bytes(b"junk")
    elif case.startswith("wrong"):
        np.savez(
            p,
            metadata=json.dumps(
                dict(
                    id="0" * 32 if case == "wrong_id" else first["id"], committed=3 if case == "wrong_length" else 0
                )
            ),
        )
    for job in (first, second):
        c._apply(
            dict(
                job=job["id"],
                attempt="a",
                sequence=1,
                kind="finished",
                outcome="running" if case == "bad_outcome" and job is first else "complete",
            )
        )
    assert c.store.get(first["id"])["status"] == "failed"
    assert c.store.get(second["id"])["status"] == "complete"


def test_interrupted_warmup_releases_only_last_waiter(cold, monkeypatch):
    c = cold
    engine = Mock()
    c.engine = engine
    c.info["readiness"] = "warming"
    monkeypatch.setattr(c, "open_engine", lambda *_, **kw: engine)

    def interrupt():
        raise InterruptedError("user")

    c.warm_waiters = 1
    with pytest.raises(InterruptedError):
        c.ready(interrupt=interrupt)
    assert c.engine is engine and not engine.close.called
    c.warm_waiters = 0
    with pytest.raises(InterruptedError):
        c.ready(interrupt=interrupt)
    engine.close.assert_called_once()
    assert c.snapshot()["readiness"] == "cold" and c.warm_waiters == 0


def test_engine_start_failure_resets_selection(cold, monkeypatch):
    c = cold
    monkeypatch.setattr(c, "select", lambda *_: {"models": "x"})
    c.factory = Mock(side_effect=OSError("cannot start"))
    with pytest.raises(OSError, match="cannot start"):
        c.open_engine()
    assert c.engine is None and c.config is None and c.selection is None


def test_artwork_and_repeated_reference(service):
    c = service
    data = (ROOT / "examples/input/AMF-Riff.wav").read_bytes()
    with ThreadPoolExecutor(max_workers=3) as pool:
        ids = list(pool.map(c.reference_audio, [data] * 3))
    sid = ids[0]
    assert len(set(ids)) == len(c.store.all()) == 1
    assert c.import_audio(data)["id"] != sid
    first = c.score(sid)
    assert first == c.score(sid) and first["warnings"] and first["source"] == "sheetsage2"
    folder = c.store.directory(sid)
    auto = c.artwork(sid)
    auto.write_bytes(b"broken cover")
    assert c.artwork(sid).read_bytes().startswith(b"\x89PNG")
    assert next(folder.glob("*.bad-*")).read_bytes() == b"broken cover"
    buf = BytesIO()
    Image.new("RGB", (14, 13), "red").save(buf, "PNG")
    c.artwork(sid, buf.getvalue())
    custom = c.artwork(sid)
    assert custom != auto
    with pytest.raises(ValueError, match="cover"):
        c.artwork(sid, b"broken image")
    assert c.artwork(sid) == custom
    custom.write_bytes(b"preserve me")
    assert c.artwork(sid) == auto and custom.read_bytes() == b"preserve me"
    c.store.change_song(sid, {"lyrics": "saved text"})
    new = c.reference_audio(data)
    assert new != sid and c.store.get(sid)["options"]["lyrics"] == "saved text"
    (c.store.directory(new) / "audio.f32").write_bytes(b"truncated")
    assert c.reference_audio(data) != new
    with pytest.raises(ValueError, match="PCM"):
        c.score(new)


def test_artwork_update_failure_leaves_original(cold, monkeypatch):
    j = queued(cold)
    buf = BytesIO()
    Image.new("RGB", (3, 3), "blue").save(buf, "PNG")
    folder = cold.store.directory(j["id"])
    with monkeypatch.context() as patch:
        patch.setattr(cold.store, "save", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            cold.artwork(j["id"], buf.getvalue())
    assert not list(folder.iterdir()) and not cold.store.get(j["id"]).get("artwork")


def test_retake_rejects_boolean_time(service):
    (j,) = run(service)
    with pytest.raises(ValueError):
        service.control(j["id"], "retake", {"seconds": True})
    assert len(service.store.all()) == 1
