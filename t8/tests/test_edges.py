"""Regression cases for the native library, execution lifecycle and file handling."""

import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from amf.assets import Download
from amf.controller import Controller
from amf.profile import markdown
from amf.runtime import resolve
from tools import amf_cli
from test_controller import run, service as service


@pytest.fixture
def cold(tmp_path):
    def unexpected(*args):
        pytest.fail("This case should not open a model")

    c = Controller(tmp_path, factory=unexpected, check=unexpected)
    try:
        yield c
    finally:
        c.release(force=True)
        c.store.close()


def song(c, samples=4, status="complete", **opts):
    db = c.store
    j = db.new(dict(caption="歌", seed=42, **opts), {}, {})
    if samples:
        (db.directory(j["id"]) / "audio.f32").write_bytes(bytes(samples * 8))
    db.save(j, [dict(event="audio", start=0, end=samples)], status)
    return j


def test_finish_samples(cold):
    j = song(cold)
    events = cold.store.events(j["id"])["events"]
    assert events[-1]["samples"] == j["samples"] == events[0]["end"] == 4


def test_rollback_after_bad_event(cold):
    db = cold.store
    j = song(cold)
    db.save(j, [dict(event="warning", message="keep")])
    before = db.get(j["id"])
    with pytest.raises(ValueError, match="Non-contiguous"):
        db.save(
            j,
            [
                dict(event="warning", message="drop"),
                dict(event="audio", start=4, end=5),
                dict(event="audio", start=6, end=7),
            ],
            "running",
        )
    assert j == before == db.get(j["id"])
    assert db.events(j["id"], before["seq"])["events"] == []
    db.save(j, [dict(event="audio", start=4, end=5)])
    assert j["samples"] == 5


def test_batch_commit_rollback(cold):
    db = cold.store
    first, second = [db.new({"caption": "x"}, {}, {}) for _ in range(2)]
    second["options"]["duration"] = float("nan")
    with pytest.raises(ValueError):
        db.save_batch([(first, [], "queued"), (second, [], "queued")])
    assert not db.all() and first["seq"] == 0 and first["status"] == "created"
    db.save(first, status="queued")
    assert first["seq"] == 1


def test_batch_normalization_failure(cold, monkeypatch):
    engine = Mock()
    engine.call.side_effect = [
        dict(options=dict(seed=2, lyrics=""), capacity=1, group_key="a"),
        ValueError("item 2"),
    ]
    monkeypatch.setattr(cold, "ready_with_config", lambda *_: (engine, cold.config))
    cold.engine = engine
    cold.config = dict(audio_backend="pytorch")
    with pytest.raises(ValueError, match="item 2"):
        cold.submit(dict(caption="a", batch=2))
    assert not cold.store.all() and not list(cold.store.versions.iterdir()) and not cold.waiting


@pytest.mark.parametrize(
    "input",
    [
        {"batch": True},
        {"concurrency": True},
        {"concurrency": 1.5},
        {"seed": 0.5},
        {"seed": 4294967296},
        {"duration": True},
        {"bpm": 301},
        {"cfg_scale": float("nan")},
        {"score": "K:C\nincomplete"},
        {"steps": False},
        {"steps": 101},
        {"redo": 15},
        {"score_batch": 6},
        {"sampling": {"music": {"top_p": float("inf")}}},
    ],
)
def test_invalid_before_warmup(cold, input):
    with pytest.raises(ValueError):
        cold.submit(dict(caption="a", **input))
    assert not cold.store.all()


def test_fixed_seed_wrap(service):
    jobs = run(service, seed=4294967295, batch=3)
    assert [j["options"]["seed"] for j in jobs] == [4294967295, 0, 1]
    assert all(j["status"] == "complete" for j in jobs)


def test_runtime_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    for settings in (
        dict(gpu=True),
        dict(gpu=0.5),
        dict(loop_depth=True),
        dict(gpu_share=False),
        dict(kv_mib=float("nan")),
    ):
        with pytest.raises(ValueError):
            resolve(settings, hw={"gpus": []})


def test_unknown_workspace_and_long_tags(cold):
    with pytest.raises(ValueError, match="Unknown workspace"):
        cold.submit(dict(caption="a", workspace="absent"))
    with pytest.raises(ValueError, match="Unknown workspace"):
        cold.import_audio(b"a", workspace="absent")
    with pytest.raises(ValueError, match="4096"):
        cold.import_audio(b"a", caption="a" * 4097)
    assert not list(cold.store.versions.iterdir())


def test_bad_upload_cleanup(service):
    with pytest.raises((ValueError, RuntimeError)):
        service.import_audio(b"bogus audio")
    assert not service.store.all() and not list(service.store.versions.iterdir())


def test_history_sort(cold, monkeypatch):
    db = cold.store
    clock = iter([1, 2, 3, 4])
    monkeypatch.setattr("amf.store.time.time", lambda: next(clock))
    first = song(cold)
    db.change_song(first["id"], dict(rating=1))
    last = song(cold)
    db.change_song(last["id"], dict(rating=-1))
    for mode, expected in (("newest", last), ("oldest", first), ("liked", first)):
        assert db.listing({"sort": mode})["sessions"][0]["id"] == expected["id"]


def test_history_eligible_tracks(cold):
    db = cold.store
    original = song(cold, 144000)
    original["checkpoint"] = "state.npz"
    ck = db.directory(original["id"]) / "state.npz"
    ck.write_bytes(b"fixture")
    db.save(original)
    short = song(cold, 48000)
    short["checkpoint"] = "state.npz"
    (db.directory(short["id"]) / "state.npz").write_bytes(b"fixture")
    db.save(short)
    upload = song(cold, 144000, upload="demo.wav")
    song(cold, 0)
    song(cold, 48000, status="paused")
    assert [j["id"] for j in db.listing({"status": "retake_2s"})["sessions"]] == [original["id"]]
    assert {j["id"] for j in db.listing({"status": "audio"})["sessions"]} == {
        original["id"],
        short["id"],
        upload["id"],
    }
    ck.unlink()
    assert not db.listing({"status": "retake_2s"})["sessions"]


def test_history_skips_missing_and_short_pcm(cold):
    db = cold.store
    valid, missing, broken = [song(cold) for _ in range(3)]
    (db.directory(missing["id"]) / "audio.f32").unlink()
    (db.directory(broken["id"]) / "audio.f32").write_bytes(b"cut")
    assert [row["id"] for row in db.listing({"status": "audio"})["sessions"]] == [valid["id"]]
    assert len(db.listing({"status": "complete"})["sessions"]) == 3


def test_resume_must_preserve_recording(cold):
    j = song(cold, status="paused")
    source = cold.store.directory(j["id"]) / "audio.f32"
    with pytest.raises(ValueError, match="checkpoint"):
        cold.control(j["id"], "resume")
    assert source.read_bytes() == bytes(32) and cold.store.get(j["id"])["status"] == "paused"


def test_bad_cut_has_no_branch(cold):
    j = song(cold)
    j["checkpoint"] = "state.npz"
    cold.store.save(j)
    for bad in (
        dict(seed="x"),
        dict(seconds=float("nan")),
        dict(seconds=-1),
        dict(seconds=10),
        dict(abc_prefix=""),
        dict(abc_prefix="X", music="false"),
    ):
        with pytest.raises(ValueError):
            cold.control(j["id"], "retake", bad)
    assert cold.store.all() == [j] and len(list(cold.store.versions.iterdir())) == 1


@pytest.mark.parametrize("order", [("pause", "stop"), ("stop", "pause"), ("stop", "stop")])
def test_stop_wins_and_cancel_once(cold, order):
    j = song(cold, status="running")
    j.update(attempt="test")
    cold.store.save(j)
    engine = Mock()
    cold.engine = engine
    cold.active.append(j["id"])
    for action in order:
        cold.control(j["id"], action)
    assert engine.call.call_count == 1
    cold._apply(dict(job=j["id"], sequence=1, attempt="test", kind="finished", outcome="paused"))
    assert cold.store.get(j["id"])["status"] == "stopped"


def test_force_close_clears_queue(service):
    c = service
    ids = c.submit(dict(caption="hold", batch=2))["batch"]
    with c.changed:
        assert c.changed.wait_for(lambda: c.store.get(ids[0])["samples"], timeout=8)
    c.release(force=True)
    assert not c.snapshot()["busy"] and c.config is None
    assert c.store.get(ids[1])["status"] == "paused"
    assert c.store.get(ids[0])["status"] in {"paused", "complete", "failed"}
    assert c.wait(ids)[1]["samples"] == 0


def test_malformed_reports_and_cpu_history(tmp_path):
    for i in range(4):
        pid = str(i) * 32
        path = tmp_path / "profiles" / pid / "report.json"
        path.parent.mkdir(parents=True)
        report = dict(id=pid, rows=[], status="running", device={"gpu": None}, started_at=10)
        if i == 1:
            report["id"] = "a" * 32
        if i == 2:
            report["rows"] = [None]
        path.write_text(json.dumps(report) if i != 3 else "{", "utf-8")
        os.utime(path, (i + 1, i + 1))
    c = Controller(tmp_path)
    try:
        assert c.profile()["status"] == "interrupted"
        assert [r["device"] for r in c.history()] == [""]
        assert path.read_text() == "{" and len(c.report_errors) == 3
        with pytest.raises(KeyError):
            c.profile("1" * 32)
    finally:
        c.store.close()


def test_empty_report(cold):
    with pytest.raises(KeyError):
        markdown(cold.profile())


def test_benchmark_save_error(cold, monkeypatch):
    monkeypatch.setattr(cold, "open_engine", Mock())
    monkeypatch.setattr(cold, "_save_report", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        cold.benchmark({})
    assert not cold.snapshot()["busy"] and cold.profile() is None


def test_corrupt_audio_cache_and_parallel_export(service, monkeypatch):
    c = service
    (j,) = run(c)
    sid = j["id"]
    folder = c.store.directory(sid)
    calls = Mock(wraps=c.engine.call)
    monkeypatch.setattr(c.engine, "call", calls)
    f = folder / f"song-{j['samples']}.flac"
    f.touch()
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(x == f for x in pool.map(lambda _: c.export(sid, "flac"), range(4)))
    assert f.read_bytes().startswith(b"fLaC") and calls.call_count == 1
    original = f.read_bytes()
    f.write_bytes(original[:50])
    assert c.export(sid, "flac").read_bytes() == original and calls.call_count == 2
    master = folder / f"track-{j['samples']}.f32"
    master.write_bytes(b"cut")
    assert len(c.playback(sid, 0, 4, "track")) == 32 and master.stat().st_size == j["samples"] * 8
    assert len(list(folder.glob("*.bad-*"))) == 2
    (folder / "audio.f32").write_bytes(b"broken")
    with pytest.raises(ValueError, match="PCM"):
        c.export(sid, "flac")
    assert f.read_bytes() == original


def test_partial_download_oversize(tmp_path, monkeypatch):
    body = b"abcd"
    entry = dict(name="test", size=4, sha256=hashlib.sha256(body).hexdigest())
    partial = tmp_path / "test.amf-part"
    partial.write_bytes(b"badpartial")
    response = io.BytesIO(body)
    response.status = 200
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **kw: response)
    job = Download()
    job.run(tmp_path, [entry])
    assert job.state["status"] == "complete" and (tmp_path / "test").read_bytes() == body
    assert next(tmp_path.glob("*.bad-*")).read_bytes() == b"badpartial"


def test_incomplete_cli_export(tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        response = io.BytesIO(b"abc")
        response.headers = {"Content-Length": "10"}
        return response

    monkeypatch.setattr(amf_cli, "urlopen", interrupted)
    destination = tmp_path / "test.flac"
    client = amf_cli.Client("http://localhost", None)
    with pytest.raises(OSError, match="Incomplete"):
        client.call("export", target=destination)
    assert not destination.exists()
    destination.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        client.call("export", target=destination)
    assert destination.read_bytes() == b"keep"
