"""The fixture fakes model math only. Real child processes, events, PCM, disk and controls."""

import json
import sys
import time
from pathlib import Path

import pytest

from amf.assets import ROOT
from amf.controller import Controller
from amf.runtime import Executor


def fixture_engine(folder, cfg):
    path = ROOT / "tests/model_fixture.py"
    return Executor(
        folder,
        cfg,
        python=Path(sys.executable),
        prefix=("-c", f"import runpy; runpy.run_path({str(path)!r},run_name='__main__')"),
    )


@pytest.fixture
def service(tmp_path, monkeypatch):
    base = tmp_path / "本地 工作区"
    base.mkdir()
    model = base / "model"
    for name in ("lm", "dit", "decoder"):
        folder = model / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"patch_size":1}')
    monkeypatch.setenv("AMF_MODELS", str(model))
    (base / "sheet").mkdir()
    monkeypatch.setenv("AMF_SHEETSAGE2", str(base / "sheet"))
    svc = Controller(base, factory=fixture_engine, check=lambda *_: "fixture")
    try:
        yield svc
    finally:
        svc.release(force=True)
        svc.store.close()


def run(c, **opts):
    r = c.submit({"caption": "民谣", "seed": 42, **opts})
    return c.wait(r["batch"])


def test_batch(service):
    c = service
    jobs = run(c, batch=3, concurrency=3, abc=True)
    assert [j["options"]["seed"] for j in jobs] == [42, 43, 44]
    assert all(j["capacity"] == 2 for j in jobs)
    assert all(j["status"] == "complete" and j["abc"] for j in jobs)
    j = jobs[0]
    c.store.verify(j)
    sid = j["id"]
    assert c.score(sid)["source"] == "song"
    events = c.store.events(sid)["events"]
    assert [x["seq"] for x in events] == list(range(1, len(events) + 1))
    assert len(c.playback(sid, 0, 100)) == 800
    assert len(c.playback(sid, 0, 100, "track")) == 800
    for kind, magic in [("wav", b"RIFF"), ("flac", b"fLaC"), ("mp3", b""), ("json", b"{"), ("abc", b"X:")]:
        file = c.export(sid, kind)
        assert file.stat().st_size and file.read_bytes().startswith(magic)
    assert c.artwork(sid).read_bytes().startswith(b"\x89PNG")
    upload = c.import_audio(c.export(sid, "wav").read_bytes(), lyrics="原曲")
    assert c.score(upload["id"])["source"] == "sheetsage2"
    assert c.score(upload["id"])["abc"]
    assert c.store.change_song(upload["id"], {"lyrics": "修改", "title": "test"})["title"] == "test"
    assert c.store.listing({"q": "修改"})["sessions"][0]["id"] == upload["id"]


def test_modes_and_cuts(service):
    c = service
    (plan,) = run(c, abc=False, music=False)
    assert plan["samples"] == 0
    (score,) = run(c, abc=True, music=False)
    assert score["abc"] and score["samples"] == 0
    branch = c.control(score["id"], "retake", dict(abc_prefix=score["abc"], seed=11, music=True))
    (rendered,) = c.wait(branch["batch"])
    assert rendered["samples"] > 0
    sid = rendered["id"]
    original = c.playback(sid, 0, rendered["samples"])
    remake = c.control(sid, "retake", dict(seconds=0.31, seed=22))
    (child,) = c.wait(remake["batch"])
    assert child["fork"]["seconds"] == 0.24
    assert original[: 11520 * 8] == c.playback(child["id"], 0, 11520)
    assert original == c.playback(sid, 0, rendered["samples"])
    with pytest.raises(ValueError):
        c.control(sid, "retake", dict(seconds=1000))
    with pytest.raises(ValueError):
        c.control(sid, "retake", dict(abc_prefix="K:F\nF|"))


def test_library(service):
    from io import BytesIO
    from PIL import Image

    s = service.store
    (track,) = run(service, caption="test", lyrics="两行\n歌词")
    sid = track["id"]
    prompt = dict(action="save", caption="test", lyrics="两行\n歌词", family="folk")
    item = s.prompts(prompt)
    assert s.prompts(prompt)["id"] == item["id"] and item["family"] == "folk"
    assert s.prompts(dict(action="update", id=item["id"], name="My song"))["name"] == "My song"
    s.prompts(dict(action="delete", id=item["id"]))
    assert not s.prompts()["prompts"] and s.get(sid)["options"]["lyrics"] == prompt["lyrics"]
    workspace = s.collections(dict(action="create_workspace", name="work"))["workspaces"][-1]["id"]
    playlist = s.collections(dict(action="create_playlist", name="list"))["playlists"][-1]["id"]
    assert s.change_song(sid, dict(workspace=workspace, rating=1))["rating"] == 1
    assert (
        s.collections(dict(action="rename_playlist", id=playlist, name="drafts"))["playlists"][-1]["name"]
        == "drafts"
    )
    for action, ids in (("add_song", [sid]), ("remove_song", [])):
        assert s.collections(dict(action=action, id=playlist, song=sid))["playlists"][-1]["songs"] == ids
    for fmt in ("PNG", "JPEG", "WEBP"):
        buf = BytesIO()
        Image.new("RGB", (13, 17), "blue").save(buf, format=fmt)
        service.artwork(sid, buf.getvalue())
        with Image.open(service.artwork(sid)) as cover:
            assert cover.format == "PNG" and cover.size == (13, 17)
    child = service.control(sid, "retake", dict(seconds=0.24, seed=2))["id"]
    (j,) = service.wait([child])
    assert j["song"]["workspace"] == workspace and j["song"]["rating"] != 1 and not j.get("artwork")
    s.collections(dict(action="delete_workspace", id=workspace))
    s.collections(dict(action="delete_playlist", id=playlist))
    assert s.get(sid)["song"]["workspace"] == "default"


def test_pause_resume(service):
    c = service
    sid = c.submit(dict(caption="hold", seed=1))["id"]
    start = time.monotonic()
    while not c.store.get(sid)["samples"]:
        assert time.monotonic() - start < 10
        time.sleep(0.05)
    queued = c.submit(dict(caption="other"))["id"]
    assert c.control(queued, "stop")["status"] == "stopped"
    c.control(sid, "pause")
    (paused,) = c.wait([sid])
    assert paused["status"] == "paused"
    c.release()
    c.control(sid, "resume")
    (done,) = c.wait([sid])
    assert done["samples"] == 2 * paused["samples"]
    path = c.store.directory(sid) / "audio.f32"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="PCM"):
        c.control(sid, "retake", dict(seconds=0))
    assert path.read_bytes() == b"broken"


def test_validation(service):
    c = service
    for bad in [
        dict(caption=""),
        dict(lyrics="a" * 4096),
        dict(score="foo"),
        dict(duration=0.01),
        dict(batch=9),
        dict(concurrency=5),
        dict(cfg_scale=2),
        dict(steps=101),
        dict(redo=9),
    ]:
        with pytest.raises(ValueError):
            run(c, **bad)
    with pytest.raises(ValueError):
        c.store.directory("../leak")
    assert c.profile("reference")["rows"][0]["statistics"]["rtf"]["mean"] > 0
    s = c.store
    p = s.prompts(dict(action="save", caption="folk"))
    assert s.prompts(dict(action="save", caption="folk")) == p
    assert s.prompts(dict(action="update", id=p["id"], name="我的"))["name"] == "我的"
    s.prompts(dict(action="delete", id=p["id"]))
    assert not s.prompts()["prompts"]
    group = s.collections(dict(action="create_workspace", name="One"))["workspaces"][-1]
    sid = run(c, workspace=group["id"])[0]["id"]
    s.collections(dict(action="delete_workspace", id=group["id"]))
    assert s.get(sid)["song"]["workspace"] == "default"
    p = s.collections(dict(action="create_playlist", name="Two"))["playlists"][-1]
    s.collections(dict(action="add_song", id=p["id"], song=sid))
    assert s.listing(dict(playlist=p["id"]))["sessions"][0]["id"] == sid


def test_queue_cancel_and_reopen(service):
    c = service
    sid = c.submit(dict(caption="hold", seed=7))["id"]
    queued = c.submit(dict(caption="queued", seed=8))["id"]
    assert c.control(queued, "pause")["status"] == "paused"
    c.control(sid, "stop")
    assert c.wait([sid])[0]["status"] == "stopped"
    from amf.store import Store

    with pytest.raises(RuntimeError, match="Another instance"):
        Store(c.out)
    c.release()
    c.store.close()
    replacement = Controller(c.out, factory=fixture_engine, check=lambda *_: "fixture")
    try:
        assert not replacement.snapshot()["busy"]
        replacement.control(queued, "resume")
        assert replacement.wait([queued])[0]["status"] == "complete"
    finally:
        replacement.release(force=True)
        replacement.store.close()


def test_interrupt_and_corrupt_recovery(service):
    c = service
    ids = c.submit(dict(caption="hold", seed=42, batch=2))["batch"]

    def cancel(jobs):
        if jobs[0]["samples"]:
            raise InterruptedError("host interrupt")

    with pytest.raises(InterruptedError):
        c.wait(ids, cancel)
    assert [j["status"] for j in c.wait(ids)] == ["paused", "paused"]
    c.control(ids[0], "stop")
    check = c.store.get(ids[0])
    assert check["samples"] and c.export(ids[0], "wav").exists()
    entry = c.store.get(ids[1])
    entry["config"]["fingerprint"] = "changed"
    c.store.save(entry)
    with pytest.raises(ValueError, match="changed"):
        c.control(ids[1], "resume")


def test_options_and_examples(service):
    engine = service.ready()
    examples = json.loads((ROOT / "engine/acemusic/data/examples.json").read_text("utf-8"))
    assert len(examples) == 200 and len({x["language"] for x in examples}) == 31
    for row in examples:
        options = engine.call("normalize", row)["options"]
        assert options["caption"] == row["caption"].strip()
        assert options["lyrics"] == row["lyrics"].strip()
    for length in (0.08, 30.68, 30.72, 30.76, 51.2, 600, 601):
        opts = engine.call("normalize", dict(caption="x", duration=length))["options"]
        assert opts["duration"] == min(length, 600)
    assert engine.call("normalize", dict(caption="a" * 4096))["options"]["caption"] == "a" * 4096
    with pytest.raises(ValueError):
        engine.call("normalize", dict(caption="a" * 4097))
    for sampler, steps in (("ab3", 15), ("euler", 16), ("euler16", 16), ("euler50", 50)):
        opts = engine.call("normalize", dict(caption="x", sampler=sampler))["options"]
        assert opts["steps"] == steps


def test_reports(service, monkeypatch):
    c = service
    engine = c.ready()
    real = engine.call

    def mock(op, params=None):
        if op != "profile":
            return real(op, params)
        pid = params["id"]

        def send(event, data):
            engine.events.put(dict(kind="profile", id=pid, event=event, data=data))

        send(
            "plan",
            dict(
                suite=dict(samples=[{"id": 1}], sha256="example"),
                recipe={"seed": 0},
                rows=[dict(status="pending", index=0)],
            ),
        )
        if params["full"]:
            deadline = time.monotonic() + 10
            while not (c.report_dir / pid / "cancel").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            return dict(status="stopped")
        send("progress", dict(index=0, phase="generate", sample_ids=[1]))
        send(
            "row",
            dict(
                index=0,
                status="ok",
                backend="cpu",
                precision="bf16",
                mode="live",
                concurrency=1,
                samples=[dict(id=1, status="ok", generation_seconds=6, audio_seconds=12)],
                summary=dict(realtime=2),
            ),
        )
        return dict(status="complete")

    monkeypatch.setattr(engine, "call", mock)
    ids = []
    for full in (False, False, True):
        pid = c.benchmark(dict(full=full))["id"]
        ids.append(pid)
        if full:
            c.stop_profile(pid)
        with c.changed:
            assert c.changed.wait_for(lambda: c.profile_id is None, timeout=10)
        report = c.profile(pid)
        assert report["status"] == ("stopped" if full else "complete"), report
        if not full:
            assert report["rows"][0]["statistics"]["rtf"]["mean"] == 0.5
            assert "cpu" in (c.report_dir / pid / "report.md").read_text("utf-8")
    assert {r["id"] for r in c.history()} == set(ids)
    delta = c.profile(ids[0], ids[1], compact=True)
    assert delta["comparison"]["compatible"] and delta["rows"][0]["delta_realtime_percent"] == 0
    assert "samples" not in delta["rows"][0]


def test_download_resume(tmp_path, monkeypatch):
    import hashlib
    import io
    import urllib.request
    from amf.assets import Download

    body = b"a" * (1 << 20) + b"hello"
    entry = dict(name="lm/test", size=len(body), sha256=hashlib.sha256(body).hexdigest())
    job = Download()

    class Response(io.BytesIO):
        def read(self, size):
            if self.status == 200:
                job.cancel.set()
            return super().read(size)

    seen = []

    def fake(req, timeout):
        offset = 0
        if req.has_header("Range"):
            offset = int(req.get_header("Range")[6:-1])
        seen.append(offset)
        result = Response(body[offset:])
        result.status = 206 if offset else 200
        result.headers = {"Content-Range": f"bytes {offset}-{len(body) - 1}/{len(body)}"}
        return result

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    path = tmp_path / entry["name"]
    job.run(tmp_path, [entry])
    assert not path.exists() and job.state["status"] == "cancelled"
    job.cancel.clear()
    job.run(tmp_path, [entry])
    assert seen == [0, 1 << 20] and path.read_bytes() == body and job.state["status"] == "complete"
    path.write_bytes(b"b" * len(body))
    job.run(tmp_path, [entry])
    assert job.state["status"] == "failed" and path.read_bytes() == b"b" * len(body)


def test_import_and_crash(service):
    import numpy as np
    from uuid import uuid4

    c = service
    old = uuid4().hex
    folder = c.store.directory(old)
    folder.mkdir()
    original = run(c, caption="migration")[0]
    meta = {k: original[k] for k in ("options", "status")}
    meta.update(id=old, committed=1920, state=None)
    np.savez(folder / "state.npz", metadata=json.dumps(meta), latent=np.zeros((1, 128)), pending=np.zeros((0, 2)))
    (folder / "events.jsonl").write_text(json.dumps(dict(event="audio", start=0, end=1920, elapsed=0.1)) + "\n")
    (folder / "audio.f32").write_bytes(bytes(1920 * 8))
    assert c.import_legacy() == [old] and c.import_legacy() == []
    assert c.store.get(old)["samples"] == 1920
    sid = c.submit(dict(caption="hold"))["id"]
    if c.engine.job:
        c.engine.job.close()
    else:
        c.engine.proc.kill()
    assert c.wait([sid])[0]["status"] == "failed"
    assert run(c, caption="after exit")[0]["status"] == "complete"
