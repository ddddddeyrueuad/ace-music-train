"""Recovery from archived checkpoints and partial logs. Never touch the working library."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
from uuid import uuid4

import numpy as np
import pytest

from amf.controller import Controller
from test_controller import service as service, run


@pytest.fixture
def local(tmp_path):
    def fail(*_, **kwargs):
        pytest.fail("Loading old history should not start an executor")

    c = Controller(tmp_path, factory=fail, check=fail)
    try:
        yield c
    finally:
        c.release(force=True)
        c.store.close()


def archive(c, *, sid=None, events=None, status="complete", count=1920):
    sid = sid or uuid4().hex
    folder = c.store.directory(sid)
    folder.mkdir()
    options = dict(redo=16, seed=91, lyrics="", caption="旧存档")
    meta = dict(
        id=sid,
        options=options,
        committed=count,
        status=status,
        state=dict(abc="X:1\nK:C\nC4|", plan="complete plan", metadata={"bpm": 92}, music_tokens=[1, 2]),
    )
    np.savez(folder / "state.npz", metadata=json.dumps(meta), latent=np.zeros((1, 128)), pending=np.zeros((0, 2)))
    (folder / "audio.f32").write_bytes(bytes(count * 8))
    if events is not None:
        (folder / "events.jsonl").write_bytes(events)
    os.utime(folder / "state.npz", (1600000000, 1600000000))
    return folder


def signatures(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


@pytest.mark.parametrize(
    "events",
    [
        None,
        b"",
        b"{",
        b'{"event":"audio","start":0,"end":80,"elapsed":0.3}\n{',
        b'{"event":"audio","start":50,"end":1920}',
        b'{"event":"audio","start":0,"end":1921}',
        b'{"event":"plan","text":"partial","elapsed":3.0}\n\xfe',
        b'{"event":"audio","start":0,"end":1920,"id":"other"}',
        b'{"event":"dit","seconds":"NaN"}',
    ],
)
def test_recover_verified_pcm(local, events):
    f = archive(local, events=events)
    before = signatures(f)
    result = local.import_legacy(report=True)
    assert list(result["recovered"]) == [f.name] and result["imported"] == [f.name]
    j = local.store.get(f.name)
    assert j["samples"] == 1920 and j["updated"] == 1600000000
    assert j["plan"] == "complete plan" and j["abc"].endswith("C4|")
    assert j["metadata"] == {"bpm": 92} and j["token_count"] == 2
    records = local.store.events(f.name)["events"]
    end = 0
    for row in records:
        if row["event"] == "audio":
            assert row["start"] == end
            end = row["end"]
    assert end == 1920 == records[-1]["samples"]
    assert local.import_legacy(report=True)["existing"] == 1
    assert signatures(f) == before and local.store.get(f.name) == j


def test_complete_event_timing(local):
    f = archive(
        local,
        events=b'{"event":"plan","text":"draft","elapsed":1.5}\n{"event":"audio","start":0,"end":1920,"elapsed":2.75}\n',
    )
    r = local.import_legacy(report=True)
    assert not r["recovered"] and not r["skipped"]
    assert local.store.get(f.name)["elapsed"] == 2.75


def test_bad_archives_do_not_block_other_songs(local):
    bad = archive(local, sid="0" * 32)
    wrong = archive(local, sid="1" * 32)
    truncated = archive(local, sid="2" * 32)
    good = archive(local, sid="3" * 32)
    (bad / "state.npz").write_bytes(b"invalid")
    shutil.copyfile(good / "state.npz", wrong / "state.npz")
    (truncated / "audio.f32").write_bytes(b"short")
    report = local.import_legacy(report=True)
    assert set(report["skipped"]) == {bad.name, wrong.name, truncated.name}
    assert report["imported"] == [good.name]
    assert (truncated / "audio.f32").read_bytes() == b"short"
    (truncated / "audio.f32").write_bytes(bytes(1920 * 8))
    assert local.import_legacy() == [truncated.name]


def test_parallel_import_once(local):
    folder = archive(local)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: local.import_legacy(), range(3)))
    assert [sid for ids in results for sid in ids] == [folder.name]
    assert len(local.store.all()) == 1


def test_many_archives_and_history_order(local):
    old = [archive(local).name for _ in range(35)]
    fresh = local.store.new(dict(caption="new"), {}, {})
    local.store.save(fresh, status="complete")
    assert set(local.import_legacy()) == set(old)
    rows = local.store.listing({"status": "complete"})
    assert rows["sessions"][0]["id"] == fresh["id"] and rows["more"]
    allrows = rows["sessions"] + local.store.listing({"offset": 20})["sessions"]
    assert len({s["id"] for s in allrows}) == 36


def test_long_log_paging(local):
    lines = [dict(event="decoder", seconds=0.25, elapsed=i / 4) for i in range(600)]
    f = archive(local, events=b"\n".join(json.dumps(e).encode() for e in lines))
    local.import_legacy()
    cursor = 0
    rows = []
    for _ in range(3):
        page = local.store.events(f.name, cursor)
        assert page["more"] == (len(rows) < 512)
        rows += page["events"]
        cursor = page["next_since"]
    assert [r["seq"] for r in rows] == list(range(1, cursor + 1))
    assert local.store.get(f.name)["timing"]["decoder"] == 150
    end = local.store.events(f.name, 10**80)
    assert end["events"] == [] and not end["more"] and end["next_since"] == cursor


def test_resuming_legacy_after_partial_generation(service):
    c = service
    sid = c.submit(dict(caption="hold", seed=5, duration=2.4, abc=True))["id"]
    with c.changed:
        assert c.changed.wait_for(lambda: c.store.get(sid)["samples"] > 0, timeout=10)
    c.control(sid, "pause")
    j = c.wait([sid])[0]
    c.release()
    source = c.store.directory(sid)
    folder = c.store.directory(uuid4().hex)
    folder.mkdir()
    with np.load(source / j["checkpoint"], allow_pickle=False) as saved:
        meta = json.loads(saved["metadata"].item())
        meta.update(id=folder.name, status="running")
        np.savez(folder / "state.npz", metadata=json.dumps(meta), latent=saved["latent"], pending=saved["pending"])
    shutil.copyfile(source / "audio.f32", folder / "audio.f32")
    assert c.import_legacy() == [folder.name] and c.engine is None
    restored = c.store.get(folder.name)
    assert restored["status"] == "paused" and restored["samples"] == j["samples"]
    raw = (folder / "audio.f32").read_bytes()
    response = c.control(folder.name, "resume")
    (resumed,) = c.wait(response["batch"])
    assert resumed["status"] == "complete" and resumed["samples"] == 115200
    assert (folder / "audio.f32").read_bytes().startswith(raw)
    assert not (folder / "events.jsonl").exists()


def test_score_retake_with_missing_log(service):
    c = service
    (source,) = run(c, abc=True)
    folder = c.store.directory(uuid4().hex)
    folder.mkdir()
    src = c.store.directory(source["id"])
    with np.load(src / source["checkpoint"], allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        meta.update(id=folder.name, status="complete")
        np.savez(folder / "state.npz", metadata=json.dumps(meta), latent=data["latent"], pending=data["pending"])
    shutil.copyfile(src / "audio.f32", folder / "audio.f32")
    before = signatures(folder)
    assert c.import_legacy() == [folder.name]
    child = c.control(folder.name, "retake", dict(abc_prefix=source["abc"], seed=81))
    j = c.wait(child["batch"])[0]
    assert j["status"] == "complete" and j["source"] == folder.name and j["options"]["seed"] == 81
    assert signatures(folder) == before


def test_pause_single_member_does_not_wait_for_sibling(service):
    c = service
    ids = c.submit(dict(caption="hold", seed=44, batch=2, concurrency=2))["batch"]
    with c.changed:
        assert c.changed.wait_for(lambda: all(c.store.get(s)["samples"] for s in ids), timeout=10)
    c.control(ids[0], "pause")
    assert c.wait([ids[0]], drain_group=False)[0]["status"] == "paused"
    assert c.store.get(ids[1])["status"] == "running"
    c.control(ids[1], "stop")
    assert [j["status"] for j in c.wait(ids)] == ["paused", "stopped"]


def test_interrupt_attempts_every_pause(local, monkeypatch):
    c = local
    ids = []
    for _ in range(2):
        j = c.store.new(dict(caption="new"), {}, {})
        c.store.save(j, status="running")
        ids.append(j["id"])
    called = []

    def pause(sid, action):
        called.append(sid)
        if len(called) == 1:
            raise RuntimeError("cancel already in flight")

    def stop(_):
        raise InterruptedError("host cancellation")

    monkeypatch.setattr(c, "control", pause)
    with pytest.raises(InterruptedError, match="host cancellation"):
        c.wait(ids, stop)
    assert called == ids
