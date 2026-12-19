"""Twenty import, organization and export checks on the isolated test host only."""

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from native_smoke import api, base, execute, load, s, simple, text, value

root = Path(".dev/native-sandbox/user/ACE/default/library").resolve()
if base != "http://127.0.0.1:8298/" or Path(s.get(api + "settings", timeout=20).json()["audio"]).resolve() != root:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")


def library(action, **args):
    g = load(16)
    g["1"]["inputs"].update(action=action, **args)
    return json.loads(value(execute(action, g), "2"))


def record(sid):
    answer = s.get(api + "sessions/" + sid, timeout=15)
    answer.raise_for_status()
    return answer.json()


def prepare(i):
    sid = uuid4().hex
    folder = root / "versions" / sid
    folder.mkdir()
    frames = 25 + i
    count = frames * 1920
    opt = dict(caption="历史录音 " + sid[:10], lyrics="测试", seed=400 + i, redo=16, abc=True, music=True)
    state = dict(plan="legacy plan", abc="X:1\nM:4/4\nK:C\nCDEF|", metadata=dict(bpm=96), music_tokens=[0] * frames)
    meta = dict(id=sid, options=opt, committed=count, status="complete", state=state)
    np.savez(
        folder / "state.npz",
        metadata=json.dumps(meta),
        latent=np.zeros((frames, 128), dtype="f4"),
        pending=np.zeros((0, 2), dtype="f4"),
    )
    os.utime(folder / "state.npz", (1500000000 + i,) * 2)
    wave = np.sin(np.arange(count) * 0.04) * 0.1
    np.stack((wave, wave), axis=1).astype("<f4").tofile(folder / "audio.f32")
    lines = [dict(event="plan", text="unfinished", elapsed=0.5)]
    if i == 0:
        lines.append(dict(event="audio", start=0, end=count, elapsed=1.0))
    elif i == 1:
        lines.append(dict(event="audio", start=0, end=1920, elapsed=1.25))
    elif i == 3:
        lines.extend(dict(event="dit", seconds=0.001, elapsed=1 + j * 0.001) for j in range(550))
        lines.append(dict(event="audio", start=0, end=count, elapsed=2))
    if i != 2:
        with (folder / "events.jsonl").open("w", encoding="utf-8") as f:
            for row in lines:
                f.write(json.dumps(row) + "\n")
            if i == 3:
                f.write('{"event":')
    return sid, count, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def main():
    for i, fmt in enumerate(("wav", "flac", "mp3", "abc")):
        n = i * 5
        sid, count, hashes = prepare(i)
        report = library("import_legacy")
        assert sid in report["imported"] and (sid in report["recovered"]) == (i != 0)
        job = record(sid)
        assert job["samples"] == count and job["abc"].endswith("CDEF|") and job["plan"] == "legacy plan"
        assert job["updated"] == 1500000000 + i
        assert not library("import_legacy")["imported"]
        assert s.get(api + "info", timeout=20).json()["readiness"] == "cold"
        print("ROUND", n + 1, "index", count)

        rows = []
        cursor = 0
        for _ in range(8):
            page = s.get(api + "sessions/" + sid + "/events", params=dict(since=cursor), timeout=15).json()
            rows.extend(page["events"])
            cursor = page["next_since"]
            if not page["more"]:
                break
        assert [r["seq"] for r in rows] == list(range(1, job["seq"] + 1))
        assert rows[-1]["samples"] == count and rows[-1]["status"] == "complete"
        assert sum(r["end"] - r["start"] for r in rows if r["event"] == "audio") == count
        print("ROUND", n + 2, "events", len(rows))

        work = library("create_workspace", name="测试 " + sid[:8])["workspaces"][-1]["id"]
        group = library("create_playlist", name="歌单 " + sid[:8])["playlists"][-1]["id"]
        try:
            library("move", session=sid, collection_id=work)
            library("rate", session=sid, rating=1)
            for _ in range(2):
                info = library("add_song", session=sid, collection_id=group)
            assert next(p for p in info["playlists"] if p["id"] == group)["songs"] == [sid]
            print("ROUND", n + 3, "workspace and playlist")
            g = load(9)
            g["1"]["inputs"].update(workspace=work, playlist=group, sort="liked")
            g["7"] = text("2", 5)
            g["8"] = simple("AMF_Export", session=["2", 5], prefix="archive", format=fmt, metadata=True)
            g["9"] = text("8", 0)
            result = execute("filter and export", g)
            assert value(result, "7") == sid and result["3"]["audio"] and result["6"]["images"]
            path = Path(value(result, "9")).resolve()
            assert path.is_relative_to(Path(".dev/native-sandbox/output").resolve())
            assert path.stat().st_size > 0 and path.suffix == "." + fmt
            data = json.loads(path.with_suffix(".json").read_text("utf-8"))
            assert data["id"] == sid and data["samples"] == count and data["song"]["rating"] == 1
            print("ROUND", n + 4, "export", fmt)
        finally:
            library("delete_playlist", collection_id=group)
            library("delete_workspace", collection_id=work)
        assert record(sid)["song"]["workspace"] == "default"
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in hashes.items())
        execute("release", {"1": simple("AMF_Release", after=sid)})
        print("ROUND", n + 5, "recording and original archive hashes preserved")
    print("All 20 library rounds passed")


if __name__ == "__main__":
    main()
