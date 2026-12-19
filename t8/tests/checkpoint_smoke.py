"""Twenty native checkpoint/retake checks on fresh songs in the isolated CPU installation."""

from io import BytesIO
import json
from pathlib import Path
import re
import time

import numpy as np

from native_smoke import api, base, execute, load, s, simple, text, value


def get(route):
    resp = s.get(api + route, timeout=20)
    resp.raise_for_status()
    return resp.json()


installation = {
    "http://127.0.0.1:8298/": "native-sandbox",
    "http://127.0.0.1:8299/": "checkpoint-sandbox",
}.get(base)
if not installation:
    raise RuntimeError("Only run on the disposable CPU host")
library = Path(".dev", installation, "user/ACE/default/library").resolve()
if Path(get("settings")["audio"]).resolve() != library:
    raise RuntimeError("Only run on the disposable CPU host")
versions = library / "versions"


def job(sid):
    return get(f"sessions/{sid}/json")


def raw(sid):
    return (versions / sid / "audio.f32").read_bytes()


def release():
    answer = execute("release", {"1": simple("AMF_Release"), "2": text("1", 0)})
    assert value(answer, "2") == "released" and get("info")["readiness"] == "cold"


def retake(parent, seed, *, seconds=0.0, prefix="", music=True):
    sid = parent["id"]
    graph = {
        "1": simple(
            "AMF_Retake",
            session=sid,
            cut="bar" if prefix else "time",
            abc_prefix=prefix,
            seed=seed,
            seconds=seconds,
            music=music,
        ),
        "2": text("1", 5),
        "3": text("1", 6),
        "4": text("1", 1),
    }
    if music:
        graph["5"] = simple("PreviewAudio", audio=["1", 0])
    result = execute("retake", graph)
    child = job(value(result, "2"))
    assert child == json.loads(value(result, "3"))
    assert child["source"] == child["fork"]["source"] == sid and child["id"] != sid
    assert child["options"]["seed"] == seed and child["status"] == "complete"
    assert child["abc"] == value(result, "4")
    assert child["samples"] == (parent["samples"] if music else 0)
    if music:
        assert result["5"]["audio"]
    assert job(sid) == parent
    return child


def by_time(parent, seconds, frame, seed):
    child = retake(parent, seed, seconds=seconds)
    assert child["request"]["retake"]["seconds"] == seconds
    assert child["fork"]["cut_frame"] == frame and child["fork"]["seconds"] == frame / 25
    a, b = raw(parent["id"]), raw(child["id"])
    cut = frame * 1920 * 8
    assert len(a) == len(b) and a[:cut] == b[:cut]
    if cut < len(a):
        assert a[cut : cut + 8] != b[cut : cut + 8]
    events = get("sessions/" + child["id"] + "/events")["events"]
    held = [e for e in events if e["event"] == "audio" and e.get("retained")]
    assert [(e["start"], e["end"]) for e in held] == ([(0, frame * 1920)] if frame else [])
    return child


def reject(parent, op, options, reason):
    sid = parent["id"]
    before = set(versions.iterdir())
    resp = s.post(api + "sessions/" + sid + "/" + op, json=options, timeout=20)
    assert resp.status_code == 400 and reason in resp.json()["error"], resp.text[:600]
    assert job(sid) == parent and before == set(versions.iterdir())
    assert get("info")["readiness"] == "cold" and not get("info")["busy"]


def pause_new():
    existing = set(versions.iterdir())
    graph = load(13)
    graph["1"]["inputs"].update(caption="hold first attempt", duration=3.2, seed=57, write_score=True, batch=1)
    sid = value(execute("new test song", graph), "2")
    assert re.fullmatch("[0-9a-f]{32}", sid)
    folder = versions / sid
    assert folder not in existing and folder.resolve().parent == versions
    for _ in range(200):
        if job(sid)["samples"] == 76800:
            break
        time.sleep(0.05)
    assert job(sid)["samples"] == 76800
    graph = {"1": simple("AMF_Control", session=sid, action="pause"), "2": text("1", 1)}
    assert value(execute("pause", graph), "2") == "paused"
    j = job(sid)
    assert re.fullmatch(r"compute-[0-9a-f]{32}\.npz", j["checkpoint"])
    release()
    return j


def damaged(j, path, data, reason):
    # Paths belong only to the disposable song created in pause_new above.
    assert path.resolve().parent == versions / j["id"] and not path.is_symlink()
    original = path.read_bytes()
    try:
        path.write_bytes(data)
        reject(j, "resume", {}, reason)
        assert path.read_bytes() == data
    finally:
        path.write_bytes(original)


def main():
    graph = load(1)
    graph["1"]["inputs"].update(duration=3.2, seed=43, write_score=True, batch=1)
    parent = job(value(execute("original", graph), "4"))
    sid = parent["id"]
    original = raw(sid)
    assert parent["status"] == "complete" and parent["samples"] == 153600 and len(original) == 153600 * 8
    score = parent["abc"]
    assert score and "K:C\n" in score
    print("ROUND 1 complete original song and ABC")
    child = by_time(parent, 2.32, 58, 12)
    print("ROUND 2 exact 2.32 seconds retains 111360 stereo frames")
    by_time(parent, 2.31, 56, 18)
    print("ROUND 3 below 2.32 retains 2.24 seconds")
    by_time(parent, 0.0, 0, 14)
    print("ROUND 4 zero cut regenerates from the beginning")
    by_time(parent, 0.08, 2, 15)
    print("ROUND 5 first even frame")
    by_time(parent, 3.20, 80, 16)
    print("ROUND 6 cut at recording end preserves all samples")
    nested = by_time(child, 2.56, 64, 17)
    assert nested["request"]["source"] == child["id"] and raw(sid) == original
    print("ROUND 7 nested retake inherits the immediate parent")
    crlf = retake(parent, 24, prefix=score.replace("\n", "\r\n"))
    assert crlf["request"]["retake"]["abc_prefix"] == score == crlf["abc"]
    print("ROUND 8 CRLF score copied from Windows")
    bom = retake(parent, 25, prefix="\ufeff" + score + "\n\n")
    assert bom["abc"] == score and bom["request"]["retake"]["abc_prefix"] == score
    print("ROUND 9 BOM and trailing blank lines")
    header = score.split("K:C\n")[0] + "K:C\n"
    cut = retake(parent, 26, prefix=header)
    assert cut["request"]["retake"]["abc_prefix"] == header
    print("ROUND 10 full key header boundary keeps its newline")
    notes = retake(parent, 27, prefix=score, music=False)
    assert not notes["options"]["music"] and notes["abc"] == score and not raw(notes["id"])
    print("ROUND 11 score only retake")
    release()
    reject(parent, "retake", {"abc_prefix": score.replace("K:C", "K:D")}, "原谱")
    print("ROUND 12 changed score rejected with no new song or load")
    reject(parent, "retake", {"abc_prefix": score[:-1]}, "小节线")
    reject(parent, "retake", {"seconds": 3.21}, "range")
    print("ROUND 13 incomplete bar and out of range cut rejected before loading")

    paused = pause_new()
    folder = versions / paused["id"]
    ck = folder / paused["checkpoint"]
    pcm = folder / "audio.f32"
    saved = ck.read_bytes()
    audio = pcm.read_bytes()
    assert paused["status"] == "paused" and len(audio) == 76800 * 8
    with np.load(BytesIO(saved), allow_pickle=False) as z:
        fields = dict(z)
    print("ROUND 14 pause after 76800 frames and release")

    def archive(**updates):
        buff = BytesIO()
        np.savez(buff, **{k: v for k, v in {**fields, **updates}.items() if v is not None})
        return buff.getvalue()

    damaged(paused, ck, archive(pending=None), "pending")
    print("ROUND 15 refuse missing pending samples")
    damaged(paused, ck, archive(pending=np.zeros((5, 1))), "pending")
    damaged(paused, ck, archive(latent=np.zeros((40, 127))), "latent")
    print("ROUND 16 refuse invalid audio and latent widths")
    meta = json.loads(fields["metadata"].item())
    meta["attempt"] = "0" * 32
    damaged(paused, ck, archive(metadata=json.dumps(meta)), "attempt")
    damaged(paused, ck, saved[:-16], "checkpoint")
    print("ROUND 17 refuse mismatched or truncated checkpoints")
    damaged(paused, pcm, audio[:-4] + np.asarray([np.nan], dtype="<f4").tobytes(), "PCM")
    assert pcm.read_bytes() == audio and ck.read_bytes() == saved
    print("ROUND 18 same length non-finite recording detected without rewriting")
    graph = {
        "1": simple("AMF_Resume", session=paused["id"]),
        "2": text("1", 6),
        "3": simple("PreviewAudio", audio=["1", 0]),
    }
    result = execute("resume original", graph)
    done = json.loads(value(result, "2"))
    assert result["3"]["audio"] and done["id"] == paused["id"] and done["status"] == "complete"
    assert done["samples"] == 153600 and pcm.read_bytes().startswith(audio)
    assert ck.read_bytes() == saved and done["checkpoint"] != paused["checkpoint"]
    print("ROUND 19 resume after repair with original prefix and separate new checkpoint")
    release()
    by_time(done, 2.32, 58, 38)
    assert raw(sid) == original and job(sid) == parent
    release()
    print("ROUND 20 cold retake of resumed song preserves both sources")
    print("All 20 checkpoint rounds passed")


if __name__ == "__main__":
    main()
