"""Twenty branch, archive and export checks against the isolated CPU fixture only."""

import json
from pathlib import Path
from native_smoke import api, base, execute, load, s, simple, text, value

if base != "http://127.0.0.1:8298/" or "native-sandbox" not in s.get(api + "settings", timeout=10).json()["audio"]:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")


def get(route, **params):
    response = s.get(api + "sessions/" + route, params=params, timeout=30)
    response.raise_for_status()
    return response


def states(sid):
    return [x["status"] for x in get(sid + "/events").json()["events"] if x["event"] == "status"]


def prefix(sid):
    return get(sid + "/pcm", mix="preview", start=0, end=11520).content


def fork(sid, seed, abc=""):
    graph = load(8)
    graph["1"]["inputs"]["keyword"] = sid
    graph["2"]["inputs"].update(abc_prefix=abc, cut="bar" if abc else "time", seconds=0.31, seed=seed)
    graph["5"] = text("2", 5)
    out = execute("branch", graph)
    assert out["3"]["audio"]
    child = value(out, "5")
    j = get(child + "/json").json()
    req = j["request"]
    assert j["source"] == j["fork"]["source"] == req["source"] == sid
    assert req["seed"] == j["options"]["seed"] == j["fork"]["seed"] == seed
    assert req["batch"] == req["concurrency"] == 1
    assert states(child) == ["queued", "running", "complete"], states(child)
    if abc:
        assert req["retake"] == dict(abc_prefix=abc, music=True)
    else:
        assert req["retake"] == dict(seconds=0.31) and j["fork"]["seconds"] == 0.24
        assert prefix(child) == prefix(sid) and len(prefix(child)) == 11520 * 8
    return child


def main():
    for i, fmt in enumerate(("wav", "flac", "mp3", "json")):
        n = i * 5
        g = load(1)
        g["1"]["inputs"].update(seed=i + 1, duration=2.4, batch=2, write_score=True)
        ids = execute("two originals", g)["4"]["text"]
        assert len(set(ids)) == 2
        for sid in ids:
            assert states(sid) == ["queued", "running", "complete"], states(sid)
        source = ids[0]
        original = get(source + "/json").json()
        assert original["abc"] and original["request"]["batch"] == 2
        print("ROUND", n + 1, "originals", ids)

        child = fork(source, 101 + i)
        print("ROUND", n + 2, "time", child)
        score_child = fork(source, 211 + i, original["abc"])
        assert score_child != child and get(source + "/json").json() == original
        print("ROUND", n + 3, "bar", score_child)

        title = f"复测 {i + 1} · {child[:10]}"
        g = load(16)
        g["1"]["inputs"].update(action="rename", session=child, name=title)
        assert json.loads(value(execute("rename", g), "2"))["title"] == title
        graph = load(9)
        graph["1"]["inputs"]["keyword"] = title
        graph["7"] = text("2", 5)
        graph["8"] = simple("AMF_Export", session=["2", 5], format=fmt, prefix="branch", metadata=True)
        graph["9"] = text("8", 0)
        d = execute("read and export", graph)
        assert value(d, "7") == child and d["3"]["audio"] and d["6"]["images"]
        file = Path(value(d, "9"))
        assert file.resolve().is_relative_to(Path(".dev/native-sandbox/output").resolve())
        assert file.suffix == "." + fmt and file.read_bytes() == get(child + "/" + fmt).content
        metadata = json.loads(file.with_suffix(".json").read_text("utf-8"))
        assert metadata["id"] == child and metadata["song"]["title"] == title
        assert metadata["request"]["seed"] == 101 + i and get(source + "/json").json() == original
        print("ROUND", n + 4, fmt, "paired export")

        execute("release", {"1": simple("AMF_Release", after=child)})
        assert s.get(api + "info", timeout=10).json()["readiness"] == "cold"
        del graph["8"], graph["9"]
        after = execute("cold reopen", graph)
        assert value(after, "7") == child and after["3"]["audio"] and after["6"]["images"]
        info = s.get(api + "info", timeout=10).json()
        assert not info["busy"] and info["readiness"] == "cold"
        print("ROUND", n + 5, "cold reopen")
    print("20 branch and export rounds passed")


if __name__ == "__main__":
    main()
