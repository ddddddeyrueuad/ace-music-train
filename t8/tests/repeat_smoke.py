"""20 consecutive prompts against the disposable CPU fixture host only."""

from native_smoke import api, base, execute, load, s

if base != "http://127.0.0.1:8298/" or "native-sandbox" not in s.get(api + "settings", timeout=10).json()["audio"]:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")


def get_json(route, params=None):
    response = s.get(api + route, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def main():
    assert get_json("identity")["service"] == "comfyui-amf"
    assert s.get(api + "profile/report.md", timeout=10).status_code == 404
    ids = set()
    for i in range(20):
        graph = load(1)
        graph["1"]["inputs"].update(caption="Repeat · 连续验证", seed=4294967295, batch=2, duration=1.28)
        out = execute(f"loop {i + 1:02d}", graph)
        sessions = out["4"]["text"]
        assert len(sessions) == len(out["2"]["audio"]) == len(out["3"]["audio"]) == 2
        for j, sid in enumerate(sessions):
            assert sid not in ids
            ids.add(sid)
            path = "sessions/" + sid
            job = get_json(path)
            assert job["options"]["seed"] == [4294967295, 0][j]
            assert job["status"] == "complete" and job["samples"] == 61440
            events = get_json(path + "/events")["events"]
            assert events[-1]["status"] == "complete" and events[-1]["samples"] == 61440
            assert [e["seq"] for e in events] == list(range(1, job["seq"] + 1))
            assert get_json("sessions", dict(status="audio", q=sid))["sessions"][0]["id"] == sid
            pcm = s.get(api + path + "/pcm", params=dict(start=0, end=32, mix="track"), timeout=15)
            assert pcm.ok and len(pcm.content) == 256
            previous = None
            for k in range(2):
                audio = s.get(api + path + "/flac", timeout=15)
                assert audio.ok and audio.content.startswith(b"fLaC")
                if k:
                    assert audio.content == previous
                previous = audio.content
        assert not get_json("info")["busy"]
    print("20 rounds complete,", len(ids), "distinct sessions")


if __name__ == "__main__":
    main()
