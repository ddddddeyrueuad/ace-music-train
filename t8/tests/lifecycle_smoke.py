"""20 native ComfyUI exercises against the isolated fixture installation."""

from native_smoke import api, base, execute, load, s, simple, text, value

if base != "http://127.0.0.1:8298/" or "native-sandbox" not in s.get(api + "settings", timeout=10).json()["audio"]:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")


def session(sid):
    reply = s.get(api + "sessions/" + sid, timeout=15)
    reply.raise_for_status()
    return reply.json()


def start(caption):
    graph = load(13)
    graph["1"]["inputs"].update(caption=caption, duration=2.4)
    return value(execute("Queue", graph), "2")


def control(sid, action):
    graph = {"1": simple("AMF_Control", session=sid, action=action), "2": text("1", 1)}
    return value(execute(action, graph), "2")


def main():
    reference = None
    for cycle in range(4):
        n = cycle * 5
        graph = load(5)
        graph["5"] = text("2", 3)
        graph["6"] = text("3", 5)
        result = execute("Transcribe + cover", graph)
        source, cover = value(result, "5"), value(result, "6")
        assert session(cover)["source"] == source and result["4"]["audio"]
        if reference:
            assert reference == source
        reference = source
        print("ROUND", n + 1, "reference", source)

        execute("Plan", load(10))
        graph = load(9)
        graph["7"] = text("2", 5)
        reopened = execute("History filters plan", graph)
        assert value(reopened, "7") == cover and reopened["6"]["images"] and reopened["3"]["audio"]
        print("ROUND", n + 2, "reopen", cover)

        active = start("hold")
        assert control(active, "pause") == "paused"
        assert control(active, "stop") == "stopped"
        assert session(active)["status"] == "stopped"
        print("ROUND", n + 3, "pause then stop", active)

        active = start("hold")
        pending = start("waiting")
        assert session(pending)["status"] == "queued"
        assert control(pending, "pause") == "paused" and not session(pending)["samples"]
        assert control(active, "stop") == "stopped"
        graph = load(7)
        graph["1"]["inputs"]["keyword"] = pending
        resumed = execute("Resume waiting song", graph)
        assert resumed["3"]["audio"] and session(pending)["status"] == "complete"
        print("ROUND", n + 4, "resume", pending)

        graph = load(15)
        graph["1"]["inputs"]["edited"] = "X:1\nM:4/4\nL:1/4\nQ:1/4=60\nK:C\n" + "C4-|C4|" + "z4|" * (6 + cycle)
        graph["2"]["inputs"].update(view="piano roll", page=2)
        graph["5"] = text("2", 2)
        preview = execute("Second page with trailing rests", graph)
        assert int(value(preview, "5")) == 2 and preview["3"]["images"]
        audio = preview["4"]["audio"][0]
        media = s.get(base + "view", params=audio, timeout=20)
        media.raise_for_status()
        assert media.content.startswith(b"fLaC"), media.content[:12]
        samples = int.from_bytes(media.content[18:26], "big") & ((1 << 36) - 1)
        assert samples == (32 + 4 * cycle) * 48000, samples
        print("ROUND", n + 5, "score frames", samples)
        assert not s.get(api + "info", timeout=20).json()["busy"]
    print("All 20 native lifecycle rounds passed")


if __name__ == "__main__":
    main()
