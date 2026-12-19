"""Exercise bundled workflows and live control on the isolated fixture host."""

from native_smoke import load, execute, value, simple, s, api, base
import time

if base != "http://127.0.0.1:8298/" or "native-sandbox" not in s.get(api + "settings", timeout=10).json()["audio"]:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")
background = None
errors = []
for i in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 7, 15, 16, 17]:
    try:
        g = load(i)
        if i == 14:
            g["1"]["inputs"]["session"] = background
        if i == 7:
            q = load(13)
            q["1"]["inputs"].update(caption="hold", duration=6)
            hold = value(execute("Start", q), "2")
            for n in range(50):
                if s.get(api + "sessions/" + hold).json()["samples"]:
                    break
                time.sleep(0.1)
            d = execute(
                "Live", {"1": simple("AMF_ReadSession", session=hold), "2": simple("PreviewAudio", audio=["1", 0])}
            )
            assert d["2"]["audio"]
            execute("Pause", {"1": simple("AMF_Control", session=hold, action="pause")})
            g["1"]["inputs"]["keyword"] = hold
        d = execute(str(i), g)
        if i == 13:
            background = value(d, "2")
        if i in [1, 2, 4, 5, 6, 7, 8, 9, 12, 14, 15, 17]:
            outputs = next(k for k, v in g.items() if v["class_type"] == "PreviewAudio")
            assert len(d[outputs]["audio"]) == (3 if i == 6 else 1)
        if i == 12:
            assert s.get(api + "info").json()["readiness"] == "cold"
        if i == 10:
            assert value(d, "3") == "fixture plan"
        if i == 3:
            assert "K:C" in value(d, "3")
    except Exception as exc:
        print("FAILED", i, repr(exc)[:550], flush=True)
        errors.append(i)
print("Failures", errors, flush=True)
assert not errors
