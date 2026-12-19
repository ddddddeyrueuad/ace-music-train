"""Twenty output checks through real ComfyUI prompts, HTTP downloads and the packaged CLI."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import wave
from xml.etree import ElementTree

import soundfile as sf

from native_smoke import api, base, execute, load, s, simple, text, value

sandbox = Path(".dev/native-sandbox").resolve()
directory = sandbox / "output/ACE-Music"
library = sandbox / "user/ACE/default/library"
if (
    base != "http://127.0.0.1:8298/"
    or Path(s.get(api + "settings", timeout=15).json()["audio"]).resolve() != library
):
    raise RuntimeError("Only run the export checks on the isolated CPU host")


def read(path):
    response = s.get(api + "sessions/" + path, timeout=60)
    response.raise_for_status()
    return response


def details(p):
    return json.loads(p.with_suffix(".json").read_text("utf-8"))


def verify(p, sid, fmt, metadata=True):
    assert p.resolve().parent == directory and not p.name.startswith(".")
    assert p.suffix == (".mid" if fmt == "midi" else "." + fmt)
    assert sid in p.name and len(p.name.encode("utf-8")) <= 255 and p.stat().st_size
    if fmt == "json" or metadata:
        assert details(p)["id"] == sid
    else:
        assert not p.with_suffix(".json").exists()


def export_node(sid, fmt, prefix="ACE", metadata=True):
    return simple("AMF_Export", session=sid, format=fmt, prefix=prefix, metadata=metadata)


def save(sid, fmt, prefix="ACE", metadata=True):
    out = execute("export " + fmt, {"1": export_node(sid, fmt, prefix, metadata), "2": text("1", 0)})
    p = Path(value(out, "2"))
    verify(p, sid, fmt, metadata)
    assert out["1"]["amf_info"] == [p.name]
    return p


def control(sid, action, status):
    out = execute(action, {"1": simple("AMF_Control", session=sid, action=action), "2": text("1", 1)})
    assert value(out, "2") == status


def main():
    node = load(1)["1"]
    node["inputs"].update(
        caption="输出检查 Café", lyrics="风从海面来\n风吹过山谷", write_score=True, seed=81, batch=2, duration=1.28
    )
    result = execute(
        "two exports", {"1": node, "2": export_node(["1", 5], "wav", "  "), "3": text("2", 0), "4": text("1", 5)}
    )
    ids = result["4"]["text"]
    files = [Path(v) for v in result["3"]["text"]]
    assert len(set(ids)) == len(set(files)) == 2
    for offset, (song, p) in enumerate(zip(ids, files)):
        verify(p, song, "wav")
        assert p.name.startswith("ACE_") and details(p)["options"]["seed"] == 81 + offset
    sid, other = ids
    print("ROUND 1 batched WAV and metadata align")

    for song, p in zip(ids, files):
        with wave.open(str(p), "rb") as wav:
            assert wav.getparams()[:4] == (2, 3, 48000, 61440)
        assert read(song + "/wav").content == p.read_bytes()
    print("ROUND 2 native WAV matches download at 24 bit stereo")

    flac = save(sid, "flac", "CON.mix")
    assert flac.name.startswith("_CON.mix_") and sf.info(flac).subtype == "PCM_24"
    assert sf.info(flac).frames == details(flac)["samples"] == 61440
    print("ROUND 3 FLAC with Windows reserved prefix")

    mp3 = save(sid, "mp3", "LPT1.demo", False)
    assert mp3.name.startswith("_LPT1.demo_") and sf.info(mp3).channels == 2
    assert read(sid + "/mp3").content == mp3.read_bytes()
    print("ROUND 4 MP3 without JSON")

    abc = save(sid, "abc", "Cafe\u0301 纯音乐")
    assert abc.name.startswith("Café_纯音乐_") and abc.read_text("utf-8").strip() == details(abc)["abc"]
    response = read(sid + "/abc")
    assert response.content == abc.read_bytes() and "utf-8" in response.headers["Content-Type"].lower()
    print("ROUND 5 ABC, normalized Unicode filename and matching source")

    mid = save(sid, "midi", "钢琴")
    head = mid.read_bytes()[:14]
    assert head[:4] == b"MThd" and struct.unpack(">I", head[4:8])[0] == 6
    assert b"MTrk" in mid.read_bytes() and details(mid)["abc"] == details(abc)["abc"]
    print("ROUND 6 MIDI track and .mid suffix")

    xml = save(sid, "musicxml", "片段")
    score = ElementTree.parse(xml).getroot()
    assert score.tag.endswith("score-partwise") and len(score.findall(".//note")) > 0
    assert details(xml)["abc"] == details(mid)["abc"]
    print("ROUND 7 MusicXML parses with notes")

    info = save(sid, "json", "...", True)
    assert info.name.startswith("ACE_") and details(info) == read(sid + "/json").json()
    assert len(list(directory.glob(info.stem + ".*"))) == 1
    print("ROUND 8 JSON output with metadata enabled creates one file")

    repeated = save(sid, "flac", "CON.mix")
    assert flac != repeated and flac.read_bytes() == repeated.read_bytes() and details(flac) == details(repeated)
    print("ROUND 9 repeat export preserves first output")

    long_name = save(sid, "abc", "𠮷" * 92)
    assert long_name.name.startswith("𠮷") and len(long_name.with_suffix(".json").name.encode()) <= 255
    assert long_name.read_bytes() == abc.read_bytes()
    print("ROUND 10 long supplementary characters fit both filenames")

    odd = save(sid, "wav", "..\\..//piano:take?*")
    assert odd.name.startswith("_..__piano_take__") and odd.read_bytes() == files[0].read_bytes()
    print("ROUND 11 separator and punctuation stay in the output folder")

    prior = info.read_bytes()
    graph = load(16)
    graph["1"]["inputs"].update(action="rename", session=sid, name="改名后的标题")
    graph["3"] = export_node(["1", 1], "abc", "重命名")
    graph["4"] = text("3", 0)
    now = Path(value(execute("rename then export", graph), "4"))
    assert details(now)["song"]["title"] == "改名后的标题"
    assert info.read_bytes() == prior and details(info)["song"]["title"] != details(now)["song"]["title"]
    print("ROUND 12 rename changes new companion only")

    for fmt, ext, mime in (
        ("json", "json", "application/json"),
        ("abc", "abc", "text/plain"),
        ("midi", "mid", "audio/midi"),
        ("musicxml", "musicxml", "application/vnd.recordare.musicxml+xml"),
    ):
        response = read(sid + "/" + fmt)
        assert response.headers["Content-Type"].startswith(mime)
        assert response.headers["Content-Disposition"] == f'attachment; filename="{sid}.{ext}"'
        assert response.headers["Cache-Control"] == "no-store"
    assert read(sid + "/json").json() == details(now)
    print("ROUND 13 HTTP names, MIME types and fresh metadata")

    queue = load(13)
    queue["1"]["inputs"].update(caption="hold first attempt", duration=1.28, seed=36)
    held = value(execute("queue", queue), "2")
    try:
        deadline = time.monotonic() + 25
        while read(held).json()["samples"] != 30720:
            if time.monotonic() > deadline:
                raise TimeoutError("missing prefix")
            time.sleep(0.05)
        control(held, "pause", "paused")
        part = save(held, "wav", "进度")
        assert details(part)["status"] == "paused" and details(part)["samples"] == sf.info(part).frames == 30720
        digest = hashlib.sha256(part.read_bytes()).hexdigest()
        print("ROUND 14 paused export agrees with committed frames")

        result = execute(
            "resume and export",
            {"1": simple("AMF_Resume", session=held), "2": export_node(["1", 5], "wav", "进度"), "3": text("2", 0)},
        )
        finished = Path(value(result, "3"))
        assert (
            details(finished)["samples"] == sf.info(finished).frames == 61440
            and details(finished)["status"] == "complete"
        )
        assert digest == hashlib.sha256(part.read_bytes()).hexdigest() and details(part)["status"] == "paused"
        print("ROUND 15 resume leaves the paused copy intact")
    finally:
        if read(held).json()["status"] in ("queued", "running", "paused"):
            control(held, "stop", "stopped")

    multi = {
        "1": export_node(other, "wav", "同名"),
        "2": export_node(other, "flac", "同名"),
        "3": text("1", 0),
        "4": text("2", 0),
    }
    out = execute("two formats", multi)
    a, b = Path(value(out, "3")), Path(value(out, "4"))
    assert a.stem != b.stem and details(a) == details(b) == details(files[1])
    print("ROUND 16 two formats with independent matching companions")

    with TemporaryDirectory(dir=sandbox / "output") as tmp:
        target = Path(tmp) / "音频 目录" / "导出.flac"
        command = [sys.executable, "tools/amf_cli.py", "--url", base, "export", sid, "flac", str(target)]
        cli = subprocess.run(command, capture_output=True, timeout=50)
        assert cli.returncode == 0, cli.stderr
        assert json.loads(cli.stdout)["path"] == str(target) and target.read_bytes() == flac.read_bytes()
        print("ROUND 17 CLI writes to nested Unicode destination")
        command[-3] = other
        again = subprocess.run(command, capture_output=True, timeout=50)
        assert (
            again.returncode != 0
            and b"FileExistsError" in again.stderr
            and target.read_bytes() == flac.read_bytes()
        )
        print("ROUND 18 CLI refuses existing destination")

    plan = load(10)
    plan["4"] = text("2", 0)
    output = Path(value(execute("plan export", plan), "4"))
    j = details(output)
    assert j["samples"] == 0 and j["plan"]
    for kind in ("abc", "wav"):
        reply = s.get(api + "sessions/" + j["id"] + "/" + kind, timeout=15)
        assert reply.status_code == 400 and reply.json()["error"]
    print("ROUND 19 plan JSON survives unavailable audio and score requests")

    execute("release", {"1": simple("AMF_Release", after=str(output))})
    cold = save(sid, "json", "冷启动", False)
    assert details(cold) == details(now)
    assert s.get(api + "info", timeout=15).json()["readiness"] == "cold"
    assert not list(directory.glob(".amf-*"))
    print("ROUND 20 cold export without model reload or temporary files")
    print("All 20 export rounds passed")


if __name__ == "__main__":
    main()
