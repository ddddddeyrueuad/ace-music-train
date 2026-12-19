"""Twenty end-to-end checks for prompt selection and reuse on the isolated CPU host."""

import json
from pathlib import Path
from uuid import uuid4

from native_smoke import api, base, execute, load, s, simple, text, value

root = Path(".dev/native-sandbox/user/ACE/default/library").resolve()
if base != "http://127.0.0.1:8298/" or Path(s.get(api + "settings", timeout=15).json()["audio"]).resolve() != root:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")


def prompt(**changes):
    node = load(6)["1"]
    node["inputs"].update(identifier="")
    node["inputs"].update(changes)
    return node


def preview(node):
    result = execute(
        "prompt", {"1": node, "2": text("1", 0), "3": text("1", 1), "4": text("1", 2), "5": text("1", 3)}
    )
    entry = json.loads(value(result, "5"))
    assert entry["id"] == value(result, "4") and entry["caption"] == value(result, "2")
    assert entry["lyrics"] == value(result, "3")
    return entry


def job(sid):
    reply = s.get(api + "sessions/" + sid, timeout=10)
    reply.raise_for_status()
    return reply.json()


def main():
    examples = json.loads(Path("engine/acemusic/data/examples.json").read_text("utf-8"))
    for i, (lang, fmt) in enumerate([("zh", "abc"), ("en", "midi"), ("ja", "musicxml"), ("instrumental", "json")]):
        n = i * 5
        ex = next(x for x in examples if x["language"] == lang)
        item = preview(prompt(language=lang.upper(), identifier=str(int(ex["id"]))))
        assert item["id"] == ex["id"] and item["language"] == lang
        print("ROUND", n + 1, lang, "example", item["id"])

        label = "测试歌曲 " + uuid4().hex[:14]
        lyrics = '[Verse]\nA "quiet" line\n夏の海' if lang != "instrumental" else ""
        custom = prompt(
            library="custom",
            language=lang,
            family="Acoustic",
            style="Folk",
            caption=label + ", Piano",
            tags="piano，guitar, Guitar",
            lyrics=lyrics.replace("\n", "\r\n"),
            save=True,
        )
        saved = preview(custom)
        assert saved["caption"] == label + ", Piano, guitar" and saved["lyrics"] == lyrics
        print("ROUND", n + 2, "save", saved["id"])

        repeat = prompt(
            library="saved",
            language=lang,
            keyword=('  "quiet" line  ' if lyrics else label),
            identifier=saved["id"].upper(),
            tags="Piano，GUITAR",
            save=True,
        )
        selected = preview(repeat)
        assert selected == saved
        assert len([p for p in s.get(api + "prompts", timeout=10).json()["prompts"] if label in p["caption"]]) == 1
        print("ROUND", n + 3, "read and deduplicate")

        graph = load(6)
        graph["1"] = prompt(library="saved", identifier=saved["id"], style="folk", family="acoustic")
        graph["2"]["inputs"].update(
            concurrency=2, plan_top_k=17, abc_window=32, music_top_p=0.73, steps=12, score_batch="8"
        )
        graph["3"]["inputs"].update(batch=2, seed=700 + i * 10, duration=1.28, write_score=True)
        del graph["5"]
        graph["6"] = text("3", 5)
        result = execute("two songs from saved text", graph)
        ids = result["6"]["text"]
        assert len(set(ids)) == len(result["4"]["audio"]) == 2
        for offset, sid in enumerate(ids):
            j = job(sid)
            opts = j["options"]
            assert opts["seed"] == 700 + i * 10 + offset and opts["caption"] == saved["caption"]
            assert opts["lyrics"] == lyrics and opts["steps"] == 12 and opts["score_batch"] == 8
            assert opts["sampling"]["plan"]["top_k"] == 17
            assert opts["sampling"]["abc"]["window"] == 32 and abs(opts["sampling"]["music"]["top_p"] - 0.73) < 1e-5
        print("ROUND", n + 4, "batch and sampling")

        graph = load(5)
        del graph["1"]
        graph["2"] = simple("AMF_ReadSession", session=ids[0])
        graph["3"]["inputs"].update(
            session=["2", 5],
            score=["2", 1],
            lyrics_mode="replace" if i % 2 else "inherit if empty",
            lyrics="new words" if i % 2 else "  ",
            duration=1.28,
        )
        graph["5"] = simple("AMF_Export", session=["3", 5], prefix="prompt", format=fmt, metadata=True)
        graph["6"] = text("5", 0)
        graph["7"] = text("3", 5)
        result = execute("lyrics and score transfer", graph)
        out = Path(value(result, "6")).resolve()
        assert out.is_relative_to(Path(".dev/native-sandbox/output").resolve())
        data = json.loads(out.with_suffix(".json").read_text("utf-8"))
        assert data["id"] == value(result, "7") and data["source"] == ids[0]
        assert data["options"]["lyrics"] == ("new words" if i % 2 else lyrics)
        assert data["options"]["score"] == job(ids[0])["abc"]
        magic = {"abc": b"X:", "midi": b"MThd", "musicxml": b"<score-partwise", "json": b"{"}[fmt]
        assert magic in out.read_bytes()[:4096]
        assert job(ids[0])["options"]["lyrics"] == lyrics
        print("ROUND", n + 5, fmt, "score and lyrics")
    print("20 prompt and sampling rounds passed")


if __name__ == "__main__":
    main()
