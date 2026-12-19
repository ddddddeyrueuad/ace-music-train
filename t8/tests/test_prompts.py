"""Native prompt storage, cold preflight and concurrent export regression checks."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from amf.assets import ROOT
from amf.controller import Controller, user_options
from amf.media import convert_score
from amf.prompts import caption_with_tags, matching, validate_score
from test_controller import run, service as service


@pytest.fixture
def cold(tmp_path):
    def unexpected(*args):
        pytest.fail("Preflight unexpectedly woke up the model")

    c = Controller(tmp_path, factory=unexpected, check=unexpected)
    try:
        yield c
    finally:
        c.release(force=True)
        c.store.close()


def test_real_example_filters():
    examples = json.loads((ROOT / "engine/acemusic/data/examples.json").read_text("utf-8"))
    english = list(matching(examples, "", " EN ", "", "", ""))
    assert len(english) == 50 and all(x["language"] == "en" for x in english)
    assert len(list(matching(examples, "", "instrumental", "", "", ""))) == 40
    assert len(list(matching(examples, "", "", "", "", "lyrics"))) == 4
    assert not list(matching(examples, "", "", "", "", "created"))


def test_combined_filters_and_tags():
    item = dict(id="Ab1", language="zh_CN", family="World", style="Folk", lyrics="Cafe\u0301\n山河")
    assert list(matching([item], "ab1", "zh", "world", "FOLK", "  café    山河")) == [item]
    assert not list(matching([item], "*", "zh-TW", "", "", ""))
    caption = caption_with_tags("Piano，Pop", "piano,POP，SOFT, soft")
    assert caption == "Piano，Pop, SOFT"
    assert caption_with_tags(caption, "Soft, pop, Piano") == caption


def test_preserve_metadata_and_normalize_saved_text(cold):
    prompts = cold.store.prompts
    prompt = dict(action="save", caption="  山河  ", lyrics="春\r\n夏\r秋", style="pop", language="zh")
    a = prompts(prompt)
    assert (a["caption"], a["lyrics"]) == ("山河", "春\n夏\n秋")
    assert prompts(dict(prompt, lyrics=a["lyrics"], style=" POP ")) == a
    b = prompts(dict(prompt, style="folk"))
    c = prompts(dict(prompt, language="ja"))
    assert len({a["id"], b["id"], c["id"]}) == 3
    with pytest.raises(ValueError):
        prompts(dict(action="update", id=a["id"], lyrics=None))
    assert prompts()["prompts"] == [c, b, a]
    assert prompts(dict(action="update", id=b["id"], lyrics=" 改\r\n词 "))["lyrics"] == "改\n词"
    prompts(dict(action="delete", id=b["id"]))
    assert prompts()["prompts"] == [c, a]


@pytest.mark.parametrize(
    "bad",
    [
        {"caption": None},
        {"lyrics": None},
        {"score": 123},
        {"sampler": "wrong"},
        {"sampling": "bad"},
        {"sampling": {"other": {}}},
        {"sampling": {"abc": {"typo": 1}}},
        {"sampling": {"plan": {"top_p": 0}}},
        {"sampling": {"abc": {"top_k": True}}},
        {"sampling.abc.top_k": 1.5},
        {"sampling.abc.window": "nan"},
        {"sampling.music.temperature": "inf"},
        {"sampling.plan": 1},
        {"score": "K:C\n% A|"},
        {"score": "K:C\nw: aba |"},
        {"score": 'K:C\n"AB|"'},
        {"score": "Q:1/0=90\nK:C\nC4|"},
        {"score": "M:3/0\nK:C\nC4|"},
        {"score": "L:0/8\nK:C\nC4|"},
    ],
)
def test_preflight_cold(cold, bad):
    with pytest.raises(ValueError):
        cold.submit({"caption": "soft", **bad})
    assert cold.engine is None
    assert cold.store.listing({})["sessions"] == []


def test_valid_scores():
    validate_score((ROOT / "samples/waltz.abc").read_text("utf-8"))
    assert user_options(dict(caption=" piano ", score=" K:C\r\nz4| "))["score"] == "K:C\nz4|"
    with pytest.raises(ValueError):
        convert_score(" \r\n", "abc")


def test_stage_values_through_executor(service):
    jobs = run(
        service,
        batch=2,
        lyrics="  a\r\nb\rc  ",
        sampling={"abc": {"top_k": 23}},
        **{"sampling.music.top_p": "0.87"},
    )
    assert len(jobs) == 2
    for j in jobs:
        opts = j["options"]
        assert j["status"] == "complete" and opts["lyrics"] == "a\nb\nc"
        assert opts["sampling"]["abc"]["top_k"] == 23
        assert opts["sampling"]["music"]["top_p"] == 0.87


@pytest.mark.parametrize("kind", ["abc", "json"])
def test_export_held_open(cold, kind):
    db = cold.store
    track = db.new(dict(caption="vocal", seed=42), {}, {})
    sid = track["id"]
    db.save(track, [dict(event="abc", text="K:C\nC4|")], "complete")
    path = cold.export(sid, kind)
    original = path.read_bytes()
    with path.open("rb") as reader, ThreadPoolExecutor(max_workers=4) as pool:
        assert all(p == path for p in pool.map(lambda _: cold.export(sid, kind), range(6)))
        if kind == "json":
            db.change_song(sid, dict(title="新歌"))
        else:
            db.save(db.get(sid), [dict(event="abc", text="K:D\nD4|")], "complete")
        updates = list(pool.map(lambda _: cold.export(sid, kind), range(6)))
        assert len(set(updates)) == 1
        current = updates[0].read_bytes()
        assert reader.read() == original and current != original
        if kind == "json":
            assert json.loads(original)["song"]["title"] == "vocal"
            assert json.loads(current)["song"]["title"] == "新歌"
        else:
            assert current == b"K:D\nD4|\n"
