"""Native history, collection changes and snapshot consistency. Cold, disposable libraries."""

from concurrent.futures import ThreadPoolExecutor
from itertools import count
from unittest.mock import patch

import pytest

from test_edges import cold as cold, song


def new_group(db, kind):
    return db.collections(dict(action="create_" + kind, name="收藏"))[kind + "s"][-1]["id"]


def ids(db, **query):
    return [row["id"] for row in db.listing(query)["sessions"]]


def test_multilingual_search_preserves_text(cold):
    db = cold.store
    track = song(cold, lyrics="Cafe\u0301\n  雨\t 夜", upload="demo.wav")
    sid = track["id"]
    db.change_song(sid, {"title": "Straße \r\n Demo"})
    for q in ("CAFÉ 雨 夜", "STRASSE demo", "cafe\u0301\r\n雨", sid.upper()):
        assert ids(db, q=q) == [sid]
    assert not ids(db, q="歌 Café")
    assert db.get(sid)["options"] == track["options"]


def test_absent_fields_are_not_searchable(cold):
    db = cold.store
    j = db.new(dict(caption="歌曲"), {}, {})
    db.save(j, status="complete")
    zero = db.new(dict(caption="有种子", seed=0), {}, {}, sid="a" * 32)
    db.save(zero, status="complete")
    assert not ids(db, q="none")
    assert zero["id"] in ids(db, q="0")
    assert ids(db, q="0", status="complete") == ids(db, q="0")
    db.change_song(j["id"], {"title": "None"})
    assert ids(db, q="none") == [j["id"]]


def test_page_projection_and_snapshot(cold):
    db = cold.store
    j = song(cold, upload="a.wav")
    raw, more = db.history_page({"q": "歌"})
    result = db.listing({"q": "歌"})
    db.change_song(j["id"], {"title": "新歌", "caption": "更新", "lyrics": "歌词"})
    assert not more and raw[0]["song"]["title"] == raw[0]["options"]["caption"] == "歌"
    assert raw[0]["id"] == result["sessions"][0]["id"]
    assert set(result) == {"sessions", "more"}
    assert set(result["sessions"][0]) == {
        "title",
        "rating",
        "workspace",
        "cover",
        "id",
        "caption",
        "status",
        "seconds",
        "seed",
        "updated",
    }
    assert db.listing({"q": "更新"})["sessions"][0]["title"] == "新歌"


@pytest.mark.parametrize("sort", ["liked", "newest", "oldest"])
def test_page_boundaries_with_identical_timestamps(cold, sort):
    db = cold.store
    with patch("amf.store.time.time", return_value=123):
        for i in reversed(range(41)):
            j = db.new(dict(caption="old"), {}, {}, sid=f"{i:032x}")
            db.save(j, status="complete")
    found = []
    for offset in (0, 20, 40, 60):
        page = db.listing(dict(sort=sort, offset=offset))
        assert page["more"] == (offset < 40)
        found += [r["id"] for r in page["sessions"]]
    assert found == [f"{i:032x}" for i in range(41)]


@pytest.mark.parametrize(
    "update",
    [
        {},
        {"title": " 歌 "},
        {"rating": 0},
        {"workspace": "default"},
        {"lyrics": "\r\n文本  "},
        {"caption": "歌", "lyrics": "文本"},
    ],
)
def test_no_change_keeps_history(cold, update):
    db = cold.store
    with patch("amf.store.time.time", side_effect=count(5)):
        first = song(cold, upload="upload.wav", lyrics="文本")
        second = song(cold)
        db.change_song(first["id"], update)
        assert db.get(first["id"]) == first
        assert ids(db) == [second["id"], first["id"]]
        db.change_song(first["id"], dict(rating=1))
        assert ids(db)[0] == first["id"]


@pytest.mark.parametrize("value", [True, 24, ["song"], {"title": "test"}, None, " ", "x" * 513])
def test_invalid_names_are_atomic(cold, value):
    db = cold.store
    sid = song(cold)["id"]
    p = new_group(db, "playlist")
    before = db.collections(), db.get(sid)
    with pytest.raises(ValueError):
        db.change_song(sid, dict(title=value, rating=1))
    for action in ("rename_playlist", "create_workspace"):
        with pytest.raises(ValueError):
            db.collections(dict(action=action, id=p, name=value))
    assert (db.collections(), db.get(sid)) == before


def test_invalid_group_actions(cold):
    db = cold.store
    p = new_group(db, "playlist")
    before = db.collections()
    for request in (
        dict(action=None),
        dict(action=1),
        dict(action="add_song", id=p),
        dict(action="delete_workspace", id="default"),
    ):
        with pytest.raises(ValueError):
            db.collections(request)
    for bad in (0, False, [], {}):
        with pytest.raises(ValueError, match="workspace"):
            cold.submit({"workspace": bad, "caption": "ok"})
    assert db.collections() == before


def test_playlist_replay_and_parallel_add(cold):
    db = cold.store
    p = new_group(db, "playlist")
    songs = [song(cold)["id"] for _ in range(4)]

    def add(sid):
        return db.collections(dict(action="add_song", id=p, song=sid))["playlists"][0]["songs"]

    for sid in songs:
        add(sid)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(row == songs for row in pool.map(add, songs * 3))
    for _ in range(2):
        result = db.collections(dict(action="remove_song", id=p, song=songs[0]))
        assert result["playlists"][0]["songs"] == songs[1:]
    assert add(songs[0]) == songs[1:] + songs[:1]


def test_workspace_delete_preserves_sort_and_playlist(cold):
    db = cold.store
    w = new_group(db, "workspace")
    p = new_group(db, "playlist")
    with patch("amf.store.time.time", side_effect=count(1)):
        for i in range(4):
            item = song(cold)
            if i < 3:
                db.change_song(item["id"], dict(workspace=w, rating=i - 1))
            db.collections(dict(action="add_song", id=p, song=item["id"]))
        before = db.all()
        assert len(ids(db, workspace=f" {w} ", playlist=f" {p} ")) == 3
        db.collections(dict(action="delete_workspace", id=w))
        for j in before:
            j["song"]["workspace"] = "default"
        assert db.all() == before
        assert ids(db, playlist=p, workspace="default") == [j["id"] for j in before]
        assert not ids(db, workspace=w)
        db.collections(dict(action="delete_playlist", id=p))
        assert not ids(db, playlist=p)
        assert db.all() == before


def test_copied_workspace_preserves_original_request(cold):
    db = cold.store
    local = new_group(db, "workspace")
    for group, expected in (("unavailable", "default"), (local, local)):
        j = db.new(dict(caption="from archive"), dict(workspace=group), {})
        assert db.insert_legacy(j, [], "complete", 9)
        restored = db.get(j["id"])
        assert restored["song"]["workspace"] == expected
        assert restored["request"]["workspace"] == group
        assert restored["updated"] == 9
        assert j["id"] in ids(db, workspace=expected)
