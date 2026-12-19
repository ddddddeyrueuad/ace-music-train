"""Twenty native queue checks of history paging, repeat edits, filtering and song reuse."""

import json
from pathlib import Path
from uuid import uuid4

from native_smoke import api, base, execute, load, s, simple, text, value

root = Path(".dev/native-sandbox/user/ACE/default/library").resolve()
if base != "http://127.0.0.1:8298/" or Path(s.get(api + "settings", timeout=15).json()["audio"]).resolve() != root:
    raise RuntimeError("This test is only for the isolated native-sandbox installation")

marker = "history-" + uuid4().hex[:15]


def fetch(route, **params):
    response = s.get(api + route, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def job(sid):
    return fetch("sessions/" + sid)


def rows(**params):
    return fetch("sessions", q=marker, status="audio", **params)["sessions"]


def library(action, sid="", cid="", **data):
    g = load(16)
    g["1"]["inputs"].update(action=action, session=sid, collection_id=cid, **data)
    g["3"] = text("1", 1)
    out = execute(action, g)
    assert value(out, "3") == sid
    return json.loads(value(out, "2"))


def history(expected, *, keyword=marker, preview=False, **params):
    g = load(9)
    g["1"]["inputs"].update(keyword=keyword, **params)
    if not preview:
        g = {k: g[k] for k in ("1", "4")}
    for n, slot in enumerate((0, 2, 3, 4, 5), start=7):
        g[str(n)] = text("1", slot)
    out = execute("find song", g)
    matches = value(out, "4")
    if expected is None:
        assert "没有匹配" in matches and not set(out).intersection(
            {"2", "3", "5", "6", "7", "8", "9", "10", "11"}
        ), out
    else:
        target = job(expected)
        assert expected == value(out, "7") and expected in matches
        assert value(out, "8") == target["options"]["caption"]
        assert value(out, "9") == target["options"]["lyrics"]
        assert value(out, "10") == target["abc"]
        assert int(value(out, "11")) == target["options"]["seed"]
        if preview:
            assert out["3"]["audio"] and out["6"]["images"]
    return matches


def main():
    print("Filter", marker)
    ids = []
    for start, size in ((0, 8), (8, 8), (16, 7)):
        node = load(1)["1"]
        node["inputs"].update(
            caption=marker + f" Cafe\u0301   夜\n曲 {start}",
            lyrics=marker + " 风起\r\n  云落",
            duration=0.32,
            write_score=True,
            seed=start,
            batch=size,
        )
        out = execute("seed history", {"1": node, "2": text("1", 5)})
        ids.extend(out["2"]["text"])
    assert len(set(ids)) == len(ids) == 23
    assert [job(sid)["options"]["seed"] for sid in ids] == list(range(23))
    print("ROUND 1 three native batches, 23 sessions")

    first = rows()
    second = rows(offset=20)
    ordered = [r["id"] for r in first + second]
    assert len(first) == 20 and len(second) == 3 and set(ordered) == set(ids)
    assert fetch("sessions", q=marker, status="audio")["more"]
    assert not fetch("sessions", q=marker, status="audio", offset=20)["more"]
    matches = history(ordered[0])
    assert len(matches.splitlines()) == 21 and "下一页从第 21" in matches
    assert "夜 曲" in matches and matches.splitlines()[0].endswith(ordered[0])
    print("ROUND 2 first page and single-line titles")
    assert history(ordered[19], index=20) == matches
    print("ROUND 3 last entry on page one")
    page = history(ordered[20], index=21)
    assert page.startswith("21. ") and len(page.splitlines()) == 3 and ordered[19] not in page
    print("ROUND 4 first entry on page two")
    assert history(ordered[22], index=23) == page
    print("ROUND 5 last valid match")
    missing = history(None, index=24, preview=True)
    assert "24" in missing and "重置" in missing and ordered[22] in missing
    print("ROUND 6 out of range blocks read and previews")
    history(ordered[0], keyword=marker.upper() + " CAFÉ 夜 曲")
    print("ROUND 7 composed and decomposed text")
    history(ordered[0], keyword=marker + " 风起 云落")
    history(ids[0], keyword=ids[0].upper())
    print("ROUND 8 multiline lyrics, uppercase ID, seed zero")

    a, b, c = ids[:3]
    w = p = None

    def members(data):
        return next(group["songs"] for group in data["playlists"] if group["id"] == p)

    try:
        w = library("create_workspace", name=marker + " 分组")["workspaces"][-1]["id"]
        p = library("create_playlist", name=marker + " 播放")["playlists"][-1]["id"]
        assert members(library("list")) == []
        history(None, playlist=p)
        print("ROUND 9 create and inspect empty collections")

        for kind, cid in (("playlist", p), ("workspace", w)):
            group = library("rename_" + kind, cid=cid, name=" 改名 " + marker + " ")
            assert next(item for item in group[kind + "s"] if item["id"] == cid)["name"] == "改名 " + marker
        title = "雨  夜 " + marker
        library("rename", a, name=title)
        saved = job(a)
        library("rename", a, name=" " + title + " ")
        assert job(a) == saved
        history(a, keyword="雨 夜 " + marker)
        print("ROUND 10 rename collections, repeat song rename")

        for sid in (a, b):
            assert library("move", sid, w)["workspace"] == w
        saved = job(a)
        library("move", a, w)
        assert job(a) == saved
        history(b, workspace=w)
        print("ROUND 11 repeated move preserves recency")

        library("rate", a, rating=1)
        library("rate", b, rating=-1)
        before = job(a)
        library("rate", a, rating=1)
        assert job(a) == before
        history(b, workspace=w, sort="newest")
        print("ROUND 12 repeated vote preserves recency")

        history(a, workspace=w, sort="liked")
        history(a, workspace=w, sort="oldest")
        history(b, index=23, sort="liked")
        print("ROUND 13 liked, oldest, and negative rating on page two")

        for sid in (c, a, b, c, a):
            group = library("add_song", sid, p)
        assert members(group) == [c, a, b]
        print("ROUND 14 adding existing songs preserves order")

        history(a, workspace=" " + w + " ", playlist=" " + p + " ", sort="liked", preview=True)
        history(c, workspace="default", playlist=p)
        assert [x["id"] for x in rows(workspace=w, playlist=p, sort="liked")] == [a, b]
        print("ROUND 15 intersected filters, audio and cover")

        for _ in range(2):
            assert members(library("remove_song", a, p)) == [c, b]
        history(b, workspace=w, playlist=p, sort="liked")
        assert members(library("add_song", a, p)) == [c, b, a]
        print("ROUND 16 repeated removal, explicit re-add goes last")

        before = job(a), library("list")
        for route, data in (
            ("sessions/" + a + "/song", dict(title=["bad"], rating=-1)),
            ("library", dict(action=1)),
            ("library", dict(action="add_song", id=p)),
            ("library", dict(action="delete_workspace", id="default")),
            ("library", dict(action="rename_playlist", id=p, name=True)),
        ):
            reply = s.post(api + route, json=data, timeout=15)
            assert reply.status_code == 400 and reply.json()["error"], reply.text
        assert (job(a), library("list")) == before
        print("ROUND 17 invalid changes fail atomically")

        snapshot = rows(playlist=p)
        library("delete_workspace", cid=w)
        assert rows(playlist=p) == [dict(item, workspace="default") for item in snapshot]
        history(None, workspace=w, preview=True)
        w = None
        assert members(library("list")) == [c, b, a]
        print("ROUND 18 deleting a workspace preserves timestamps, ratings and playlist")

        library("delete_playlist", cid=p)
        history(None, playlist=p, preview=True)
        p = None
        assert job(a)["song"]["title"] == title
        print("ROUND 19 deleted playlist never resolves to all songs")

        execute("release", {"1": simple("AMF_Release", after=a)})
        assert fetch("info")["readiness"] == "cold"
        history(a, keyword=marker, sort="liked", preview=True)
        assert job(a)["seq"] == before[0]["seq"]
        assert fetch("info")["readiness"] == "cold"
        print("ROUND 20 reopen selection after release, audio and cover without generation")
    finally:
        if p and any(row["id"] == p for row in fetch("library")["playlists"]):
            library("delete_playlist", cid=p)
        if w and any(row["id"] == w for row in fetch("library")["workspaces"]):
            library("delete_workspace", cid=w)
    print("All 20 history checks passed")


if __name__ == "__main__":
    main()
