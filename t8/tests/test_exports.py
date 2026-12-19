"""Snapshot and publication checks in temporary libraries. No model calls."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
from threading import Barrier
from unittest.mock import patch

import pytest

from amf import exports, host, media
from amf.exports import ExportAsset, filename, publish_export
from test_edges import cold as cold, song
from tools.amf_cli import Client

SID = "1" * 32
TOKEN = "a" * 16
START = "X:1\nM:4/4\nK:C\nCDEF|"
END = "X:1\nM:4/4\nK:C\nGABc|"


def scored(c):
    j = song(c)
    c.store.save(j, [dict(event="abc", text=START)])
    return j["id"]


@pytest.mark.parametrize(
    "prefix,lead",
    [
        ("  ", "ACE_"),
        ("...", "ACE_"),
        (".demo", "demo_"),
        ("..\\..\\song", "_.._song_"),
        ("CON.test", "_CON.test_"),
        ("nul.mix", "_nul.mix_"),
        ("COM1.music", "_COM1.music_"),
        ("lpt9.demo", "_lpt9.demo_"),
        ("LPT².foo", "_LPT².foo_"),
        ("Aux.mix", "_Aux.mix_"),
        ("PRN.live", "_PRN.live_"),
        ("demo:01?", "demo_01__"),
        ("Cafe\u0301 纯音乐", "Café_纯音乐_"),
        ("../..//piano", "_..__piano_"),
        ("𠮷" * 90, "𠮷" * 48),
        ("中" * 96, "中" * 64),
    ],
)
def test_names_fit_both_assets(tmp_path, prefix, lead):
    asset = ExportAsset(".musicxml", b"<score/>", b"{}")
    path = publish_export(tmp_path, prefix, SID, TOKEN, asset)
    assert path.name.startswith(lead) and path.read_bytes() == asset.content
    assert path.with_suffix(".json").read_bytes() == b"{}"
    for item in tmp_path.iterdir():
        assert item.parent == tmp_path and len(item.name.encode()) <= 255
        assert not item.name.startswith(".") and SID in item.name


def test_two_versions_do_not_share_mutable_paths(cold):
    sid = scored(cold)
    first = {kind: cold.export(sid, kind) for kind in ("abc", "json")}
    original = {kind: path.read_bytes() for kind, path in first.items()}
    cold.store.save(cold.store.get(sid), [dict(event="abc", text=END)])
    for kind in first:
        latest = cold.export(sid, kind)
        assert latest != first[kind] and latest.read_bytes() != original[kind]
        assert first[kind].read_bytes() == original[kind]
        assert cold.export(sid, kind) == latest


def test_edit_during_conversion_keeps_matching_json(cold, monkeypatch):
    sid = scored(cold)
    convert = media.convert_score

    def concurrent_change(abc, kind):
        cold.store.save(cold.store.get(sid), [dict(event="abc", text=END)])
        cold.store.change_song(sid, dict(title="new version"))
        return convert(abc, kind)

    monkeypatch.setattr(media, "convert_score", concurrent_change)
    asset = cold.export_asset(sid, "abc", metadata=True)
    j = json.loads(asset.metadata)
    assert j["abc"] == asset.content.decode().strip() == START and j["song"]["title"] == "歌"
    assert cold.store.get(sid)["abc"] == END


def test_resume_while_exporting_keeps_cursor(cold, monkeypatch):
    sid = song(cold, samples=120, status="paused")["id"]

    def resume(j, path, kind):
        cold.store.save(cold.store.get(sid), [dict(event="audio", start=120, end=220)], "complete")
        path.write_bytes(b"original")
        return path

    monkeypatch.setattr(cold, "_audio_cache", resume)
    asset = cold.export_asset(sid, "wav", metadata=True)
    assert asset.content.name == "song-120.wav"
    saved = json.loads(asset.metadata)
    assert (saved["samples"], saved["status"]) == (120, "paused")
    assert cold.store.get(sid)["samples"] == 220


def test_api_response_does_not_wait_to_reopen_text(cold):
    sid = scored(cold)

    def read(kind):
        return host.dispatch("default", f"sessions/{sid}/{kind}", "GET", {}, None, {})

    with patch.object(host, "service", return_value=cold):
        before = read("abc"), read("json")
        cold.store.save(cold.store.get(sid), [dict(event="abc", text=END)])
        after = read("abc"), read("json")
    for pair, expected in ((before, START), (after, END)):
        assert pair[0].body.decode().strip() == json.loads(pair[1].body)["abc"] == expected
        assert pair[1].content_type == "application/json" and pair[0].charset == "utf-8"
        assert pair[0].headers["Cache-Control"] == "no-store"
    assert not list(cold.store.directory(sid).glob("song-*"))


@pytest.mark.parametrize("kind", ["abc", "midi", "musicxml"])
def test_missing_score_does_not_publish(cold, kind):
    sid = song(cold)["id"]
    with pytest.raises(ValueError, match="No score"):
        cold.export_asset(sid, kind, metadata=True)
    assert not list(cold.store.directory(sid).glob("song-*"))


def test_no_unwanted_companion(cold, tmp_path):
    sid = scored(cold)
    directory = tmp_path / "out"
    for kind, flag in (("abc", False), ("json", True)):
        asset = cold.export_asset(sid, kind, metadata=flag)
        assert asset.metadata is None
        out = publish_export(directory, "item" + kind, sid, TOKEN, asset)
        assert out.read_bytes() == asset.content
    assert len(list(directory.iterdir())) == 2


def test_staged_files_not_visible_on_cancel(tmp_path):
    directory = tmp_path / "out"
    source = tmp_path / "audio"
    source.write_bytes(b"a" * (2 << 20))
    ticks = []

    def stop():
        ticks.append(1)
        assert not list(directory.glob("*.wav")) and not list(directory.glob("*.json"))
        if len(ticks) == 2:
            raise InterruptedError("stopped")

    with pytest.raises(InterruptedError):
        publish_export(directory, "cancel", SID, TOKEN, ExportAsset(".wav", source, b"{}"), stop)
    assert not list(directory.iterdir()) and source.stat().st_size == (2 << 20)


def test_source_truncated_during_copy(tmp_path):
    source = tmp_path / "audio"
    directory = tmp_path / "out"
    source.write_bytes(b"x" * (2 << 20))

    def trim():
        with source.open("r+b") as f:
            f.truncate(1)

    with pytest.raises(OSError, match="Source changed|Incomplete"):
        publish_export(directory, "short", SID, TOKEN, ExportAsset(".wav", source, b"{}"), trim)
    assert not list(directory.iterdir())


@pytest.mark.parametrize("suffix", [".wav", ".json"])
def test_destination_created_during_publish(tmp_path, monkeypatch, suffix):
    output = tmp_path / filename("save", SID, TOKEN, suffix)
    real = exports._publish

    def race(staged, final):
        if final == output:
            if suffix == ".wav":
                assert final.with_suffix(".json").read_bytes() == b"{}"
            output.write_bytes(b"other writer")
        real(staged, final)

    monkeypatch.setattr(exports, "_publish", race)
    with pytest.raises(FileExistsError):
        publish_export(tmp_path, "save", SID, TOKEN, ExportAsset(".wav", b"demo", b"{}"))
    assert list(tmp_path.iterdir()) == [output] and output.read_bytes() == b"other writer"


def test_two_writers_cannot_mix_output_pairs(tmp_path):
    barrier = Barrier(2, timeout=10)

    def writer(n):
        data = str(n).encode()
        try:
            return publish_export(tmp_path, "race", SID, TOKEN, ExportAsset(".wav", data, data), barrier.wait)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        success = [p for p in pool.map(writer, [1, 2]) if p]
    assert len(success) == 1 and len(list(tmp_path.iterdir())) == 2
    assert success[0].read_bytes() == success[0].with_suffix(".json").read_bytes()


@pytest.mark.parametrize(
    "status,content,length", [(200, b"", 0), (200, b"", None), (206, b"part", 4), (200, b"part", 7)]
)
def test_cli_empty_and_partial_responses(tmp_path, status, content, length):
    response = io.BytesIO(content)
    response.status = status
    response.headers = {"Content-Length": str(length)} if length is not None else {}
    output = tmp_path / "song.abc"
    with patch("tools.amf_cli.urlopen", return_value=response), pytest.raises(OSError, match="Incomplete"):
        Client("http://localhost", None).call("export", target=output)
    assert not output.exists()


def test_cli_no_download_for_existing_target(tmp_path):
    target = tmp_path / "exists"
    target.write_text("keep")
    with (
        patch("tools.amf_cli.urlopen", side_effect=AssertionError("unexpected request")),
        pytest.raises(FileExistsError),
    ):
        Client("http://localhost", None).call("export", target=target)
    assert target.read_text() == "keep"
