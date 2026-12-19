"""Regression cases for the native V3 integration. No GPU or network."""

import ast
import json

import pytest

from amf.assets import ROOT
from amf.host import mark_prompt
from amf.labels import TITLES
from amf.controller import Controller, user_options
from amf.store import Store
from amf.runtime import resolve


def test_native_registration():
    entry = (ROOT / "__init__.py").read_text("utf-8")
    assert "WEB_DIRECTORY" not in entry and "async def comfy_entrypoint" in entry
    host = (ROOT / "amf/host.py").read_text("utf-8")
    assert "studio" not in host and "index.html" not in host
    assert "PromptServer" not in (ROOT / "amf/nodes.py").read_text("utf-8")


@pytest.mark.parametrize("explicit_stamp", [False, True])
def test_headless_workflow_progress_is_not_broadcast(explicit_stamp):
    def submit():
        payload = {"prompt": {"3": {"class_type": "AMF_ScorePreview"}}}
        if explicit_stamp:
            payload.update(workflow_metadata={"workflow_id": "lesson"}, client_id=None)
        else:
            payload["extra_data"] = {"extra_pnginfo": {"workflow": {"id": "lesson"}}}
        mark_prompt(payload)
        assert "client_id" not in payload
        extra = payload["extra_data"]
        assert extra["extra_pnginfo"]["_amf_user"] == "default"
        if not explicit_stamp:
            assert extra["extra_pnginfo"]["workflow"] == {"id": "lesson"}
        client = extra["client_id"]
        assert client and mark_prompt(payload)["extra_data"]["client_id"] == client
        return client

    assert submit() != submit()


def test_prompt_routing_preserves_explicit_clients_and_unrelated_graphs():
    graph = {"1": {"class_type": "AMF_Transcribe"}}
    stamp = {"workflow_id": "lesson"}
    browser = dict(prompt=graph, workflow_metadata=stamp, client_id="browser")
    assert mark_prompt(browser)["client_id"] == "browser"
    assert "client_id" not in browser["extra_data"]
    api = dict(prompt=graph, workflow_metadata=stamp, extra_data={"client_id": "api"})
    assert mark_prompt(api)["extra_data"]["client_id"] == "api"
    assert "client_id" not in mark_prompt({"prompt": graph})["extra_data"]
    other = {"prompt": {"1": {"class_type": "PreviewImage"}}, "workflow_metadata": stamp}
    assert "extra_data" not in mark_prompt(other)


@pytest.mark.parametrize("kind", ["AMF_LoadLoRA", "AMF_MergeLoRA", "AMF_CompareLoRA"])
def test_prompt_file_does_not_schedule_unused_training(kind):
    from amf.loras import USE_ID

    for old in ({}, {"adapter": ["3", 0]}, {"adapter": "a" * 32}):
        for choice in (None, USE_ID, ["7", 0], "ACE-Music/demo.safetensors"):
            values = dict(old)
            if choice is not None:
                values["lora_file"] = choice
            prompt = {"1": {"class_type": kind, "inputs": values}}
            expected = dict(values, adapter="") if choice == "ACE-Music/demo.safetensors" else dict(values)
            assert mark_prompt({"prompt": prompt})["prompt"]["1"]["inputs"] == expected
            assert values.get("adapter") == old.get("adapter")


def test_localized_nodes():
    lang = json.loads((ROOT / "locales/zh/nodeDefs.json").read_text("utf-8"))
    assert set(lang) == {"AMF_" + name for name in TITLES}
    schema = ast.parse((ROOT / "amf/nodes.py").read_text("utf-8"))
    keys = {
        n.args[0].value
        for n in ast.walk(schema)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "schema"
    }
    assert keys == set(TITLES)
    for data in lang.values():
        assert data["display_name"].startswith("ACE Music")
        assert data["inputs"] and data["outputs"]


def test_workflow_parity():
    examples = ROOT / "examples"
    paths = list(examples.glob("*.json"))
    assert len(paths) == 26
    for path in paths:
        graph = json.loads(path.read_text("utf-8"))
        api = json.loads((examples / "api" / path.name).read_text("utf-8"))
        nodes = {str(n["id"]): n for n in graph["nodes"]}
        assert {k: v["class_type"] for k, v in api.items()} == {k: v["type"] for k, v in nodes.items()}
        assert not any(n["type"] == "SaveAudio" for n in nodes.values())
        for edge, source, out, target, slot, kind in graph["links"]:
            receiver = nodes[str(target)]["inputs"][slot]
            sender = nodes[str(source)]["outputs"][out]
            assert receiver["link"] == edge and edge in sender["links"]
            assert sender["type"] == kind and receiver["type"] in ("*", kind)
            assert api[str(target)]["inputs"][receiver["name"]] == [str(source), out]


def test_first_workflow():
    graph = json.loads((ROOT / "examples/api/01-quick-start.json").read_text("utf-8"))
    assert graph["1"]["inputs"]["duration"] == 6
    assert graph["2"]["inputs"]["audio"] == graph["3"]["inputs"]["audio"] == ["1", 0]
    assert graph["4"]["inputs"]["source"] == ["1", 5]
    assert graph["3"]["inputs"]["format"] == "flac"


def test_history_paging_and_query(tmp_path):
    db = Store(tmp_path)
    try:
        for i in range(23):
            job = db.new(dict(caption="民谣", seed=i, lyrics=""), {}, {})
            db.save(job, status="complete" if i < 22 else "paused")
        assert len(db.listing({"status": "complete", "offset": 20})["sessions"]) == 2
        assert not db.listing({"status": "complete", "q": job["id"]})["sessions"]
        row = db.listing({"q": job["id"][:18]})["sessions"][0]
        assert row["id"] == job["id"] and row["status"] == "paused"
        assert row["cover"].startswith("/api/amf/api/sessions/")
    finally:
        db.close()


def test_validate_before_wakeup(tmp_path):
    def unexpected(*_):
        pytest.fail("A malformed input started an engine")

    c = Controller(tmp_path, factory=unexpected, check=unexpected)
    try:
        for opts in (
            {"caption": " "},
            {"caption": "a", "duration": 0.04},
            {"caption": "test", "batch": 9},
            {"caption": "test", "source": "invalid"},
            {"caption": "test", "duration": float("nan")},
        ):
            with pytest.raises(ValueError):
                c.submit(opts)
        assert c.snapshot()["readiness"] == "cold"
        assert not c.store.all()
    finally:
        c.store.close()


def test_automatic_length():
    opts = user_options(dict(caption="乐曲", duration=0, max_duration=0))
    assert opts["duration"] is None and opts["max_duration"] is None


def test_saved_audio_snapshot(tmp_path):
    c = Controller(tmp_path)
    try:
        j = c.store.new({"caption": "a"}, {}, {})
        path = c.store.directory(j["id"]) / "audio.f32"
        path.write_bytes(b"\x00" * 32)
        c.store.save(j, [dict(event="audio", start=0, end=3, sample_rate=48000)], "running")
        assert len(c.playback(j["id"], 0, 3, "preview")) == 24
        with pytest.raises(ValueError):
            c.playback(j["id"], 0, 4, "preview")
        with pytest.raises(ValueError):
            c.playback(j["id"], 0, 3, "track")
    finally:
        c.store.close()


def test_deterministic_backend_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    (tmp_path / "dit").mkdir()
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "lm-int8").mkdir()
    device = {"index": 0, "vendor": "nvidia", "name": "NVIDIA", "total_bytes": 24 << 30, "free_bytes": 24 << 30}
    hardware = {"gpus": [device]}
    assert resolve({}, hw=hardware)["disk_precision"] == "int8"
    with pytest.raises(ValueError):
        resolve({"runtime": "transformers", "precision": "int8"}, hw=hardware)
    assert resolve({"device": "cpu"}, hw=hardware)["runtime"] == "transformers"
