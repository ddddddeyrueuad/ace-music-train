"""Regression checks for model cache selection, warm reuse and failed worker startup."""

import hashlib
import json
import queue
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from amf import assets, host, runtime
from test_controller import fixture_engine, service as service
from test_edges import cold as cold


def create_cache(root, precision):
    folder = assets.FOLDERS[precision]
    cache = root / folder / ".acemusic/drafter"
    cache.mkdir(parents=True)
    inputs = {}
    entries = []
    for directory, names in (
        ("drafter", ("config.json", "model.safetensors")),
        (folder, ("config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json")),
    ):
        for name in names:
            path = root / directory / name
            path.parent.mkdir(exist_ok=True)
            if name.endswith(".json"):
                raw = b"{}"
            else:
                header = b'{"one":{}}'
                raw = len(header).to_bytes(8, "little") + header
            path.write_bytes(raw)
            rel = path.relative_to(root).as_posix()
            inputs[rel] = hashlib.sha256(raw).hexdigest()
            entries.append(dict(name=rel, size=len(raw), sha256=inputs[rel], git=None))
    fields = {
        k: dict(shape=[2], data_offsets=[i * 2, i * 2 + 2])
        for i, k in enumerate(("d2t", "lm_head.weight", "markov_head.markov_w2.weight"))
    }
    header = json.dumps(fields).encode()
    outputs = {}
    for name, raw in (
        ("model.safetensors", len(header).to_bytes(8, "little") + header + b"abcdef"),
        ("config.json", b'{"draft_vocab_size":2}'),
    ):
        (cache / name).write_bytes(raw)
        outputs[name] = hashlib.sha256(raw).hexdigest()
    (cache / "prepared-v1.json").write_text(json.dumps(dict(inputs=inputs, outputs=outputs)))
    return cache, entries


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    cache, manifest = create_cache(tmp_path, "int8")
    monkeypatch.setattr(assets, "MANIFEST", manifest)
    monkeypatch.setattr(runtime, "PYTHON", Path(sys.executable))
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    cfg = runtime.resolve(dict(runtime="vllm", precision="int8", drafter=True), hw={"gpus": []})
    assert runtime.preflight(cfg) == runtime.preflight(cfg, True)
    return cache, cfg


@pytest.mark.parametrize(
    "fault",
    [
        "missing-config",
        "missing-marker",
        "missing-weights",
        "marker-directory",
        "wrong-source",
        "bad-json",
        "bad-config",
        "truncated",
        "bad-shape",
        "wrong-digest",
    ],
)
def test_drafter_validation(prepared, fault):
    cache, cfg = prepared
    marker = cache / "prepared-v1.json"
    config = cache / "config.json"
    weights = cache / "model.safetensors"
    if fault == "missing-config":
        config.unlink()
    elif fault == "missing-marker":
        marker.unlink()
    elif fault == "missing-weights":
        weights.unlink()
    elif fault == "marker-directory":
        marker.unlink()
        marker.mkdir()
    elif fault == "wrong-source":
        record = json.loads(marker.read_text())
        record["inputs"]["lm-int8/model.safetensors"] = "a" * 64
        marker.write_text(json.dumps(record))
    elif fault == "bad-json":
        marker.write_text("[")
    elif fault == "bad-config":
        config.write_text("{}")
    elif fault == "truncated":
        weights.write_bytes(weights.read_bytes()[:-1])
    elif fault == "bad-shape":
        weights.write_bytes(weights.read_bytes().replace(b"[2]", b"[3]"))
    elif fault == "wrong-digest":
        record = json.loads(marker.read_text())
        record["outputs"]["model.safetensors"] = None
        marker.write_text(json.dumps(record))
    report = runtime.model_status(cfg)
    assert not report["ready"] and (report["missing"] or report["invalid"])
    with pytest.raises(FileNotFoundError, match="--prepare-drafter --precision int8"):
        runtime.preflight(cfg)
    assert assets.inspect_models(Path(cfg["models"]), "int8", True)["ready"]


def test_full_hash_detects_same_size_payload_change(prepared):
    cache, cfg = prepared
    weights = cache / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"x")
    assert runtime.model_status(cfg)["ready"]
    assert not runtime.model_status(cfg, True)["ready"]
    with pytest.raises(FileNotFoundError, match="digest mismatch"):
        runtime.preflight(cfg, True)


def test_prefer_complete_prepared_root(prepared, monkeypatch):
    cache, cfg = prepared
    first = Path(cfg["models"])
    second = first / "alternative"
    second.mkdir()
    create_cache(second, "int8")
    shutil.copyfile(cache / "prepared-v1.json", second / "lm-int8/.acemusic/drafter/prepared-v1.json")
    (cache / "config.json").unlink()
    monkeypatch.delenv("AMF_MODELS")
    monkeypatch.setattr(assets, "model_roots", lambda: [first, second])
    options = dict(runtime="vllm", precision="int8", drafter=True)
    assert runtime.resolve(options, hw={"gpus": []})["models"] == str(second)
    assert runtime.resolve(dict(options, models=str(first)), hw={"gpus": []})["models"] == str(first)
    assert runtime.resolve(dict(options, drafter=False), hw={"gpus": []})["models"] == str(first)


def test_unprepared_switch_keeps_ready_engine(service, monkeypatch):
    previous = service.ready({"device": "cpu"})
    root = Path(service.config["models"])
    cache, manifest = create_cache(root, "int8")
    (cache / "model.safetensors").unlink()
    monkeypatch.setattr(assets, "MANIFEST", manifest)
    monkeypatch.setattr(runtime, "PYTHON", Path(sys.executable))
    service.check = runtime.preflight
    with pytest.raises(FileNotFoundError, match="--prepare-drafter"):
        service.ready({"runtime": "vllm", "precision": "int8", "drafter": True})
    assert service.engine is previous and not previous.closed and service.snapshot()["readiness"] == "ready"
    assert service.config["runtime"] == "transformers"


def test_cold_media_skips_drafter_check(service):
    service.store.write("settings", dict(launch=dict(runtime="vllm", precision="int8", drafter=True)))
    job = service.import_audio((assets.ROOT / "examples/input/AMF-Riff.wav").read_bytes())
    assert job["samples"] and service.snapshot()["readiness"] == "cold"


def fake_worker(state="ready"):
    e = Mock(info={"readiness": state}, events=queue.Queue(), closed=False, log="engine.log")

    def close():
        e.closed = True
        e.events.put(dict(kind="exit", message="closed"))

    e.close.side_effect = close
    return e


@pytest.fixture
def unit(cold, tmp_path, monkeypatch):
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    monkeypatch.setattr(runtime, "hardware", lambda: {"gpus": []})
    cold.check = Mock(return_value="model-1")
    cold.factory = Mock(side_effect=lambda *_: fake_worker())
    return cold


def test_reuse_checks_fingerprints_and_changed_arguments(unit):
    args = dict(device="cpu", runtime="transformers")
    e = unit.ready(args)
    before = unit.config.copy()
    updated = dict(args, kv_mib=300, gpu_share=0.3, draft_music=64, draft_text=10, gpu=4)
    assert unit.ready(updated, verify=True) is e and unit.check.call_args.args[1] is True
    assert runtime.command(before) == runtime.command(unit.config)
    assert unit.ready(args) is e and unit.config == before
    unit.check.return_value = "model-2"
    other = unit.ready(args)
    assert other is not e and e.closed
    assert unit.ready(dict(args, low_vram=True)) is not other and other.closed


def test_disconnect_does_not_carry_loras_into_next_song(unit):
    def worker(*_):
        e = fake_worker()
        e.call.return_value = dict(options=dict(seed=7, caption="test", lyrics=""), capacity=1, group_key="song")
        return e

    unit.factory = Mock(side_effect=worker)
    unit._schedule = Mock()
    cfg = dict(runtime="comfy", precision="bf16", device="cpu", loop_depth=3,
               lora=dict(id="a" * 32, task="music"), lora_aux=dict(id="b" * 32, task="dit"))
    first = unit.submit(dict(caption="first"), cfg)
    unit.control(first["id"], "stop")
    saved = unit.store.get(first["id"])["config"]
    assert saved["lora"] == cfg["lora"] and saved["lora_aux"] == cfg["lora_aux"]
    engine = unit.engine
    second = unit.submit(dict(caption="second"))
    unit.control(second["id"], "stop")
    plain = unit.store.get(second["id"])["config"]
    assert "lora" not in plain and "lora_aux" not in plain and plain["loop_depth"] == 3
    assert engine.closed
    plain_engine = unit.engine
    assert unit.ready() is plain_engine
    unit.ready(saved)
    assert unit.config["lora"] == cfg["lora"] and unit.config["lora_aux"] == cfg["lora_aux"]


@pytest.mark.parametrize(
    "field,value", [("gpu", False), ("draft_music", 65), ("draft_text", True), ("kv_mib", -1), ("gpu_share", 1.5)]
)
def test_reuse_validates_unused_inputs(unit, field, value):
    options = dict(device="cpu", gpu=0, draft_text=1)
    worker = unit.ready(options)
    with pytest.raises(ValueError, match=field):
        unit.ready({**options, field: value})
    assert unit.engine is worker and not worker.closed


def test_auto_memory_does_not_rebudget_for_inactive_draft_change(unit, monkeypatch):
    device = dict(total_bytes=24 << 30, index=0, vendor="nvidia", name="GPU", free_bytes=24 << 30)
    monkeypatch.setattr(runtime, "hardware", lambda: dict(gpus=[device]))
    raw = dict(runtime="auto", precision="auto", draft_text=-1)
    worker = unit.ready(raw)
    resolved = unit.select(raw)
    device["free_bytes"] = 4 << 30
    assert unit.ready(resolved) is worker
    assert unit.ready(dict(raw, draft_text=7)) is worker
    assert unit.config["precision"] == "bf16" and unit.config["kv_mib"] == 4096
    assert unit.ready(dict(raw, kv_mib=256)) is not worker


@pytest.mark.parametrize("backend", ["mlx", "cpp"])
def test_active_draft_length_changes_worker(unit, backend):
    raw = dict(runtime=backend, precision="bf16", drafter=True, draft_text=2)
    previous = unit.ready(raw)
    assert unit.ready(dict(raw, draft_text=3)) is not previous


def test_parallel_switch_does_not_break_loading(unit):
    e = fake_worker("cold")
    unit.factory = Mock(return_value=e)
    seen = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        f = pool.submit(unit.ready, dict(device="cpu"), seen.set)
        try:
            assert seen.wait(3)
            with pytest.raises(RuntimeError, match="loading"):
                unit.ready(dict(device="cpu", loop_depth=3))
            assert not e.closed
        finally:
            e.events.put(dict(kind="capabilities", data=dict(readiness="ready")))
        assert f.result(5) is e
    assert not unit.warm_waiters


def test_parallel_submissions_keep_independent_configs(unit):
    e = fake_worker("cold")
    unit.factory = Mock(return_value=e)

    def respond(op, data=None):
        if op == "normalize":
            return dict(options=dict(seed=data["seed"], caption="test", lyrics=""), capacity=1, group_key="song")

    e.call.side_effect = respond
    futures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            for length in (2, 9):
                seen = threading.Event()
                futures.append(
                    pool.submit(
                        unit.submit,
                        dict(caption="test", seed=length),
                        dict(device="cpu", draft_text=length),
                        seen.set,
                    )
                )
                assert seen.wait(3)
        finally:
            e.events.put(dict(kind="capabilities", data=dict(readiness="ready")))
        jobs = [unit.store.get(f.result(5)["id"]) for f in futures]
    assert [job["config"]["draft_text"] for job in jobs] == [2, 9]
    assert unit.factory.call_count == 1


@pytest.mark.parametrize("info", [None, {}, {"readiness": "bogus"}])
def test_bad_capabilities_fail_cleanly_and_retry(unit, info):
    e = fake_worker("cold")
    e.call.side_effect = lambda *_: e.events.put(dict(kind="capabilities", data=info))
    unit.factory = Mock(side_effect=[e, fake_worker()])
    with pytest.raises(RuntimeError, match="Invalid ACE executor readiness"):
        unit.ready({})
    assert e.closed and unit.engine is None and unit.snapshot()["readiness"] == "failed"
    assert unit.ready({}) and unit.snapshot()["readiness"] == "ready"


def test_event_thread_start_failure_cleanup(unit, monkeypatch):
    e = fake_worker()
    unit.factory = Mock(return_value=e)
    with monkeypatch.context() as ctx:
        ctx.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("cannot create thread")))
        with pytest.raises(RuntimeError, match="cannot create thread"):
            unit.ready({})
    assert e.closed and unit.engine is None and unit.selection is None and unit.pump_done
    assert unit.snapshot()["readiness"] == "failed" and "cannot create thread" in unit.info["error"]


def test_reader_start_preserves_failure(tmp_path, monkeypatch):
    cfg = runtime.resolve(dict(device="cpu"), hw={"gpus": []})
    monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("reader start failed")))
    with pytest.raises(RuntimeError, match="reader start failed"):
        fixture_engine(tmp_path, cfg)


def test_settings_round_trip_keeps_auto_and_running_process(unit, monkeypatch):
    monkeypatch.setattr(host, "_services", {"default": unit})
    monkeypatch.setattr(host, "home", lambda _: unit.out.parent)
    e = unit.ready(dict(device="cpu"))
    settings = host.dispatch("default", "settings", "GET", {}, None, {})
    assert settings["models"] != "auto" and settings["launch"]["models"] == "auto"
    assert host.save_settings("default", unit, settings) == dict(restarting=False)
    assert unit.settings()["models"] == "auto" and unit.engine is e and not e.closed
    assert host.save_settings("default", unit, dict(launch=dict(loop_depth=3))) == dict(restarting=True)
    assert e.closed and unit.settings()["loop_depth"] == 3
