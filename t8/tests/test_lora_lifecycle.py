"""LoRA cancellation, A/B ordering, library isolation and file lifecycle."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from test_lora_files import library as library  # noqa: PLC0414 - pytest fixture re-export

from amf import host, loras, training
from amf.controller import Controller


@pytest.fixture
def control(library):
    c = Controller(library[0].out)
    try:
        yield c
    finally:
        c.release(force=True)
        c.store.close()


@pytest.mark.parametrize("reverse", [0, 1])
def test_playback_times_match_random_order(control, monkeypatch, reverse):
    import torch

    def pair(*args, **kwargs):
        return torch.ones(480, 2), torch.ones(960, 2), {"task": "music", "output_seconds": [0.01, 0.02]}

    monkeypatch.setattr(training.module("compare"), "paired", pair)
    monkeypatch.setattr(training.secrets, "randbits", lambda n: reverse)
    out, report = training.compare(control, "id", 1, "auto", 7, "cpu", "train", 0, 1, 5, lambda: None)
    assert "adapted" not in report
    seconds = [x["waveform"].shape[-1] / x["sample_rate"] for x in out]
    assert report["output_seconds"] == seconds
    file = training.home(control) / "comparisons" / (report["comparison"] + ".json")
    key = json.loads(file.read_text("utf8"))
    assert key["output_seconds"] == seconds
    assert key["adapted"] == ("A" if reverse else "B")


@pytest.mark.parametrize("problem", ["missing_dataset", "bad_index", "wrong_base", "wrong_depth"])
def test_invalid_audition_keeps_active_engine(control, library, monkeypatch, problem):
    from engine.acemusic.finetune import adapter, data

    _, home, _, _, make = library
    info, matrices = adapter.read(home, make()["adapter"])
    dataset_id = "c" * 32
    key = adapter.save(home, matrices, dict(info, dataset=dataset_id))
    folder = home / "datasets" / dataset_id
    if problem != "missing_dataset":
        folder.mkdir(parents=True)
        row = {"split": "train", "group": 0, "id": "a" * 32, "codes": [1, 2]}
        data.json_write(
            folder / "manifest.json",
            {
                "dataset": dataset_id,
                "model": data.MODEL,
                "rights": "own",
                "task": "music",
                "depth": 1 if problem == "wrong_depth" else 2,
                "rows": [row],
            },
        )
    monkeypatch.setattr(adapter, "base_hash", lambda *_: "other" if problem == "wrong_base" else info["base"])
    monkeypatch.setattr(training.module("compare"), "language", lambda *_: pytest.fail("unexpected model load"))
    release = Mock(wraps=control.release)
    monkeypatch.setattr(control, "release", release)
    with pytest.raises(ValueError):
        training.compare(
            control, key, 1, "auto", 7, "cpu", "train", int(problem == "bad_index"), 1, 4, lambda: None
        )
    release.assert_not_called()
    assert control.busy_media == 0


def test_valid_audition_reserves_only_rendering(control, library, monkeypatch):
    from engine.acemusic.finetune import adapter, compare

    _, home, _, _, make = library
    info, matrices = adapter.read(home, make("abc")["adapter"])
    key = adapter.save(home, matrices, dict(info, dataset="c" * 32))
    row = {"split": "train", "id": "a" * 32, "target": [1, 2]}
    monkeypatch.setattr(compare, "dataset", lambda *_: (None, {"task": "abc", "depth": 2, "rows": [row]}))

    def base_hash(*args):
        assert control.busy_media == 0
        return info["base"]

    def sample(*args):
        assert control.busy_media == 1
        return "X:1\nK:C\nC D E F |]"

    monkeypatch.setattr(adapter, "base_hash", base_hash)
    monkeypatch.setattr(adapter, "apply", Mock())
    monkeypatch.setattr(compare, "language", Mock())
    monkeypatch.setattr(compare, "sample", sample)
    monkeypatch.setattr(training, "score_audio", lambda value: (value, {"parsed": True}))
    out, report = training.compare(control, key, 1, "auto", 7, "cpu", "train", 0, 1, 4, lambda: None)
    assert report["same_tokens"] and out[0] == out[1] and report["A"]["parsed"]
    assert control.busy_media == 0


@pytest.fixture
def fake_fit(library, monkeypatch):
    trainer = training.module("trainer")
    report = library[-1]()
    manifest = {"validation": 0, "rows": [{"split": "train", "group": 0}]}
    monkeypatch.setattr(training.module("data"), "dataset", lambda *args: (None, manifest))
    run = Mock(return_value=report)
    monkeypatch.setattr(trainer, "train", run)
    monkeypatch.setattr(training, "isolated", run)
    return run


@pytest.mark.parametrize("mode", ["worker", "in process"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_cancel_prevents_public_export(control, library, fake_fit, monkeypatch, mode, when):
    release = Mock(wraps=control.release)
    monkeypatch.setattr(control, "release", release)

    def cancel():
        if when == "before" or fake_fit.called:
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        training.train(control, "d" * 32, "auto", mode, lambda _: None, cancel, save_lora=True)
    assert fake_fit.call_count == int(when == "after")
    assert release.call_count == int(when == "after")
    assert control.busy_media == 0
    assert not list(library[2].rglob("*.safetensors"))
    assert training.exclusive(control, lambda: "ready") == "ready"


@pytest.mark.parametrize(
    "override",
    [{"execution": "other"}, {"patience": 1}, {"save_lora": "false"}, {"device": "cpu", "optim": "adamw8bit"}],
)
def test_invalid_training_preserves_current_engine(control, fake_fit, monkeypatch, override):
    release = Mock(wraps=control.release)
    monkeypatch.setattr(control, "release", release)
    opts = {
        "dataset": "d" * 32,
        "execution": "in process",
        "models": "auto",
        "progress": lambda _: None,
        "check": lambda: None,
    }
    with pytest.raises(ValueError):
        training.train(control, **{**opts, **override})
    release.assert_not_called()
    fake_fit.assert_not_called()


def test_missing_shared_registry_keeps_private_result(control, fake_fit, monkeypatch):
    def missing(name):
        raise KeyError(name)

    monkeypatch.setattr(sys.modules["folder_paths"], "get_folder_paths", missing)
    report = training.train(control, "d" * 32, "auto", "in process", lambda _: None, lambda: None, save_lora=True)
    assert report["lora_export_error"]
    path = training.home(control) / "adapters" / (report["adapter"] + ".safetensors")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["sha256"]


def test_cancel_waiting_for_media_keeps_engine(control, fake_fit, monkeypatch):
    from contextlib import contextmanager
    from threading import Event

    cancelled = Event()

    @contextmanager
    def wait():
        cancelled.set()
        yield

    def check():
        if cancelled.is_set():
            raise InterruptedError()

    release = Mock(wraps=control.release)
    monkeypatch.setattr(control, "release", release)
    monkeypatch.setattr(control, "media_lock", wait())
    with pytest.raises(InterruptedError):
        training.train(control, "d" * 32, "auto", "worker", lambda _: None, check)
    release.assert_not_called()
    fake_fit.assert_not_called()


@pytest.mark.parametrize("strength", [False, 2.01, float("nan"), float("inf"), "1"])
def test_bad_strength_rejected_before_reading_weights(tmp_path, strength):
    for operation in ("merge", "compare"):
        with pytest.raises(ValueError, match="strength"):
            if operation == "merge":
                training.module("merge").export(tmp_path, tmp_path, tmp_path / "new", "a" * 32, strength, [])
            else:
                training.module("compare").paired(tmp_path, tmp_path, "a" * 32, strength, 42, "cpu")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["blank_hash", "duplicate", "boolean", "missing_step", "missing_entry"])
def test_inconsistent_checkpoint_is_rejected(control, library, problem):
    from engine.acemusic.finetune import adapter

    _, home, _, _, make = library
    info, matrices = adapter.read(home, make()["adapter"])
    key = adapter.save(home, matrices, dict(info, selected_step=1, run_id="a" * 32))
    row = {"step": 1, "adapter": key, "sha256": adapter.read(home, key)[0]["sha256"]}
    report = {"run_id": "a" * 32, "selected_step": 1, "checkpoints": [row]}
    assert training.checkpoint(control, json.dumps(report), -1)[0] == key
    if problem == "blank_hash":
        row["sha256"] = ""
    elif problem == "duplicate":
        report["checkpoints"].append(row)
    elif problem == "boolean":
        row["step"] = True
    elif problem == "missing_step":
        del report["selected_step"]
    else:
        del row["adapter"]
    with pytest.raises(ValueError, match="checkpoint"):
        training.checkpoint(control, json.dumps(report), -1)


def test_shared_export_race_keeps_each_result(library):
    _, home, folder, _, make = library
    reports = [make("dit") for _ in range(5)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in range(20):
            name = f"演唱{i}/专辑/live.safetensors"
            files = list(pool.map(lambda row, dest=name: loras.publish(home, row, dest), reports))
            assert len(set(files)) == len(reports)
            for file, report in zip(files, reports):
                assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == report["sha256"]
    assert all(f.suffix == ".safetensors" for f in folder.rglob("*") if f.is_file())


def test_shared_file_import_is_independent_after_library_switch(library, monkeypatch, tmp_path):
    _, home, folder, _, make = library
    report = make()
    name = loras.publish(home, report, "live.safetensors")
    monkeypatch.setattr(host, "_services", {})
    monkeypatch.setattr(host, "home", lambda owner: tmp_path / "switch")
    monkeypatch.setattr(host, "resolve", lambda config: {"models": config["models"]})
    first = host.service("default")
    try:
        a = training.home(first)
        key, meta = loras.select(a, "", name)
        host.save_settings("default", first, {"audio": str(tmp_path / "switch" / "新曲库")})
        second = host.service("default")
        b = training.home(second)
        with pytest.raises(FileNotFoundError):
            loras.select(b, key)
        assert loras.select(b, "", name) == (key, meta)
        (folder / name).rename(folder / "renamed.safetensors")
        assert loras.select(b, key) == (key, meta)
        host.save_settings("default", second, {"audio": str(a.parent)})
        previous = host.service("default")
        assert training.home(previous) == a != b
        assert loras.select(a, key) == (key, meta)
    finally:
        for item in host._services.values():
            item.release(force=True)
            item.store.close()
