"""Model replacements, interrupted jobs and integrity of saved training results."""

import errno
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_lora_files import library as library  # noqa: PLC0414 - shared fixture

from amf import assets, loras, runtime, training


def replace_same_stamp(path, payload):
    stamp = path.stat()
    assert len(payload) == stamp.st_size
    fresh = path.with_suffix(".new")
    fresh.write_bytes(payload)
    os.utime(fresh, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    fresh.replace(path)
    assert path.stat().st_mtime_ns == stamp.st_mtime_ns


@pytest.mark.parametrize("task", ["music", "dit"])
def test_replaced_base_digest(tmp_path, task):
    adapter = training.module("adapter")
    path = tmp_path / adapter.weights(task)
    path.parent.mkdir()
    path.write_bytes(b"original")
    first = adapter.base_hash(tmp_path, task)
    replace_same_stamp(path, b"modified")
    assert first != adapter.base_hash(tmp_path, task) == hashlib.sha256(b"modified").hexdigest()


def test_changed_runtime_identity_keeps_legacy_compatibility(tmp_path, monkeypatch):
    name = "lm/config.json"
    path = tmp_path / name
    path.parent.mkdir()
    path.write_bytes(b'{"a":1}')
    monkeypatch.setattr(assets, "MANIFEST", [{"name": name, "size": 7}])
    monkeypatch.setattr(runtime, "PYTHON", Path(sys.executable))
    cfg = {"runtime": "transformers", "disk_precision": "bf16", "drafter": False, "models": str(tmp_path)}
    legacy = hashlib.sha256(json.dumps([(name, 7, path.stat().st_mtime_ns)]).encode()).hexdigest()
    assert runtime.preflight(dict(cfg, fingerprint=legacy)) == legacy
    first = runtime.preflight(cfg)
    replace_same_stamp(path, b'{"a":2}')
    assert first != runtime.preflight(cfg)
    assert first != runtime.preflight(dict(cfg, fingerprint=first))


def test_auxiliary_requires_bf16_native():
    with pytest.raises(ValueError, match="LoRA"):
        runtime.resolve({"runtime": "transformers", "precision": "bf16", "lora_aux": {"task": "dit"}}, {"gpus": []})


def test_missing_or_invalid_index_does_not_hide_private_id(library, monkeypatch):
    _, home, _, _, make = library
    report = make()
    paths = sys.modules["folder_paths"]
    monkeypatch.setattr(paths, "get_filename_list", Mock(side_effect=KeyError("loras")))
    assert loras.choices() == {}
    assert loras.select(home, report["adapter"])[0] == report["adapter"]


def test_index_survives_unreadable_override(library, monkeypatch):
    _, home, _, extra, make = library
    name = loras.publish(home, make(), "")
    original = Path.is_file

    def unavailable(path):
        if path == extra / name:
            raise PermissionError("offline")
        return original(path)

    monkeypatch.setattr(Path, "is_file", unavailable)
    assert loras.choices() == {name: "music"}
    assert loras.select(home, "", name)[1]["task"] == "music"


def test_index_with_invalid_entry_keeps_valid_choices(library, monkeypatch):
    _, home, _, _, make = library
    name = loras.publish(home, make(), "")
    paths = sys.modules["folder_paths"]
    monkeypatch.setattr(paths, "get_filename_list", lambda _: [None, 42, name])
    assert loras.choices() == {name: "music"}


@pytest.mark.parametrize("failure", ["wrong_id", "wrong_answer", "bad_preference", "broken_record"])
def test_spurious_listening_notes_refused(tmp_path, failure):
    c = SimpleNamespace(out=tmp_path)
    folder = training.home(c) / "comparisons"
    folder.mkdir(parents=True)
    identifier = "a" * 32
    key = {"adapted": "B", "comparison": identifier}
    if failure == "wrong_id":
        key["comparison"] = "b" * 32
    if failure == "wrong_answer":
        key["adapted"] = "tie"
    target = folder / (identifier + ".json")
    target.write_text(json.dumps([] if failure == "broken_record" else key), encoding="utf8")
    with pytest.raises(ValueError):
        training.rate(c, identifier, "C" if failure == "bad_preference" else "A", "", "", "", "")
    assert list(folder.iterdir()) == [target]


@pytest.fixture
def job(library, monkeypatch):
    from amf.controller import Controller

    c = Controller(library[0].out)
    trainer = training.module("trainer")
    data = {"rows": [{"split": "train", "group": 0}]}
    monkeypatch.setattr(training.module("data"), "dataset", lambda *_: (None, data))
    report = library[-1]()
    run = Mock(return_value=report)
    monkeypatch.setattr(trainer, "train", run)
    monkeypatch.setattr(training, "isolated", run)
    release = Mock(wraps=c.release)
    monkeypatch.setattr(c, "release", release)
    try:
        yield c, run, release
    finally:
        c.store.close()


@pytest.mark.parametrize(
    "opts",
    [
        {"rank": 9},
        {"layers": 3},
        {"steps": False},
        {"steps": 3.25},
        {"lr": float("nan")},
        {"recompute": "false"},
        {"seed": -2},
        {"save_every": -1},
        {"accumulation": 1.5},
        {"min_delta": float("inf")},
        {"device": "mps"},
    ],
)
def test_bad_training_arguments_keep_loaded_model(job, opts):
    c, run, release = job
    with pytest.raises(ValueError):
        training.train(c, "a" * 32, "auto", "in process", Mock(), Mock(), **opts)
    release.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("mode", ["worker", "in process"])
def test_stop_during_export_removes_incomplete_files(library, job, mode):
    _, home, folder, _, _ = library
    c, run, _ = job
    report = run.return_value

    def interrupt():
        written = [p for p in folder.rglob("*") if p.is_file() and p.stat().st_size]
        if written:
            assert not list(folder.rglob("*.safetensors"))
            raise InterruptedError("cancel while saving")

    with pytest.raises(InterruptedError, match="cancel while saving"):
        training.train(c, "a" * 32, "auto", mode, Mock(), interrupt, save_lora=True)
    assert not any(p.is_file() for p in folder.rglob("*"))
    assert (home / "adapters" / (report["adapter"] + ".safetensors")).exists()
    assert not c.busy_media


def test_in_process_cancel_while_accumulating(job):
    c, run, _ = job
    steps = []

    def microbatches(progress, **opts):
        for i in range(8):
            progress({"stage": "training", "step": 0, "micro": i})
            steps.append(i)
        return run.return_value

    def check():
        if len(steps) >= 2:
            raise InterruptedError()

    run.side_effect = microbatches
    with pytest.raises(InterruptedError):
        training.train(c, "a" * 32, "auto", "in process", Mock(), check, accumulation=8)
    assert steps == [0, 1]
    assert not c.busy_media


def test_index_after_write_invalidates_only_lora_cache(library, monkeypatch):
    _, home, _, _, make = library
    paths = sys.modules["folder_paths"]
    paths.filename_list_cache = {"loras": [], "unet": ["keep"]}
    listing = paths.get_filename_list
    monkeypatch.setattr(paths, "get_filename_list", lambda name: paths.filename_list_cache.get(name, listing(name)))
    name = loras.publish(home, make(), "")
    assert loras.choices() == {name: "music"}
    assert paths.filename_list_cache == {"unet": ["keep"]}


@pytest.mark.parametrize("link_support", [True, False])
def test_export_install_never_overwrites_files(tmp_path, monkeypatch, link_support):
    if not link_support:
        monkeypatch.setattr(os, "link", Mock(side_effect=OSError(errno.ENOTSUP, "no hard links")))
    src = tmp_path / "stage.tmp"
    src.write_bytes(b"new")
    target = tmp_path / "existing.safetensors"
    target.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        loras._install_posix(src, target)
    assert target.read_bytes() == b"keep"
    other = tmp_path / "new.safetensors"
    loras._install_posix(src, other)
    assert other.read_bytes() == b"new"
