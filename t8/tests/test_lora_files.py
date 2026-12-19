"""Native ComfyUI LoRA discovery, export, pinning and legacy compatibility."""

import hashlib
import json
import shutil
import sys
from types import SimpleNamespace

import pytest

from amf import loras, training


@pytest.fixture
def library(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from engine.acemusic.finetune import adapter

    folder = tmp_path / "models" / "loras"
    extra = tmp_path / "extra"
    for p in (folder, extra):
        p.mkdir(parents=True)
    folders = [extra, folder]
    paths = SimpleNamespace(
        models_dir=str(folder.parent),
        get_folder_paths=lambda _: list(map(str, folders)),
        get_filename_list=lambda _: [str(f.relative_to(p)) for p in folders for f in p.rglob("*") if f.is_file()],
    )
    monkeypatch.setitem(sys.modules, "folder_paths", paths)
    c = SimpleNamespace(out=tmp_path / "library", select=lambda cfg: cfg)
    home = training.home(c)

    def make(task="music", layers=1, depth=2):
        tensors = {}
        for _, _, key in adapter.targets(layers):
            tensors[key + ".a"] = torch.ones(8, 4)
            tensors[key + ".b"] = torch.randn(5, 8)
        key = adapter.save(home, tensors, dict(task=task, rank=8, depth=depth, base="test", selected_step=4))
        info, _ = adapter.read(home, key)
        return dict(info, adapter=key)

    return c, home, folder, extra, make


def test_index_and_pinned_files(library, monkeypatch):
    from engine.acemusic.finetune import adapter
    from safetensors.torch import save_file
    import torch

    c, home, folder, extra, make = library
    name = "ACE-Music/中文 专辑/演唱.safetensors"
    a = make(layers=4)
    first = loras.publish(home, a, loras.export_name("中文 专辑\\演唱"))
    assert first == name
    dit = make("dit")
    b = loras.publish(home, dit, "")
    assert b.startswith("ACE-Music/dit-step4-")
    (folder / "not-ace.safetensors").write_bytes(b"broken")
    save_file({"ordinary": torch.ones(3)}, str(folder / "image.safetensors"))
    (folder / "fake.pt").write_bytes((folder / name).read_bytes())
    abc = make("abc", layers=8)
    shutil.copy(home / "adapters" / (abc["adapter"] + ".safetensors"), extra / "piano.safetensors")
    with monkeypatch.context() as m:
        m.setattr(adapter, "read", lambda *args: pytest.fail("list read tensor bodies"))
        assert loras.choices() == {name: "music", b: "dit", "piano.safetensors": "abc"}
    cfg = training.load(c, "", 0.25, filename=name)
    key = cfg["lora"]["id"]
    assert key == a["sha256"][:32] and cfg["lora"]["sha256"] == a["sha256"]
    assert training.load(c, "", 0.25, filename=name) == cfg
    (folder / name).rename(folder / "renamed.safetensors")
    assert name not in loras.choices() and loras.choices()["renamed.safetensors"] == "music"
    assert adapter.read(home, key, a["sha256"])[0]["task"] == "music"
    with pytest.raises(FileNotFoundError):
        training.load(c, a["adapter"], 1, filename=name)
    loras.publish(home, make(layers=4), "中文 专辑/演唱.safetensors")
    assert training.load(c, "", 1, filename=name)["lora"]["id"] != key
    assert training.load(c, a["adapter"], 1)["lora"]["id"] == a["adapter"]
    assert not list(folder.rglob("*.json"))


def test_mixed_slots_zero_bypass_and_legacy_chain(library):
    c, home, _, _, make = library
    music, dit = make("music", depth=3), make("dit", depth=1)
    a, b = [loras.publish(home, report, "") for report in (music, dit)]
    cfg = training.load_dual(c, a, 0.27, b, 0.8)
    assert cfg["loop_depth"] == 3
    assert cfg["lora"]["strength"] == 0.27 and cfg["lora_aux"]["strength"] == 0.8
    assert cfg["lora"]["task"] == "music" and cfg["lora_aux"]["task"] == "dit"
    chained = training.load(c, dit["adapter"], 0.8, training.load(c, music["adapter"], 0.27))
    for slot in ("lora", "lora_aux"):
        assert cfg[slot]["sha256"] == chained[slot]["sha256"]
    assert training.load_dual(c, a, 0, b, 0.8)["lora"]["task"] == "dit"
    assert training.load_dual(c, a, 1, b, 0)["lora"]["task"] == "music"
    baseline = training.load_dual(c, a, 0, b, 0)
    assert "lora" not in baseline and baseline["loop_depth"] == cfg["loop_depth"]
    assert "lora_aux" not in training.load_dual(c, a, 1, loras.OFF, 1, cfg)
    assert training.load_dual(c, loras.OFF, 1, b, -0.2)["lora"]["strength"] == -0.2
    for args in [(a, 0, a, 1), (b, 1, b, 1), (a, 2.1, b, 1), (loras.OFF, 1, loras.OFF, 1)]:
        with pytest.raises(ValueError):
            training.load_dual(c, *args)
    with pytest.raises(ValueError, match="bf16"):
        training.load_dual(c, a, 1, b, 1, dict(precision="int8"))
    with pytest.raises(ValueError, match="ID"):
        training.load(c, "", 1)


@pytest.mark.parametrize("name", ["../a", "a/../b", "/abs", "C:\\abs", "a:stream", ".", "AUX", "a//b", "\\\\pc\\x"])
def test_unsafe_names(name):
    with pytest.raises(ValueError):
        loras.export_name(name)
    with pytest.raises(ValueError):
        loras.locate([], name + ".safetensors")


def test_collision_and_hash_mismatch(library):
    _, home, folder, extra, make = library
    report = make()
    name = loras.export_name("Demo.safetensors")
    (extra / "ACE-Music").mkdir()
    (extra / "ACE-Music" / name).write_bytes(b"existing")
    first = loras.publish(home, report, name)
    assert first.endswith("Demo-001.safetensors")
    assert loras.publish(home, report, name).endswith("Demo-002.safetensors")
    assert hashlib.sha256((folder / first).read_bytes()).hexdigest() == report["sha256"]
    assert (extra / "ACE-Music" / name).read_bytes() == b"existing"
    with pytest.raises(ValueError, match="changed"):
        loras.publish(home, dict(report, sha256="invalid"), name)
    key, _ = loras.select(home, "", first)
    (home / "adapters" / (key + ".safetensors")).write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed"):
        loras.select(home, "", first)


def test_refresh_after_directory_rename(library, monkeypatch):
    _, home, folder, _, make = library
    name = loras.publish(home, make(), "Album/renamed.safetensors")
    paths = sys.modules["folder_paths"]
    paths.filename_list_cache = {"loras": "stale", "checkpoints": "keep"}
    original = paths.get_filename_list

    def listing(key):
        if key in paths.filename_list_cache:
            raise FileNotFoundError("old folder")
        return original(key)

    monkeypatch.setattr(paths, "get_filename_list", listing)
    (folder / "ACE-Music/Album").rename(folder / "ACE-Music/Album2")
    assert loras.choices() == {name.replace("Album", "Album2"): "music"}
    assert paths.filename_list_cache == {"checkpoints": "keep"}


def test_oversized_and_invalid_files_are_never_imported(library, monkeypatch):
    c, home, folder, _, make = library
    name = loras.publish(home, make(), "")
    monkeypatch.setattr(training.module("adapter"), "MAX_BYTES", 48)
    with pytest.raises(ValueError, match="size"):
        training.load(c, "", 1, filename=name)
    (folder / "fake.safetensors").write_bytes(b"not a LoRA")
    assert not loras.choices()
    from safetensors import SafetensorError

    with pytest.raises(SafetensorError):
        training.load(c, "", 1, filename="fake.safetensors")
    assert len(list((home / "adapters").glob("*.safetensors"))) == 1


@pytest.mark.parametrize("mode", ["worker", "in process"])
def test_training_export_modes_and_readonly(library, monkeypatch, mode):
    c, home, folder, _, make = library
    report = make()
    trainer = training.module("trainer")
    monkeypatch.setattr(training, "exclusive", lambda c, run, check: run())
    manifest = {"rows": [{"split": "train", "group": 0}]}
    monkeypatch.setattr(training.module("data"), "dataset", lambda *args: (None, manifest))
    monkeypatch.setattr(training, "isolated", lambda *args: report.copy())
    monkeypatch.setattr(trainer, "train", lambda **kwargs: report.copy())
    args = c, "a" * 32, "auto", mode, None, None
    assert training.train(*args, save_lora=False) == report
    result = training.train(*args, save_lora=True, lora_name="专辑/段落")
    assert result["lora_file"] == "ACE-Music/专辑/段落.safetensors"
    assert (folder / result["lora_file"]).is_file()
    (folder / "ACE-Music" / "readonly").write_text("file", encoding="utf8")
    failed = training.train(*args, save_lora=True, lora_name="readonly/blocked")
    assert failed["adapter"] == report["adapter"] and failed["lora_export_error"]
    assert (home / "adapters" / (report["adapter"] + ".safetensors")).is_file()


def test_dual_file_example():
    from amf.assets import ROOT

    graph = json.loads((ROOT / "examples/api/26-lora-files.json").read_text("utf8"))
    assert graph["1"]["class_type"] == "AMF_DualLoRA"
    assert graph["1"]["inputs"]["music_lora"] == graph["1"]["inputs"]["dit_lora"] == loras.OFF
    assert graph["2"]["inputs"]["runtime"] == ["1", 0]


@pytest.mark.parametrize("bad", ["missing_base", "depth_bool", "format_bool", "dtype", "wrong_rank", "empty"])
def test_bad_header_is_not_selectable(library, bad):
    import torch
    from safetensors.torch import save_file
    from engine.acemusic.finetune import adapter

    c, home, folder, _, make = library
    meta, weights = adapter.read(home, make()["adapter"])
    key = "self_attn.q_proj.a"
    if bad == "missing_base":
        del meta["base"]
    elif bad == "depth_bool":
        meta["depth"] = True
    elif bad == "format_bool":
        meta["format"] = True
    elif bad == "dtype":
        weights[key] = weights[key].half()
    elif bad == "wrong_rank":
        weights[key] = torch.ones(2, 4)
    elif bad == "empty":
        weights[key] = torch.empty(8, 0)
    save_file(weights, str(folder / "bad.safetensors"), metadata={"amf": json.dumps(meta)})
    assert not loras.choices()
    with pytest.raises(ValueError):
        training.load(c, "", 1, filename="bad.safetensors")
    assert len(list((home / "adapters").glob("*.safetensors"))) == 1


@pytest.mark.parametrize("problem", [PermissionError, FileNotFoundError])
def test_broken_index_does_not_disable_id_loading(library, monkeypatch, problem):
    c, _, _, _, make = library
    report = make()

    def inaccessible(_):
        raise problem("LoRA folder unavailable")

    monkeypatch.setattr(sys.modules["folder_paths"], "get_filename_list", inaccessible)
    assert loras.choices() == {}
    assert training.load(c, report["adapter"], 1)["lora"]["id"] == report["adapter"]


def test_bad_extra_root_does_not_hide_good_root(library, monkeypatch):
    _, home, folder, extra, make = library
    name = loras.publish(home, make(), "A.safetensors")
    path_type = type(folder)
    resolve = path_type.resolve

    def unavailable(path, *args, **kwargs):
        if path == extra:
            raise OSError("offline drive")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "resolve", unavailable)
    assert loras.choices() == {name: "music"}


def test_filename_alone_is_not_a_training_dataset(library, monkeypatch):
    from engine.acemusic.finetune import adapter, compare

    _, home, folder, _, make = library
    report = make()
    file = loras.publish(home, report, "")
    key, _ = loras.select(home, "", file)
    monkeypatch.setattr(adapter, "base_hash", lambda *args: report["base"])
    with pytest.raises(ValueError, match="数据集|dataset"):
        compare.paired(home, folder, key, 1, 42, "cpu")


def test_invalid_strength_is_rejected_before_cache_write(library):
    c, home, _, _, make = library
    a, b = [loras.publish(home, make(task), "") for task in ("music", "dit")]
    for invalid in (True, "0.5", float("nan"), float("inf"), 2.01):
        with pytest.raises(ValueError, match="strength"):
            training.load_dual(c, a, 0.8, b, invalid)
    assert len(list((home / "adapters").glob("*.safetensors"))) == 2
