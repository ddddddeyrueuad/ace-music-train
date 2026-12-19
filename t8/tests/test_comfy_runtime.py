"""Host selection, dependency isolation and the ComfyUI memory-manager contract."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from amf import native, runtime
from amf.controller import Controller
from amf.host import diagnostics


@pytest.fixture
def embedded(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy.model_management", SimpleNamespace())
    monkeypatch.setattr(native, "host_issues", lambda: [])
    monkeypatch.setattr(native, "PYTHON", tmp_path / "absent")
    monkeypatch.setattr(runtime, "PYTHON", tmp_path / "absent")
    monkeypatch.setattr(runtime, "hardware", Mock(side_effect=AssertionError("started a hardware probe")))
    monkeypatch.setattr(runtime, "model_status", lambda *a, **k: dict(ready=True, fingerprint="same"))
    monkeypatch.setenv("AMF_MODELS", str(tmp_path / "models"))
    return tmp_path


@pytest.mark.parametrize("precision", ("auto", "int4", "int8", "bf16"))
def test_host_needs_no_extra_python(embedded, precision):
    cfg = runtime.resolve({"precision": precision})
    assert cfg["runtime"] == "comfy" and cfg["audio_backend"] == "pytorch"
    assert cfg["disk_precision"] == ("bf16" if precision == "auto" else precision)
    assert runtime.preflight(cfg) == "same"
    with pytest.raises(ValueError, match="no worker"):
        runtime.command(cfg)
    c = Controller(embedded / "user")
    try:
        info = diagnostics(c, runtime=cfg)
        assert info["installed"] and info["python"] == sys.executable
        assert info["in_process"] and c.engine is None
    finally:
        c.store.close()


def test_explicit_comfy_does_not_silently_use_private_interpreter(embedded, monkeypatch):
    monkeypatch.setattr(native, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(native, "host_issues", lambda: ["Qwen3.5 required"])
    assert not native.prefer_host({})
    cfg = runtime.resolve({"runtime": "comfy"})
    assert cfg["runtime"] == "comfy"
    with pytest.raises(RuntimeError, match="Qwen3.5"):
        runtime.preflight(cfg)
    with pytest.raises(RuntimeError, match="Qwen3.5"):
        runtime.open_executor(embedded, cfg)


@pytest.mark.parametrize(
    "override",
    [
        {"precision": "fp8"},
        {"precision": "mxfp8"},
        {"drafter": True},
        {"split_vocab": True},
        {"compile_audio": "on"},
        {"audio_backend": "mlx"},
    ],
)
def test_worker_features_remain_explicit(embedded, override):
    assert not native.prefer_host(override)
    with pytest.raises(ValueError):
        runtime.resolve(dict(runtime="comfy", **override))


@pytest.mark.parametrize("name", ("vllm", "mlx", "nanovllm", "transformers", "cpp"))
def test_explicit_legacy_runtime_unchanged(embedded, name):
    assert not native.prefer_host({"runtime": name})


def test_no_process_or_global_import_side_effects(embedded, monkeypatch):
    received = []

    class Core:
        def __init__(self, args, publish):
            self.info = {}
            self.publish = publish
            self.shutting_down = Mock()

        def handle(self, op, data):
            received.append(data)
            self.publish({"kind": "demo", "data": data})
            data["ids"].append(3)
            return data

        def close(self):
            assert self.shutting_down.set.called

    monkeypatch.setattr(native, "import_module", lambda module: SimpleNamespace(ComfyExecutor=Core))
    monkeypatch.setattr(runtime.subprocess, "Popen", Mock(side_effect=AssertionError("subprocess")))
    cfg = runtime.resolve({"runtime": "comfy"})
    before = sys.path.copy(), os.environ.copy(), sys.stdout, sys.stderr
    worker = runtime.open_executor(embedded, cfg)
    packet = {"ids": [1, 2]}
    reply = worker.call("test", packet)
    assert reply == {"ids": [1, 2, 3]} and packet["ids"] == [1, 2]
    assert worker.events.get_nowait()["data"]["ids"] == [1, 2]
    received[0]["ids"].clear()
    assert reply["ids"] == [1, 2, 3]
    with pytest.raises(ValueError, match="benchmark"):
        worker.call("profile")
    worker.close()
    worker.close()
    assert worker.events.get_nowait()["kind"] == "exit" and worker.events.empty()
    assert (sys.path, os.environ, sys.stdout, sys.stderr) == before


def adapter():
    pytest.importorskip("torch")
    pytest.importorskip("loguru")
    from engine.acemusic import comfy_runtime

    return comfy_runtime


def test_host_device_respects_cpu_and_logical_cuda_indices(monkeypatch):
    module = adapter()
    torch = module.torch
    manager = SimpleNamespace(get_torch_device=lambda: torch.device("cuda:3"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert str(module.host_device({}, manager)) == "cuda:3"
    assert str(module.host_device({"gpu": 1}, manager)) == "cuda:1"
    assert str(module.host_device({"device": "cpu"}, manager)) == "cpu"
    with pytest.raises(ValueError, match="visible"):
        module.host_device({"gpu": 4}, manager)
    manager.get_torch_device = lambda: torch.device("cpu")
    with pytest.raises(ValueError, match="ComfyUI"):
        module.host_device({"device": "cuda"}, manager)


def test_dynamic_patcher_reactivation_and_scoped_release(monkeypatch):
    module = adapter()
    torch = module.torch
    device = torch.device("cuda:0")  # simulated only
    other = object()
    manager = SimpleNamespace(
        get_torch_device=lambda: device,
        current_loaded_models=[SimpleNamespace(model=other)],
        load_models_gpu=Mock(),
        unload_model_and_clones=Mock(),
        soft_empty_cache=Mock(),
    )
    fake = SimpleNamespace(
        model_management=manager,
        model_patcher=SimpleNamespace(CoreModelPatcher=Mock(return_value=Mock()), ModelPatcher=Mock()),
        ops=SimpleNamespace(manual_cast=SimpleNamespace(Linear=torch.nn.Linear)),
    )
    monkeypatch.setitem(sys.modules, "comfy", fake)
    for name, part in vars(fake).items():
        monkeypatch.setitem(sys.modules, "comfy." + name, part)
    resident = module.Residency(device, dict(low_vram=False))
    layer = torch.nn.Sequential(torch.nn.Linear(4, 5))
    weight = layer[0].weight
    resident.register("lm", layer)
    assert layer[0].weight is weight
    assert fake.model_patcher.CoreModelPatcher.call_count == 1
    assert fake.model_patcher.ModelPatcher.call_count == 0
    own = resident.models["lm"]
    resident.activate("lm")
    resident.activate("lm")
    assert manager.load_models_gpu.call_count == 2
    manager.current_loaded_models.append(SimpleNamespace(model=own))
    resident.close()
    manager.unload_model_and_clones.assert_called_once_with(own)
    manager.soft_empty_cache.assert_called_once()


@pytest.mark.parametrize("bits", [4, 8])
def test_grouped_integer_checkpoints(bits):
    torch = pytest.importorskip("torch")
    pytest.importorskip("loguru")
    from engine.acemusic.backend.pytorch.lm_transformers import unpack_checkpoint

    def pack(matrix):
        width = 32 // bits
        return (
            ((matrix.int() + 2 ** (bits - 1)).view(*matrix.shape[:-1], -1, width) << (torch.arange(width) * bits))
            .sum(-1)
            .int()
        )

    rows, cols = 16, 64
    values = torch.arange(rows * cols).view(rows, cols) % 2**bits - 2 ** (bits - 1)
    scale = torch.linspace(0.01, 0.25, rows * 2).view(rows, 2).bfloat16()
    state = {"a.weight_packed": pack(values), "a.weight_scale": scale, "a.weight_shape": torch.tensor([rows, cols])}
    zero = torch.zeros_like(scale)
    if bits == 4:
        zero = torch.arange(rows * 2).view(rows, 2) % 16 - 8
        state["a.weight_zero_point"] = pack(zero.T.contiguous()).T.contiguous()
    weights = dict(num_bits=bits, group_size=32, type="int", symmetric=bits == 8)
    quant = dict(format="pack-quantized", config_groups=dict(group_0=dict(weights=weights)))
    unpack_checkpoint(state, dict(quantization_config=quant), torch.bfloat16)
    expected = (values.reshape(rows, 2, 32) - zero.unsqueeze(-1)) * scale.unsqueeze(-1)
    assert set(state) == {"a.weight"}
    assert torch.equal(state["a.weight"], expected.reshape(rows, cols))


def test_host_score_tools_without_private_environment(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("music21")
    from amf import sheet, media

    abc = "X:1\nM:4/4\nL:1/4\nQ:1/4=90\nK:C\nCDEF|"
    monkeypatch.setattr(runtime.subprocess, "Popen", Mock(side_effect=AssertionError("subprocess")))
    monkeypatch.delenv("ACEMUSIC_ABC2MIDI", raising=False)
    monkeypatch.delenv("ACEMUSIC_ABC2XML", raising=False)
    image, guide, pages = sheet.preview(abc, "piano roll", 1)
    assert image.shape[-1] == 3 and pages == 1 and torch.isfinite(guide["waveform"]).all()
    assert media.convert_score(abc, "midi").startswith(b"MThd")
    assert b"<score-partwise" in media.convert_score(abc, "musicxml")
    with pytest.raises(ValueError):
        sheet.preview(abc, "piano roll", 0)


def test_transcription_stays_optional_and_no_host_numpy_upgrade():
    requires = (Path(__file__).parents[1] / "requirements.txt").read_text("utf-8")
    forbidden = ("torch", "transformers", "numpy", "py3langid", "vllm", "triton")
    assert not any(line.strip().lower().startswith(forbidden) for line in requires.splitlines())


def test_diagnostics_connected_to_active_loader_ignores_private_fingerprint(embedded):
    c = Controller(embedded / "user")
    try:
        cfg = runtime.resolve({"runtime": "comfy"})
        c.config = dict(cfg, fingerprint="internal")
        c.info["model_management"] = {"device": "cpu", "dynamic": False}
        (c.out / "engine.log").write_text("stale process error", encoding="utf-8")
        report = diagnostics(c, runtime=cfg)
        assert report["model_management"] == c.info["model_management"] and not report["log"]
        other = diagnostics(c, runtime=dict(cfg, loop_depth=1))
        assert other["model_management"] is None
    finally:
        c.store.close()


def test_older_manager_preserves_other_patchers():
    module = adapter()
    resident = module.Residency.__new__(module.Residency)
    own, other = object(), object()
    keep = SimpleNamespace(model=other)
    manager = SimpleNamespace(current_loaded_models=[keep, SimpleNamespace(model=own)], free_memory=Mock())
    resident.mm = manager
    resident.device = "cuda:1"
    resident.models = {"dit": own}
    resident.offload("dit")
    manager.free_memory.assert_called_once_with(1e30, "cuda:1", keep_loaded=[keep])
