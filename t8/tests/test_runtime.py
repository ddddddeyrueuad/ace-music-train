"""Configuration and model diagnostics should agree with the worker actually used."""

import json
from unittest.mock import Mock

import pytest

from amf import assets
from amf.host import diagnostics
from amf.runtime import command, resolve
from test_controller import service as service
from test_edges import cold as cold


@pytest.fixture
def gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("AMF_MODELS", str(tmp_path))
    return {"gpus": [dict(index=0, vendor="nvidia", name="Test", total_bytes=24 << 30)]}


def test_budget_zero_means_auto(gpu):
    expected = resolve({}, hw=gpu)
    for zero in (0, 0.0, "0", "0.00"):
        cfg = resolve(dict(kv_mib=zero, gpu_share=zero, audio_gib=zero), hw=gpu)
        assert cfg == expected
        assert command(cfg) == command(expected)


def test_normalize_string_settings(gpu):
    inputs = dict(gpu="0", kv_mib="768", gpu_share="0.44", audio_gib="1.25", draft_text="2")
    cfg = resolve(inputs, hw=gpu)
    assert cfg == resolve(dict(gpu=0, kv_mib=768, gpu_share=0.44, audio_gib=1.25, draft_text=2), hw=gpu)
    args, env = command(cfg)
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.44"
    assert args[args.index("--kv-cache-memory-bytes") + 1] == str(768 << 20)
    assert env["ACEMUSIC_AUDIO_VRAM_GIB"] == "1.25"


@pytest.mark.parametrize(
    "field,value",
    [
        ("gpu_share", []),
        ("gpu_share", "inf"),
        ("audio_gib", {}),
        ("audio_gib", False),
        ("kv_mib", "5.2"),
        ("gpu", "-1"),
        ("gpu", 10**400),
        ("precision", []),
        ("gpu_share", 1.01),
    ],
)
def test_reject_bad_launch_values(gpu, field, value):
    with pytest.raises(ValueError):
        resolve({field: value}, hw=gpu)


def test_cpu_isolated_from_gpu(gpu, monkeypatch):
    with pytest.raises(ValueError, match="GPU 3"):
        resolve(dict(gpu=3), hw=gpu)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    cfg = resolve(dict(gpu=3, device="cpu"), hw=gpu)
    args, env = command(cfg)
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert args[args.index("--lm-device") + 1] == args[args.index("--audio-device") + 1] == "cpu"


def test_corrupt_model_is_not_selected(tmp_path, monkeypatch):
    roots = [tmp_path / "旧模型", tmp_path / "完整模型"]
    fields = {
        f"model.transformer.layers.{layer}.refiner_{k}": {
            "dtype": "F32" if k == "scale" else "BF16",
            "shape": [] if k == "scale" else [16, 2048],
        }
        for layer in range(18, 24)
        for k in ("key", "value", "scale")
    }
    header = json.dumps(fields).encode()
    weight = len(header).to_bytes(8, "little") + header
    records = {
        "config.json": b'{"model":"ace-music-v1-flash"}',
        "lm/config.json": b'{"example": 7}',
        "lm/model.safetensors": weight,
        "dit/weights.safetensors": weight,
        "decoder/config.json": b'{"example": 7}',
    }
    for root in roots:
        for name, data in records.items():
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
    monkeypatch.delenv("AMF_MODELS", raising=False)
    monkeypatch.setattr(assets, "model_roots", lambda: roots)
    monkeypatch.setattr(assets, "MANIFEST", [dict(name=n, size=len(data)) for n, data in records.items()])
    for name, original in records.items():
        assert assets.select_weights("auto", ["bf16"]) == (roots[0], "bf16")
        bad = roots[0] / name
        bad.write_bytes(b"?" * len(original))
        info = assets.inspect_models(roots[0], "bf16")
        assert not info["ready"] and name in info["invalid"][0]
        assert assets.select_weights("auto", ["bf16"]) == (roots[1], "bf16")
        assert assets.select_weights(str(roots[0]), ["bf16"]) == (roots[0], "bf16")
        assert bad.read_bytes() == b"?" * len(original)
        bad.write_bytes(original)


def test_discovery_does_not_read_weight_data(gpu, monkeypatch):
    monkeypatch.setattr(assets, "check_hash", Mock(side_effect=AssertionError("unexpected full hash")))
    root = assets.choose_root()
    (root / "lm").mkdir()
    (root / "lm/config.json").write_bytes(b"{}")
    monkeypatch.setattr(assets, "MANIFEST", [dict(name="lm/config.json", size=2)])
    assert assets.inspect_models(root, "bf16")["ready"]
    assert assets.select_weights("auto", ["bf16"]) == (root, "bf16")


def test_diagnostics_never_wakes_model(cold, gpu):
    cfg = dict(device="cpu", runtime="transformers", precision="bf16")
    data = diagnostics(cold, runtime=cfg)
    assert data["config_source"] == "node" and data["config"]["precision"] == "bf16"
    assert cold.engine is None and data["readiness"] == "cold" and not data["model"]["ready"]
    assert diagnostics(cold)["config_source"] == "settings"


def test_release_drops_warmup_snapshot(service):
    verify = Mock(return_value="fixture")
    service.check = verify
    options = dict(runtime="transformers", device="cpu")
    engine = service.ready(options, verify=True)
    assert verify.call_count == 1 and verify.call_args.args[1] is True
    assert service.startup["models_root"]
    live = diagnostics(service)
    assert live["config_source"] == "active" and live["readiness"] == "ready"
    other = diagnostics(service, runtime=dict(options, loop_depth=3))
    assert other["config"]["loop_depth"] == 3 and service.engine is engine
    assert service.config["loop_depth"] == 2
    service.release()
    assert service.startup == {} and service.engine is None
    assert service.snapshot()["readiness"] == "cold"
