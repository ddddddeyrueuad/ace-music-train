"""CPU reference checks for the same grouped codes used by the real host smoke test."""

import hashlib
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine.acemusic.cover import host_transcription as sheet


@pytest.mark.parametrize("bits", (4, 8))
@pytest.mark.parametrize("tiled", (True, False))
def test_host_keeps_grouped_weights_and_matches_reference(monkeypatch, bits, tiled):
    torch = pytest.importorskip("torch")
    pytest.importorskip("loguru")
    from engine.acemusic.backend.pytorch import lm_transformers as lm, packed

    device = torch.device("cpu")
    if tiled:
        monkeypatch.setattr(packed, "_kernels", lambda device: None)
    elif not packed._kernels(device):
        pytest.skip("This CPU PyTorch build lacks packed GEMM")
    n, k = 160, 256
    rng = torch.Generator().manual_seed(18)
    codes = torch.randint(256, (n, k * bits // 8), dtype=torch.uint8, generator=rng).view(torch.int32)
    scale = (torch.rand(n, k // 32, generator=rng) * 0.025).bfloat16()
    weights = {"a.weight_packed": codes, "a.weight_scale": scale, "a.weight_shape": torch.tensor([n, k])}
    if bits == 4:
        weights["a.weight_zero_point"] = torch.randint(
            -(2**31), 2**31, (n // 8, k // 32), dtype=torch.int32, generator=rng
        )
    spec = dict(num_bits=bits, type="int", group_size=32, symmetric=bits == 8)
    config = dict(quantization_config=dict(format="pack-quantized", config_groups={"group_0": dict(weights=spec)}))
    expanded = weights.copy()
    lm.unpack_checkpoint(expanded, config, torch.bfloat16)
    layers = {}
    original = lm._unpack

    def no_matrix_unpack(words, width):
        assert words.numel() < codes.numel()  # zero points only
        return original(words, width)

    monkeypatch.setattr(lm, "_unpack", no_matrix_unpack)
    lm.unpack_checkpoint(weights, config, torch.bfloat16, keep_projection=lambda key, *args: layers.update(
        {key: packed.PackedLinear(*args, device)}
    ))
    assert not weights
    layer = layers["a.weight"]
    assert layer.weight.nbytes == codes.nbytes and not layer.weight.is_floating_point()
    assert layer.weight.nbytes + layer.groups.nbytes < expanded["a.weight"].nbytes
    assert layer.kernel == ("tiled" if tiled else "int4pack" if bits == 4 else "int4pack_x2")
    for size in (1, 7):
        x = torch.randn((2, size, k), generator=rng).bfloat16()
        y = layer(x)
        reference = x.float() @ expanded["a.weight"].float().T
        assert y.dtype == x.dtype and y.shape == (2, size, n)
        assert (y.float() - reference).norm() / reference.norm() < 0.01


def test_cast_released_even_if_kernel_fails(monkeypatch):
    torch = pytest.importorskip("torch")
    from engine.acemusic.backend.pytorch.packed import PackedLinear

    ops = SimpleNamespace(cast_bias_weight=Mock(), uncast_bias_weight=Mock(), run_every_op=Mock())
    w = torch.ones((16, 16), dtype=torch.int32)
    layer = PackedLinear(w, 8, torch.ones((16, 2)).bfloat16(), None, torch.device("cpu"), ops)
    ops.cast_bias_weight.return_value = (layer.weight, None, 123)
    monkeypatch.setattr(layer, "_project", Mock(side_effect=RuntimeError("kernel failed")))
    with pytest.raises(RuntimeError, match="kernel failed"):
        layer(torch.zeros((1, 64), dtype=torch.bfloat16))
    assert ops.cast_bias_weight.call_args.kwargs["dtype"] == layer.weight.dtype
    ops.uncast_bias_weight.assert_called_once_with(layer, layer.weight, None, 123)
    ops.run_every_op.assert_called_once()


def test_pack_operator_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    from engine.acemusic.backend.pytorch.packed import _kernels

    monkeypatch.setattr(torch, "_weight_int4pack_mm_for_cpu", Mock(side_effect=RuntimeError("not implemented")),
                        raising=False)
    assert _kernels.__wrapped__(torch.device("cpu")) is None


@pytest.fixture
def transcription(tmp_path, monkeypatch):
    name = "SheetSage2/modeling_sheetsage2.py"
    (tmp_path / "SheetSage2").mkdir()
    (tmp_path / name).write_bytes(b"test")
    monkeypatch.setattr(sheet, "FILES", {name: hashlib.sha256(b"test").hexdigest()})
    monkeypatch.setattr(sheet, "find_spec", lambda name: True)
    monkeypatch.setenv("AMF_TRANSCRIPTION", "auto")
    python = tmp_path / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    return tmp_path


def test_transcription_uses_host_first(transcription, monkeypatch):
    result = sheet.choose(transcription, probe=False)
    assert result["ready"] and result["in_process"] and result["device"] == "cpu"
    monkeypatch.setenv("AMF_TRANSCRIPTION", "isolated")
    assert sheet.choose(transcription) is None
    monkeypatch.setenv("AMF_TRANSCRIPTION", "typo")
    with pytest.raises(ValueError, match="AMF_TRANSCRIPTION"):
        sheet.choose(transcription)


def test_missing_host_dependencies_and_explicit_mode(transcription, monkeypatch):
    monkeypatch.setattr(sheet, "find_spec", lambda name: None if name == "pretty_midi" else True)
    assert sheet.choose(transcription) is None
    monkeypatch.setenv("AMF_TRANSCRIPTION", "host")
    result = sheet.choose(transcription)
    assert not result["ready"] and "pretty_midi" in result["error"]


def test_modified_transcription_code_never_executed(transcription, monkeypatch):
    (transcription / next(iter(sheet.FILES))).write_bytes(b"modified")
    monkeypatch.setattr(sheet, "find_spec", Mock(side_effect=AssertionError("loading dependencies")))
    result = sheet.choose(transcription)
    assert not result["ready"] and "Unexpected" in result["error"]
