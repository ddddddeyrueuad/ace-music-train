"""Check raw audio inputs without downloading community weights or using CUDA."""
import hashlib
import json
from pathlib import Path

import pytest

from engine.acemusic.finetune import data, recording_assets, recordings


def test_full_song_in_native_graph():
    path = Path(__file__).resolve().parents[1] / "examples/api/23-full-song-training.json"
    g = json.loads(path.read_text("utf-8"))
    assert g["1"]["class_type"] == "LoadAudio"
    assert g["2"]["class_type"] == "AMF_RecordingData"
    assert g["2"]["inputs"]["audio"] == ["1", 0] and not g["2"]["inputs"]["rights"]
    assert g["3"]["inputs"]["dataset"] == ["2", 0]
    assert g["5"]["inputs"]["seconds"] == 0 and g["5"]["inputs"]["split"] == "train"
    assert g["5"]["inputs"]["adapter"] == ["3", 0]
    assert [g[k]["inputs"]["audio"] for k in ("7", "8")] == [["5", 0], ["5", 1]]


def test_input_preserves_stereo_and_pads_only_tail():
    torch = pytest.importorskip("torch")
    t = torch.arange(48013) * 0.003
    x = torch.stack([t.sin(), t.cos()])
    waveform, count = recordings.audio48({"audio": dict(sample_rate=48000, waveform=x[None])})
    assert count == 48013 and waveform.shape == (2, 26 * 1920)
    assert torch.equal(waveform[:, :count], x)
    assert not waveform[:, count:].any()
    y, _ = recordings.audio48({"audio": dict(sample_rate=48000, waveform=x[:1][None])})
    assert torch.equal(y[0], y[1])


def test_too_short_batched_silent_and_invalid():
    torch = pytest.importorskip("torch")
    for x in (torch.ones(1, 1, 47999), torch.ones(2, 1, 48000), torch.zeros(1, 2, 48000),
              torch.full((1, 1, 48000), float("nan")), torch.randn(1, 3, 48000)):
        with pytest.raises(ValueError):
            recordings.audio48({"audio": dict(sample_rate=48000, waveform=x)})


def test_text_prefix_contains_no_music_or_score():
    prompt = []

    class Tokenizer:
        def encode(self, text, **options):
            prompt.append(text)
            return [12, 31]

    row = recordings.captioned(dict(caption="Waltz", lyrics="[Verse]\n月亮出来了"), [7, 3], 2, Tokenizer())
    assert "月亮出来了" in prompt[0] and "use_abc: false" in prompt[0]
    assert not row["abc"] and row["condition"]["vocal_language"] == "zh"
    assert row["target"] == [data.FIRST + 7, data.FIRST + 3]
    assert row["condition"]["duration_seconds"] == 0.08
    for caption in ["", " ", "melody <abc>", "x" * 4100]:
        with pytest.raises(ValueError):
            recordings.annotated(dict(caption=caption))


def test_encoder_hash_and_task_selection(tmp_path, monkeypatch):
    sha = hashlib.sha256(b"ace").hexdigest()
    monkeypatch.setattr(recording_assets, "COMPONENTS", {
        "weights": ("tokenizer", 3, sha), "spec": (recording_assets.SPECTRAL, 3, sha),
    })
    folder = tmp_path / "recording_encoder"
    folder.mkdir()
    assert recording_assets.missing(tmp_path, "music") == ["weights"]
    (folder / "weights").write_bytes(b"ace")
    assert not recording_assets.missing(tmp_path, "music")
    assert recording_assets.missing(tmp_path, "dit") == ["spec"]
    (folder / "weights").write_bytes(b"bad")
    assert recording_assets.missing(tmp_path, "music") == ["weights"]
    with pytest.raises(ValueError, match="existing"):
        recording_assets.install(tmp_path)
