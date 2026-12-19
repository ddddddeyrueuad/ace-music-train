"""CPU-only regression tests for training boundaries, frozen weights and local exports."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from amf import training
from engine.acemusic.finetune import data


def state():
    return dict(
        stage="music",
        lm_complete=True,
        prefix=[1, 2],
        music_tokens=[0, 17, 32767],
        music_id_range=[data.FIRST, data.LAST],
        ids=[data.FIRST, data.FIRST + 17, data.LAST, data.STOPS[0]],
        condition={"caption": "test"},
        plan="p",
        abc="X:1\nK:D\nD|",
        abc_prompt_ids=[3, 4],
        abc_tokens=[6, 7],
    )


def archive(folder, *, changes=None, **options):
    sid, attempt = "a" * 32, "b" * 32
    folder.mkdir(exist_ok=True)
    name = f"compute-{attempt}.npz"
    job = dict(id=sid, checkpoint=name, samples=5760, status="complete")
    payload = dict(
        id=sid,
        version=1,
        attempt=attempt,
        committed=job["samples"],
        options=dict(caption="a", lyrics="", loop_depth=2, **options),
        state={**state(), **(changes or {})},
    )
    np.savez(folder / name, metadata=json.dumps(payload), latent=np.zeros((3, 128), dtype=np.float32))
    return folder, job


@pytest.mark.parametrize(
    "changes",
    [
        {"stage": "plan"},
        {"lm_complete": False},
        {"lm_complete": 1},
        {"prefix": []},
        {"prefix": [True]},
        {"music_tokens": [0, 0, 0]},
        {"music_id_range": [1, 32768]},
        {"music_tokens": [0, 17, 32768]},
        {"ids": state()["ids"] + [data.STOPS[1]]},
        {"ids": state()["ids"][:-1] + [100]},
    ],
)
def test_reject_incomplete_and_misaligned(changes):
    with pytest.raises(ValueError):
        data.aligned({**state(), **changes}, np.zeros((3, 128)))


@pytest.mark.parametrize(
    "latent", [np.zeros((3, 127)), np.zeros((4, 128)), np.full((3, 128), np.nan), np.zeros((3, 128), dtype=int)]
)
def test_reject_invalid_latent(latent):
    with pytest.raises(ValueError):
        data.aligned(state(), latent)


def test_preserve_real_stop_only():
    row = state()
    for token in (*data.STOPS, None):
        row["ids"] = row["ids"][:3] + ([] if token is None else [token])
        assert data.aligned(row, np.zeros((3, 128)))[2] == row["ids"]


def test_read_archive_and_snapshot(tmp_path):
    item = archive(tmp_path / "s")
    snapshot = data.prepare(tmp_path, "dit", [item, item], "original", 0.5)
    assert (snapshot["train"], snapshot["validation"], snapshot["duplicates"]) == (1, 0, 1)
    folder, manifest = data.dataset(tmp_path, snapshot["dataset"])
    assert manifest["rights"] == "original"
    row = manifest["rows"][0]
    assert row["plan"] == "p" and row["abc"] and data.latent(folder, row).shape == (3, 128)
    next(folder.glob("*.npy")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        data.latent(folder, row)


def test_abc_targets_exclude_given_or_branch(tmp_path):
    row, target = data.read_session(*archive(tmp_path), "abc")
    assert target is None and row["prefix"] == [3, 4] and row["target"] == [6, 7]
    with pytest.raises(ValueError, match="conditions"):
        data.read_session(*archive(tmp_path, score="K:D"), "abc")
    path, job = archive(tmp_path)
    with pytest.raises(ValueError, match="conditions"):
        data.read_session(path, dict(job, source="c" * 32), "abc")


def test_no_pickle_or_missing_consent(tmp_path):
    item = archive(tmp_path / "s")
    with pytest.raises(ValueError, match="authorization"):
        data.prepare(tmp_path, "music", [item], "   ")
    np.savez(item[0] / item[1]["checkpoint"], metadata=np.asarray([{}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        data.prepare(tmp_path, "music", [item], "original")
    assert not list((tmp_path / "datasets").iterdir())


def test_disjoint_song_families_even_through_discarded_rows():
    def song(name, n, **kw):
        return dict(id=name, caption=name, codes=[n], abc="", **{"lyrics": "", **kw})

    rows = [
        song("a", 1),
        song("b", 1, source="z"),
        song("c", 3, source="z"),
        song("d", 4, source="c", lyrics="last train"),
        song("e", 5, lyrics="last  train"),
        song("f", 6),
    ]
    kept = data.split(rows, 0.5, 0)
    assert len(kept) == 5
    assert len({r["group"] for r in kept[:-1]}) == 1
    assert kept[0]["split"] != kept[-1]["split"]


def test_ancestry_and_cycle():
    jobs = {"a": {"source": "b"}, "b": {"source": "c"}, "c": {}}
    assert list(training.sources("a, a", jobs.__getitem__, str)) == [("a", {"source": "c"})]
    jobs["c"]["source"] = "a"
    with pytest.raises(ValueError):
        list(training.sources("a", jobs.__getitem__, str))


@pytest.mark.parametrize("name", ["", "../", "/tmp/abc", "abc" + "c" * 32, "g" * 32])
def test_id_scope(tmp_path, name):
    with pytest.raises(ValueError):
        data.child(tmp_path, name)


def test_loss_only_on_shifted_targets():
    torch = pytest.importorskip("torch")
    from engine.acemusic.finetune.trainer import teacher, token_loss

    ids, targets = teacher([1, 2, 3], [4, 5], "cpu")
    assert ids.tolist() == [[1, 2, 3, 4]] and targets.tolist() == [4, 5]
    hidden = torch.randn(1, 4, 3, requires_grad=True)
    table = torch.randn(10, 3)
    model = SimpleNamespace(
        model=lambda **kwargs: SimpleNamespace(last_hidden_state=hidden), lm_head=SimpleNamespace(weight=table)
    )
    lm = SimpleNamespace(model=model, first=4, last=6, stops={2, 3}, text_limit=7, device="cpu")
    for task, target in [("abc", [4, 5]), ("music", [5, 2])]:
        hidden.grad = None
        loss = token_loss(lm, dict(prefix=[1, 2, 3], target=target), task)
        selected = table[:7] if task == "abc" else table[[4, 5, 6, 2, 3]]
        expected = torch.nn.functional.cross_entropy(
            hidden[0, 2:] @ selected.T, torch.tensor(target if task == "abc" else [1, 3])
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert not hidden.grad[0, :2].count_nonzero() and hidden.grad[0, 2:].count_nonzero()


def test_direction_and_padded_loss():
    torch = pytest.importorskip("torch")
    from engine.acemusic.finetune.trainer import flow_pair, flow_loss

    clean, noise = torch.randn(3, 128), torch.randn(3, 128)
    for t in (0.0, 0.4, 1.0):
        value, velocity = flow_pair(clean, noise, t)
        torch.testing.assert_close(value - t * velocity, clean)
        torch.testing.assert_close(value + (1 - t) * velocity, noise)

    def model(x, source, mask, codes, time, *texts):
        assert codes.tolist() == [1, 2, 3, 3] and mask.tolist() == [1, 1, 1, 0]
        assert torch.equal(x[-1], source[-1])
        return torch.cat(((x[:3] - clean) / time, torch.full((1, 128), 1e7)))

    dit = SimpleNamespace(model=model, device="cpu", silence=torch.ones(1, 128))
    assert flow_loss(dit, (torch.arange(1, 4), clean, []), 42, False) < 1e-8


def test_adapter_fit_readback_and_merge(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file
    from engine.acemusic.finetune import adapter, merge

    nn = torch.nn
    block = nn.Module()
    block.self_attn = nn.Module()
    block.mlp = nn.Module()
    for name in adapter.PROJECTIONS:
        parent, attr = name.split(".")
        setattr(getattr(block, parent), attr, nn.Linear(4, 3, bias=False))
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([block])
    base = {
        "model.language_model.layers.23." + k + ".weight": block.get_submodule(k).weight.detach().clone()
        for k in adapter.PROJECTIONS
    }
    path = tmp_path / "lm/model.safetensors"
    path.parent.mkdir()
    save_file(base, str(path))
    before = path.read_bytes()
    factors = adapter.attach(model, "music", 8, 42)
    opt = torch.optim.AdamW(factors.values(), lr=0.001)
    x = torch.randn(4, 4)
    sum(block.get_submodule(k)(x).square().mean() for k in adapter.PROJECTIONS).backward()
    opt.step()
    originals = {name: block.get_submodule(name) for name in adapter.PROJECTIONS}
    weights = {name: module.base.weight for name, module in originals.items()}
    with pytest.raises(InterruptedError):
        with adapter.deployment_weights(model, "music", factors):
            for name, weight in weights.items():
                fused = block.get_submodule(name)
                assert fused is originals[name].base
                assert torch.equal(fused.weight, adapter.fused(weight, factors, name, 1))
            raise InterruptedError
    for name, module in originals.items():
        assert block.get_submodule(name) is module
        assert module.base.weight is weights[name]
    info = dict(task="music", rank=8, depth=2, base=adapter.base_hash(tmp_path, "music"))
    key = adapter.save(tmp_path, factors, info)
    loaded, matrices = adapter.read(tmp_path, key)
    assert loaded["task"] == "music"
    with pytest.raises(ValueError):
        adapter.read(tmp_path, key, "wrong")
    for name in adapter.PROJECTIONS:
        base_layer = block.get_submodule(name).base
        assert not base_layer.weight.requires_grad
        assert adapter.fused(base_layer.weight, matrices, name, 0) is base_layer.weight
        merged = adapter.fused(base_layer.weight, matrices, name, 1)
        torch.testing.assert_close(x @ merged.T, block.get_submodule(name)(x))
    entries = [dict(name="lm/model.safetensors", size=len(before))]
    # Export only accepts matching BF16 source tensors.
    with pytest.raises(ValueError, match="BF16"):
        merge.export(tmp_path, tmp_path, tmp_path / "bad", key, 1, entries)
    assert not (tmp_path / "bad").exists()
    save_file({k: v.bfloat16() for k, v in base.items()}, str(path))
    before = path.read_bytes()
    key = adapter.save(tmp_path, factors, dict(info, base=adapter.base_hash(tmp_path, "music")))
    entries[0]["size"] = len(before)
    output = Path(merge.export(tmp_path, tmp_path, tmp_path / "good", key, 1, entries))
    assert path.read_bytes() == before
    restored = load_file(str(output / "lm/model.safetensors"))
    for k, v in restored.items():
        name = k.removeprefix("model.language_model.layers.23.").removesuffix(".weight")
        assert torch.equal(v, adapter.fused(base[k].bfloat16(), matrices, name, 1))
    with pytest.raises(FileExistsError):
        merge.export(tmp_path, tmp_path, output, key, 1, entries)


def test_review_saved_before_reveal(tmp_path):
    c = SimpleNamespace(out=tmp_path)
    folder = training.home(c) / "comparisons"
    folder.mkdir(parents=True)
    data.json_write(folder / ("a" * 32 + ".json"), dict(adapted="B"))
    notes = training.rate(c, "a" * 32, "tie", "same", "clear", "steady", "none")
    assert notes["adapted"] == "B"
    assert json.loads(next(folder.glob("*.rating.json")).read_text()) == notes


def test_interrupted_training_releases_reservation(tmp_path):
    from amf.controller import Controller

    controller = Controller(tmp_path, factory=lambda *_: pytest.fail("Unexpected inference engine"))
    try:

        def stop():
            assert controller.busy_media == 1
            raise InterruptedError

        with pytest.raises(InterruptedError):
            training.exclusive(controller, stop)
        assert controller.busy_media == 0
        assert training.exclusive(controller, lambda: 5) == 5
    finally:
        controller.store.close()


def test_blind_listening_same_gain_and_private_key(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from amf.controller import Controller

    controller = Controller(tmp_path)
    try:

        def paired(*args, **kwargs):
            return torch.ones(10, 2), torch.full((10, 2), 2.0), dict(task="dit")

        monkeypatch.setattr(training.module("compare"), "paired", paired)
        monkeypatch.setattr(training.secrets, "randbits", lambda _: 1)
        audios, report = training.compare(controller, "x", 1, "auto", 42, "cpu", "train", 0, 2, 5, lambda: None)
        assert "adapted" not in report and report["common_gain"] == 0.5
        a, b = [audio["waveform"] for audio in audios]
        assert a.shape == b.shape == (1, 2, 10) and float(a.max()) == 1 and float(b.max()) == 0.5
        answer = training.rate(controller, report["comparison"], "A", "", "", "", "")
        assert answer["adapted"] == "A"
    finally:
        controller.store.close()


def test_wrong_backend_cannot_silently_ignore_lora():
    from amf.runtime import resolve

    for runtime, precision in [("comfy", "int4"), ("transformers", "bf16")]:
        with pytest.raises(ValueError, match="LoRA"):
            resolve(dict(runtime=runtime, precision=precision, lora={"id": "a" * 32}), {"gpus": []})


def test_no_target_in_abc_condition():
    pair = dict(caption="Piano", plan="bpm: 90", abc="K:C\nE G A D|")
    with pytest.raises(ValueError, match="leaked"):
        data.abc_pair(dict(pair, plan=pair["abc"]), None)
    with pytest.raises(ValueError, match="requires"):
        data.abc_pair(dict(pair, plan=None), None)


def test_worker_failure_is_reported_and_cancellable(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from unittest.mock import Mock

    options = dict(home=str(tmp_path), models=str(tmp_path), dataset_id="../")
    with pytest.raises(RuntimeError, match="32-character ID"):
        training.isolated(options, lambda event: None, lambda: None)
    interrupted = Mock(side_effect=InterruptedError)
    with pytest.raises(InterruptedError):
        training.isolated(options, lambda event: None, interrupted)
    interrupted.assert_called_once()
