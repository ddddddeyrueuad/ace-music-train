"""Checks for score-conditioned recordings, real checkpoint files and mixed attention blocks."""

from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from engine.acemusic.finetune import data, recordings

ABC = "X:1\nM:4/4\nL:1/4\nQ:1/4=90\nK:C\nCDEF|"


class Tok:
    def encode(self, text, **kwargs):
        self.text = text
        return [2, 3]


def test_scored_prompt_keeps_target_and_tempo():
    t = Tok()
    r = recordings.captioned(dict(caption="song", lyrics="测试", abc=ABC, keyscale="C minor"), [1, 9], 50, t)
    assert "use_abc: true" in t.text and t.text.endswith("<abc>\n" + ABC + "\n</abc>\n\n")
    assert r["abc"] == ABC and r["condition"]["bpm"] == 90 and r["condition"]["timesignature"] == "4"
    assert r["condition"]["keyscale"] == "C minor" and r["target"] == [data.FIRST + 1, data.FIRST + 9]
    assert "language: zh" in t.text
    assert recordings.score_fields(dict(abc=ABC.replace("K:C", "K:F#m"))) == (
        ABC.replace("K:C", "K:F#m"),
        90,
        4,
        "F# minor",
    )


@pytest.mark.parametrize(
    "fields",
    [
        dict(abc=ABC + "<|endoftext|>"),
        dict(abc=ABC + "</think>"),
        dict(abc="x"),
        dict(abc=ABC.replace("CDEF", "z4")),
        dict(abc=ABC, bpm=-3),
        dict(timesignature=True),
        dict(abc=ABC, keyscale="C\nbad"),
        dict(abc=ABC.replace("Q:1/4=90", "")),
    ],
)
def test_bad_score_early(fields):
    with pytest.raises(ValueError):
        recordings.score_fields(fields)


def tiny(torch, task, n=8):
    from engine.acemusic.finetune import adapter

    nn = torch.nn
    model = nn.Module()
    trunk = nn.Module()
    setattr(model, "transformer" if task == "dit" else "model", trunk)
    trunk.layers = nn.ModuleList([nn.Module() for _ in range(n)])
    for idx, name, key in adapter.targets(n):
        parent, attr = name.split(".")
        block = trunk.layers[idx - 24]
        if not hasattr(block, parent):
            setattr(block, parent, nn.Module())
        setattr(getattr(block, parent), attr, nn.Linear(5, 3, bias=False, dtype=torch.bfloat16))
    return model


@pytest.mark.parametrize("task,n", [("music", 4), ("dit", 8), ("abc", 8)])
def test_mixed_blocks_train_reload_and_export(tmp_path, task, n):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from engine.acemusic.finetune import adapter, merge

    model = tiny(torch, task)
    base = "model.transformer" if task == "dit" else "model.language_model"
    table = {
        f"{base}.layers.{i}.{name}.weight": getattr(parent, attr).weight.detach().clone()
        for (i, name, _), (parent, attr, _) in zip(adapter.targets(n), adapter.modules(model, task, n))
    }
    path = tmp_path / adapter.weights(task)
    path.parent.mkdir()
    save_file(table, str(path))
    params = adapter.attach(model, task, 64, 1, n)
    assert adapter.count(params) == n
    with torch.no_grad():
        for k, v in params.items():
            if k.endswith(".b"):
                v.fill_(0.035)
    with pytest.raises(InterruptedError):
        with adapter.deployment_weights(model, task, params):
            assert all(isinstance(getattr(p, a), torch.nn.Linear) for p, a, k in adapter.modules(model, task, n))
            raise InterruptedError()
    assert all(isinstance(getattr(p, a), adapter.LowRank) for p, a, k in adapter.modules(model, task, n))
    home = tmp_path / "training"
    uid = adapter.save(home, params, dict(task=task, rank=64, depth=2, base=adapter.base_hash(tmp_path, task)))
    info, mats = adapter.read(home, uid)
    assert info["format"] == 2 and info["layers"] == n
    clean = tiny(torch, task)
    for (p, a, k), x in zip(adapter.modules(clean, task, n), table.values()):
        getattr(p, a).weight.data.copy_(x)
    record = dict(task=task, id=uid, sha256=info["sha256"], strength=0.8)
    other = dict(task="music" if task == "dit" else "dit", id="bad")
    args = SimpleNamespace(out=tmp_path, models=tmp_path, config=dict(lora=other, lora_aux=record, loop_depth=2))
    adapter.apply_runtime(args, clean, "dit" if task == "dit" else "lm")
    merge.patch(path, task, mats, 0.8)
    merged = load_file(str(path))
    for (p, a, k), key in zip(adapter.modules(clean, task, n), table):
        assert torch.equal(getattr(p, a).weight, merged[key]) and not torch.equal(merged[key], table[key])
    mats.pop(next(iter(mats)))
    with pytest.raises(ValueError):
        adapter.count(mats)


def test_baseline_and_early_stopping(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from engine.acemusic.finetune import adapter, trainer
    from amf import training

    root = training.home(SimpleNamespace(out=tmp_path))
    uid = "a" * 32
    ds = root / "datasets" / uid
    ds.mkdir(parents=True)
    sets = [dict(group=i, split=name) for i, name in enumerate(["train", "validation"])]
    data.json_write(
        ds / "manifest.json", dict(dataset=uid, model=data.MODEL, rights="test", task="music", rows=sets, depth=2)
    )
    monkeypatch.setattr(adapter, "base_hash", lambda *a: "base")
    monkeypatch.setattr(trainer, "language", lambda *a: SimpleNamespace(model=tiny(torch, "music")))

    def fake(lm, row, task, recompute):
        if torch.is_grad_enabled():
            return sum(p.float().sum() for p in lm.model.parameters() if p.requires_grad)
        return torch.tensor(2.0)

    monkeypatch.setattr(trainer, "token_loss", fake)
    result = trainer.train(root, tmp_path, uid, steps=9, save_every=2, patience=2, rank=64, layers=4, optim="adamw")
    assert result["selection"] == "baseline" and result["selected_step"] == 0 and result["stopped_early"]
    assert len(result["trace"]) == result["completed_steps"] == 4
    assert [e["step"] for e in result["checkpoints"]] == [2, 4]
    report = json.dumps(result)
    for step in (-1, 2, 4):
        key, c = training.checkpoint(SimpleNamespace(out=tmp_path), report, step)
        assert key == c["adapter"] and c["step"] == max(step, 0)
        assert (root / "adapters" / (key + ".json")).is_file()
    assert (
        training.checkpoint(SimpleNamespace(out=tmp_path), result["adapter"], 2)[0]
        == result["checkpoints"][0]["adapter"]
    )
    with pytest.raises(ValueError):
        training.checkpoint(SimpleNamespace(out=tmp_path), report, 1)
    matrix = adapter.read(root, result["adapter"])[1]
    assert not any(v.count_nonzero() for k, v in matrix.items() if k.endswith(".b"))


def test_workflows_score_and_mix():
    root = Path(__file__).resolve().parents[1] / "examples/api"
    a = json.loads(next(root.glob("24-*.json")).read_text(encoding="utf8"))
    b = json.loads(next(root.glob("25-*.json")).read_text(encoding="utf8"))
    assert a["4"]["inputs"]["previous"] == ["3", 0] and a["5"]["inputs"]["layers"] == "4"
    assert b["2"]["inputs"]["runtime"] == ["1", 0] and b["3"]["inputs"]["runtime"] == ["2", 0]
