"""Opt-in native ComfyUI smoke test with real BF16 weights and an original ABC exercise."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


def smoke(folder):
    import folder_paths
    import torch
    from amf import nodes
    from amf.controller import Controller
    from amf.training import home, module

    controller = Controller(folder)
    pair = dict(
        caption="A two-bar piano exercise in C",
        lyrics="",
        plan="bpm: 98\nkeyscale: C major",
        abc="X:1\nM:4/4\nL:1/4\nQ:1/4=98\nK:C\nC D F E | G A E2 |]",
    )
    try:
        shared = folder / "models" / "loras"
        with (
            patch.object(nodes, "manager", lambda cls: controller),
            patch.object(folder_paths, "models_dir", str(shared.parent)),
            patch.dict(folder_paths.folder_names_and_paths, loras=([str(shared)], {".safetensors"})),
            patch.dict(folder_paths.filename_list_cache, clear=True),
            torch.inference_mode(),
        ):
            dataset, summary = nodes.TrainingData.execute(
                task="abc",
                sessions="",
                rights="Original training test exercise",
                validation=0,
                seed=42,
                abc_pairs=json.dumps([pair]),
                models="auto",
            ).result
            print(summary, flush=True)
            adapter, report = nodes.TrainLoRA.execute(
                dataset=dataset,
                models="auto",
                device="auto",
                rank="8",
                train_steps=2,
                lr=0.0006,
                accumulation=1,
                optim="adamw",
                recompute=True,
                seed=42,
                execution=os.getenv("AMF_TRAIN_TEST_MODE", "worker"),
                lora_name="测试/ABC",
            ).result
            print(report, flush=True)
            stats = json.loads(report)
            assert stats["after"]["probe"] < stats["before"]["probe"] and stats["frozen"]
            assert controller.engine is None and not controller.busy_media
            cfg = nodes.LoadLoRA.execute(adapter=adapter, strength=1).result[0]
            assert cfg["runtime"] == "comfy" and cfg["precision"] == "bf16" and cfg["lora"]["id"] == adapter
            assert "lora" not in nodes.LoadLoRA.execute(adapter=adapter, strength=0).result[0]
            assert module("adapter").read(home(controller), adapter)[0]["sha256"] == cfg["lora"]["sha256"]
            filename = stats["lora_file"]
            assert filename == "ACE-Music/测试/ABC.safetensors"
            assert filename in nodes.LoadLoRA.INPUT_TYPES()["optional"]["lora_file"][1]["options"]
            from_file = nodes.LoadLoRA.execute(adapter="", strength=1, lora_file=filename).result[0]
            assert from_file["lora"]["sha256"] == cfg["lora"]["sha256"]
            (shared / filename).rename(shared / "renamed.safetensors")
            assert "renamed.safetensors" in nodes.DualLoRA.INPUT_TYPES()["required"]["music_lora"][1]["options"]
            from safetensors import safe_open

            engine, _ = controller.ready_with_config(from_file)
            lm = engine.executor.pipeline.memory.models["lm"].model.lm
            projection = lm.model.layers[-1].self_attn.q_proj.weight
            with safe_open(str(Path(cfg["models"]) / "lm/model.safetensors"), framework="pt") as f:
                original = f.get_tensor("model.language_model.layers.23.self_attn.q_proj.weight")
                assert not torch.equal(original, projection.cpu())
                _, matrices = module("adapter").read(home(controller), adapter)
                expected = module("adapter").fused(original, matrices, "self_attn.q_proj", 1)
                assert torch.equal(expected, projection.cpu())

            def inputs(number):
                path = next((Path(__file__).resolve().parents[1] / "examples/api").glob(f"{number}-*.json"))
                return json.loads(path.read_text("utf-8"))["1"]["inputs"]

            # Exercise the actual workflow bindings without re-sampling a long song on CPU.
            pair = torch.zeros(8, 2), torch.ones(8, 2), {"task": "music"}
            with patch.object(module("compare"), "paired", return_value=pair) as sampler:
                opts = dict(inputs(20), adapter=adapter)
                left, right, key, details = nodes.CompareLoRA.execute(**opts).result
                assert sampler.call_args.args[2] == adapter
                assert left["sample_rate"] == right["sample_rate"] == 48000
                assert "adapted" not in json.loads(details)
            notes = nodes.RateLoRA.execute(**dict(inputs(21), comparison=key)).result[0]
            assert json.loads(notes)["adapted"] in ("A", "B")
            with patch.object(module("merge"), "export", return_value="new-copy") as export:
                opts = dict(inputs(22), adapter=adapter, save_copy=True)
                assert nodes.MergeLoRA.execute(**opts).result[0] == "new-copy"
                assert export.call_args.args[3] == adapter
            print("Native training and loading passed", flush=True)
    finally:
        controller.release(force=True)
        controller.store.close()


if __name__ == "__main__":
    from comfy.cli_args import args

    args.cpu = os.getenv("AMF_TRAIN_TEST_DEVICE", "cpu") == "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
