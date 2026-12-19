"""Opt-in real node smoke test. Run with ComfyUI's Python, local ACE weights and host dependencies."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def check_paging(residency):
    import torch
    from engine.acemusic.backend.pytorch.packed import PackedLinear

    manager = residency.models["lm"]
    assert manager.is_dynamic()
    residency.activate("lm")
    device = residency.device
    vbar = manager.model.dynamic_vbars[device]
    model = manager.model.lm
    projections = [p for p in model.modules() if isinstance(p, PackedLinear)]
    assert len(projections) == 186 and all(hasattr(p, "_v") for p in projections)
    tokens = torch.tensor([[11, 23, 42, 100]], device=device)

    @torch.inference_mode()
    def evaluate():
        logits = model(input_ids=tokens, use_cache=False).logits.float().cpu()
        torch.cuda.synchronize(device)
        assert logits.isfinite().all() and logits.abs().max() > 0
        return logits

    def signatures():
        return [tuple(p._v_signature or ()) for p in projections]

    reference = evaluate()
    before = vbar.loaded_size()
    old = signatures()
    freed = vbar.free_memory(before)
    evicted = vbar.loaded_size()
    assert before > evicted and freed > 0
    vbar.prioritize()
    result = evaluate()
    changed = sum(left != right for left, right in zip(old, signatures()))
    print("VBAR bytes", before, evicted, vbar.loaded_size(), "new signatures", changed,
          "max difference", float((reference - result).abs().max()), flush=True)
    assert vbar.loaded_size() > evicted and changed > 0
    torch.testing.assert_close(reference, result)
    residency.offload("lm")
    assert vbar.loaded_size() == 0
    residency.activate("lm")
    torch.testing.assert_close(reference, evaluate())
    residency.offload("lm")


def smoke(folder, precision, dynamic, cover):
    import torch
    import comfy.model_management as mm
    from amf import nodes
    from amf.controller import Controller
    from amf.host import diagnostics

    graph = json.loads((ROOT / "examples/api/12-staged-low-memory.json").read_text("utf-8"))
    graph["1"]["inputs"].update(precision=precision, load="load now")
    controller = Controller(folder)
    try:
        with patch.object(nodes, "manager", lambda cls: controller), patch.object(
            subprocess, "Popen", side_effect=AssertionError("Unexpected worker process")
        ):
            if cover:
                import soundfile

                recording, rate = soundfile.read(ROOT / "samples/bossa-cover.flac", dtype="float32", always_2d=True)
                source = dict(sample_rate=rate, waveform=torch.from_numpy(recording.T).unsqueeze(0))
                check = controller.sheet_status()
                assert check["ready"] and check["in_process"], check
                paths = sys.path.copy()
                score, seconds, _, sid, details = nodes.Transcribe.execute(session="", audio=source).result
                assert sys.path == paths and seconds == 8 and "K:" in score and "sheetsage2" in details
                assert controller.score(sid)["abc"] == score
                print("SheetSage2", seconds, "seconds, ABC length", len(score), flush=True)
            config = nodes.Load.execute(**graph["1"]["inputs"]).result[0]
            diag = diagnostics(controller, runtime=config)
            stats = diag["model_management"]
            print("model_management", stats, flush=True)
            assert diag["in_process"] and stats["dynamic"] == dynamic
            assert stats["packed_projections"] == 186 and stats["packed_bytes"] < 2 * 1024**3
            assert stats["packed_kernels"] == ["int4pack" if precision == "int4" else "int4pack_x2"]
            if dynamic:
                check_paging(controller.engine.executor.pipeline.memory)
            inputs = dict(graph["2"]["inputs"], runtime=config, duration=0.48, sampling={"steps": 1})
            if cover:
                inputs.pop("write_score")
                result = nodes.Cover.execute(session=sid, lyrics_mode="replace", length="use source if zero", **inputs)
            else:
                result = nodes.Generate.execute(**inputs)
            audio = result.result[0][0]
            wave = audio["waveform"]
            print(precision, "wave", wave.shape, audio["sample_rate"], float(wave.abs().max()), flush=True)
            assert audio["sample_rate"] == 48000 and wave.shape == (1, 2, 23040)
            assert wave.isfinite().all() and wave.abs().max() > 0
            assert not mm.current_loaded_models
            nodes.Release.execute()
            assert not mm.current_loaded_models
            print(precision, "release OK", flush=True)
    finally:
        controller.release(force=True)
        controller.store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True, help="ComfyUI source directory")
    parser.add_argument("--dynamic", action="store_true", help="Exercise actual NVIDIA VBAR eviction and reload")
    parser.add_argument("--cover", action="store_true", help="Run SheetSage2 and cover on the first precision")
    parser.add_argument("--precision", nargs="+", choices=["int4", "int8"], default=["int4", "int8"])
    args = parser.parse_args()
    sys.path[:0] = [str(args.comfy.resolve()), str(ROOT)]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["AMF_TRANSCRIPTION"] = "host"
    if args.dynamic:
        import comfy_aimdo.control as aimdo
        assert aimdo.init(nvml_pressure=True)
    from comfy.cli_args import args as cli
    cli.cpu = not args.dynamic
    import comfy.model_management as mm

    if args.dynamic:
        import comfy.memory_management
        import comfy.model_patcher as mp
        assert aimdo.init_devices([(mm.get_torch_device().index, 3072 << 20)])
        mp.CoreModelPatcher = mp.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True
    for index, precision in enumerate(args.precision):
        with tempfile.TemporaryDirectory() as tmp:
            smoke(Path(tmp), precision, args.dynamic, args.cover and index == 0)
        gc.collect()
        mm.soft_empty_cache()


if __name__ == "__main__":
    main()
