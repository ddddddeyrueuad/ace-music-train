"""Use the real V3 classes in a CPU-only ComfyUI interpreter with a fixture executor."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".dev/comfy")]
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from comfy.cli_args import args

args.cpu = True
from amf import nodes
from amf.controller import Controller
from amf.runtime import Executor


def fixture(folder, config):
    path = ROOT / "tests/model_fixture.py"
    return Executor(
        folder,
        config,
        python=Path(os.environ["AMF_FIXTURE_PYTHON"]),
        prefix=("-c", f"import runpy; runpy.run_path({str(path)!r},run_name='__main__')"),
    )


with TemporaryDirectory() as base:
    root = Path(base)
    os.environ["AMF_MODELS"] = str(root)
    for name in ("lm", "dit", "decoder"):
        (root / name).mkdir()
        (root / name / "config.json").write_text('{"patch_size":1}')
    c = Controller(root, factory=fixture, check=lambda *_: "fixture")
    try:
        with patch.object(nodes, "manager", lambda _: c):
            result = nodes.Queue.execute(caption="hold", lyrics="", duration=6, seed=42, batch=1)
            sid = result.result[0][0]
            assert nodes.Control.execute(sid, "status").result[1] in ("queued", "running")
            nodes.Control.execute(sid, "pause")
            assert nodes.Control.execute(sid, "wait").result[1] == "paused"
            nodes.Control.execute(sid, "resume")
            assert nodes.Control.execute(sid, "wait").result[1] == "complete"
            audio = nodes.Read.execute(sid).result[0][0]
            assert audio["sample_rate"] == 48000 and audio["waveform"].shape[1] == 2
            print("AMF_Queue + AMF_Control + AMF_ReadSession OK")
            with patch.object(c.store, "get", side_effect=AssertionError("Second read may race a library edit")):
                selection = nodes.History.execute(sid, "complete", 1, "newest", "", "").result
                assert selection[0] == sid and selection[2] == "hold" and selection[5] == 42
                for index in (0, -1, 10001, True, 1.2):
                    try:
                        nodes.History.execute(sid, "complete", index, "newest", "", "")
                    except ValueError:
                        continue
                    raise AssertionError("Invalid linked index accepted")
                missing = nodes.History.execute(sid, "complete", 2, "newest", "", "").result
                assert all(isinstance(missing[i], nodes.ExecutionBlocker) for i in (0, 2, 3, 4, 5))
            print("Native history snapshot and linked index bounds OK")
            import torch

            # The node must pass float32 values to the worker without 16-bit quantization or clipping.
            for channels in (1, 2):
                samples = torch.tensor([1e-6, -1e-6, 1.02, -1.2, 0.0]).repeat(1, channels, 1)
                if channels == 2:
                    samples[0, 1] *= -1
                item = dict(sample_rate=48000, waveform=samples)
                ref = nodes.reference(c, "", item, "K:C\nC4|")
                assert nodes.reference(c, "", item, "K:C\nC4|")["session"] == ref["session"]
                raw = c.playback(ref["session"], 0, 5)
                expected = samples[0].expand(2, -1).T.contiguous().numpy().astype("<f4").tobytes()
                assert raw == expected
            print("Mono and stereo float32 AUDIO round trips OK")
            from amf.sheet import guide
            import numpy as np

            # Evaluate the fundamental and harmonic near the end of a long sustained note.
            signal = guide([[0, 61, 96, 0]], 61)["waveform"][0, 0, 59 * 48000 : 60 * 48000].numpy()
            phase = np.arange(59 * 48000, 60 * 48000) / 48000 * (2 * np.pi * 440 * 2 ** (27 / 12))
            assert np.corrcoef(signal, np.sin(phase) + 0.15 * np.sin(2 * phase))[0, 1] > 0.99999
            print("Long guide pitch and phase OK")
            for rate in [True, 48000.5, 0, float("nan")]:
                try:
                    nodes.reference(c, "", dict(audio, sample_rate=rate))
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid sample rate accepted")
            for img in [torch.zeros((1, 0, 3, 3)), torch.full((1, 3, 3, 3), float("nan"))]:
                try:
                    nodes.Artwork.execute(sid, img)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Invalid artwork accepted")
            with (
                patch.object(
                    nodes,
                    "reference",
                    return_value=dict(lyrics="inherited", abc="K:C\nC4|", session=sid, seconds=6),
                ),
                patch.object(nodes, "submit") as submit,
            ):
                nodes.Cover.execute(sid, "inherit if empty", "use source if zero", 0, "   ")
                assert submit.call_args.kwargs["lyrics"] == "inherited" and submit.call_args.kwargs["duration"] == 6
                nodes.Cover.execute(sid, "replace", "auto if zero", 0, "")
                assert submit.call_args.kwargs["lyrics"] == "" and submit.call_args.kwargs["duration"] == 0
            with patch.object(nodes, "reference", side_effect=AssertionError("Unexpected reference import")):
                for duration, bad in [(0, {"caption": " "}), (0, {"score": "K:C\nw: ABC|"}), (0.01, {})]:
                    try:
                        nodes.Cover.execute("", "inherit if empty", "use source if zero", duration, "", **bad)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Invalid cover accepted")
            print("Sample rates, artwork, cover preflight and lyric inheritance OK")
            j = c.store.get(sid)
            failure = dict(j, id="0" * 32, status="failed", error="cancelled member")
            emitted = nodes.emit(c, [failure, j])
            for slot in range(6):
                assert isinstance(emitted.result[slot][0], nodes.ExecutionBlocker)
            score = nodes.emit(c, [j, failure], audio=False)
            assert len(score.result) == 6 and all(
                isinstance(col[1], nodes.ExecutionBlocker) for col in score.result[:-1]
            )
            assert emitted.result[5][1] == sid and "cancelled member" in emitted.result[6][0]
            print("Failed batch member blocked before export OK")
            dest = root / "output" / "ACE-Music"
            with (
                patch("folder_paths.get_output_directory", return_value=str(dest.parent)),
                patch.object(nodes.secrets, "token_hex", return_value="collision"),
            ):
                dest.mkdir(parents=True)
                occupied = dest / f"test_{sid}_collision.json"
                occupied.write_bytes(b"previous")
                try:
                    nodes.Export.execute(sid, "wav", "test", True)
                except FileExistsError:
                    pass
                else:
                    raise AssertionError("An existing sidecar was overwritten")
                assert list(dest.iterdir()) == [occupied] and occupied.read_bytes() == b"previous"
                print("Native paired export rollback OK")
    finally:
        c.release(force=True)
        c.store.close()
