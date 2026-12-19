"""Opt-in GPU verification using two original synthesized and scored recordings."""

import argparse
import gc
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def smoke(models, home):
    import numpy as np
    import torch
    from engine.acemusic.finetune import trainer, data, adapter, recordings, compare

    torch.set_num_threads(4)
    dev = torch.device("cuda:0")
    if torch.cuda.mem_get_info()[0] < 6.1 * 1024**3:
        raise RuntimeError("Insufficient free VRAM for this test")
    torch.cuda.set_per_process_memory_fraction(0.24)
    t = np.arange(24000) / 48000
    clips = []
    for key, notes, pitches in [("one", "C E D A", [60, 64, 62, 69]), ("two", "F D G E", [65, 62, 67, 64])]:
        wave = np.concatenate(
            [0.3 * np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t) * np.hanning(24000) for n in pitches]
        )
        clips.append(
            dict(
                song=key,
                audio=dict(waveform=torch.from_numpy(wave)[None, None], sample_rate=48000),
                caption="Soft bell melody " + key,
                lyrics="",
                bpm=120,
                keyscale="C major",
                abc=f"X:1\nM:4/4\nL:1/4\nQ:1/4=120\nK:C\n{notes}|]",
            )
        )
    home.mkdir(exist_ok=True, parents=True)
    for task, layers in [("music", 8), ("dit", 4)]:

        def progress(event):
            print(task, event["stage"], event.get("step", ""), flush=True)

        ds = recordings.prepare(home, models, task, clips, "Original synthesized test tones", 0.5, 42, dev)
        assert ds["train"] == ds["validation"] == 1 and ds["scored"] == 2
        print(ds, flush=True)
        report = trainer.train(
            home,
            models,
            ds["dataset"],
            device=dev,
            rank=64,
            layers=layers,
            steps=12,
            save_every=4,
            patience=2,
            min_delta=10,
            lr=0.00025,
            optim="adamw",
            progress=progress,
        )
        assert report["stopped_early"] and report["completed_steps"] == 8
        assert report["frozen"] and len(report["checkpoints"]) == 2
        for item in report["checkpoints"]:
            info, vals = adapter.read(home, item["adapter"], item["sha256"])
            assert info["layers"] == layers and info["rank"] == 64 and info["selected_step"] == item["step"]
            print(task, info["selected_step"], len(vals), item["validation"], report["peak_mib"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        a, b, details = compare.paired(home, models, item["adapter"], 1, 702, dev, seconds=0, steps=3)
        print(details, flush=True)
        assert torch.isfinite(a).all() and torch.isfinite(b).all() and not details["identical_audio"]
        data.json_write(home / (task + "-ab.json"), details)
        print(task, "reloaded audio", a.shape, b.shape, flush=True)
        del a, b
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("home", type=Path)
    opts = p.parse_args()
    smoke(opts.models.resolve(), opts.home.resolve())
