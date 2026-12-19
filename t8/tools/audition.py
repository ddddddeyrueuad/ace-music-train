"""Render a new-lyrics Music x DiT comparison using local LoRAs and fixed seeds."""

import argparse
import gc
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("home", "models", "spec", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fraction", type=float, default=1.0)
    opts = parser.parse_args()
    import numpy as np
    import torch
    import soundfile as sf
    from transformers import AutoTokenizer
    from engine.acemusic.finetune import adapter, recordings, trainer, compare, data
    from engine.acemusic.backend.pytorch.dit_noise import seeded_noise
    from engine.acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

    spec = json.loads(opts.spec.read_text("utf-8-sig"))
    folder = opts.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    dev = torch.device(opts.device)
    torch.set_num_threads(4)
    if dev.type == "cuda":
        if (
            torch.cuda.mem_get_info(dev)[0] < torch.cuda.get_device_properties(dev).total_memory * opts.fraction
            and opts.fraction < 1
        ):
            raise RuntimeError("Insufficient free GPU memory for the selected fraction")
        torch.cuda.set_per_process_memory_fraction(opts.fraction, dev)
    tok = AutoTokenizer.from_pretrained(opts.models / "lm", local_files_only=True, extra_special_tokens={})
    tracks = []
    for i, item in enumerate(spec["tracks"]):
        frames = round(float(item["seconds"]) * 25)
        if not 25 <= frames <= 15000:
            raise ValueError("Expected 1–600 seconds per recording")
        row = recordings.captioned(item, [], frames, tok)
        row["frames"] = frames
        tracks.append(row)
    seeds = spec["seeds"]
    acoustic_seed = spec.get("acoustic_seed", 1587)
    steps = spec.get("steps", 15)
    if (
        not tracks
        or not seeds
        or not all(type(x) is int and 0 <= x <= 0xFFFFFFFF for x in [*seeds, acoustic_seed])
        or not 1 <= steps <= 50
    ):
        raise ValueError("Check track list, seeds and steps")
    selected = {}
    for task in ("music", "dit"):
        pick = spec[task]
        info, weights = adapter.read(opts.home, pick["id"], pick.get("sha256"))
        if (
            info["task"] != task
            or info["base"] != adapter.base_hash(opts.models, task)
            or not 0 < float(pick["strength"]) <= 2
        ):
            raise ValueError("Adapter or strength incompatible with this run")
        pick["sha256"] = info["sha256"]
        selected[task] = (info, weights, float(pick["strength"]))
    stamp = dict(spec=spec, device=str(dev), prefixes=[r["prefix"] for r in tracks])
    config = folder / "inputs.json"
    if config.exists():
        if json.loads(config.read_text("utf8")) != stamp:
            raise ValueError("Output folder contains a different experiment")
    elif any(folder.iterdir()):
        raise ValueError("Use an empty output directory")
    else:
        data.json_write(config, stamp)

    def free():
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    versions = []
    with torch.inference_mode():
        info, weights, scale = selected["music"]
        lm = None
        for music in (0, 1):
            for i, row in enumerate(tracks):
                for seed in seeds:
                    key = f"track{i + 1}-{seed}-m{music}"
                    f = folder / (key + ".json")
                    if not f.exists():
                        if lm is None:
                            lm = trainer.language(opts.models, dev, info["depth"])
                            if music:
                                adapter.apply(lm.model, "music", weights, scale)
                        ids = compare.sample(lm, row, "music", seed, row["frames"], lambda: None)
                        data.json_write(f, dict(codes=ids))
                        print("codes", key, len(ids), flush=True)
                    versions.append((key, row, json.loads(f.read_text("utf8"))["codes"]))
            lm = None
            free()
        info, weights, scale = selected["dit"]
        dit = None
        for acoustic in (0, 1):
            for key, row, ids in versions:
                f = folder / (key + f"-d{acoustic}.npy")
                if f.exists():
                    continue
                if dit is None:
                    dit = trainer.acoustic(opts.models, dev)
                    if acoustic:
                        adapter.apply(dit.model, "dit", weights, scale)
                trainer.condition(dit, row["condition"])
                noise = seeded_noise(row["frames"], acoustic_seed)[: len(ids)]
                z, _ = dit.generate(
                    ids, row["condition"], torch.empty(0, 128), noise=noise, steps=steps, full_context=True
                )
                tmp = f.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.save(stream, z.cpu().float().numpy(), allow_pickle=False)
                tmp.replace(f)
                del z
                print("render", f.stem, flush=True)
            dit = None
            free()
        dec = AceMusicFlashAudioDecoder(opts.models / "decoder", "cpu")
        dec.device = dev
        dec.model.to(dev)
        if dev.type == "cuda":
            dec.model.half()
            dec.half = True
        checks = []
        for key, row, ids in versions:
            for acoustic in (0, 1):
                f = folder / (key + f"-d{acoustic}.npy")
                dest = f.with_suffix(".flac")
                if not dest.exists():
                    pcm = dec.decode(torch.from_numpy(np.load(f, allow_pickle=False))).cpu().float().numpy()
                    if pcm.shape != (len(ids) * 1920, 2) or not np.isfinite(pcm).all() or pcm.std() < 1e-6:
                        raise ValueError("Invalid audio " + key)
                    tmp = dest.with_suffix(".part")
                    sf.write(
                        tmp, pcm / max(1.0, float(abs(pcm).max()) * 1.03), 48000, format="FLAC", subtype="PCM_24"
                    )
                    tmp.replace(dest)
                real = sf.info(dest)
                if real.samplerate != 48000 or real.channels != 2 or real.frames != len(ids) * 1920:
                    raise ValueError("Corrupt render " + key)
                checks.append(dict(file=dest.name, seconds=real.duration, sha256=data.digest(dest.read_bytes())))
                print("audio", dest.name, real.duration, flush=True)
        data.json_write(folder / "outputs.json", checks)


if __name__ == "__main__":
    main()
