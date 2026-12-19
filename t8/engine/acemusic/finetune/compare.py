"""Paired inference with common sampling seeds and common DiT noise."""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from . import adapter
from .data import dataset, digest
from .trainer import acoustic, condition, language


def sample(lm, row, task, seed, limit, check):
    state = dict(stage=task, prefix=row["prefix"], ids=[], music_tokens=[])

    class Cancel:
        @staticmethod
        def exists():
            check()
            return False

    lm.sample(state, seed=seed, limit=limit, cancel=Cancel(), emit=lambda *args, **kwargs: None)
    if task == "abc":
        return lm.decode(state["ids"]).split("</abc>")[0].strip()
    if not state["music_tokens"]:
        raise ValueError("No music tokens. Try another seed.")
    return state["music_tokens"]


def free(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.inference_mode()
def paired(
    home,
    models,
    identifier,
    strength,
    seed,
    device,
    *,
    split="validation",
    index=0,
    seconds=12,
    steps=15,
    check=lambda: None,
    execute=lambda run: run(),
):
    """Return baseline, adapted result and provenance. Randomization happens at the listening node."""
    device = torch.device(device)
    if (
        any(type(v) is not int for v in (seconds, steps, seed, index))
        or not 0 <= seconds <= 600
        or not 1 <= steps <= 50
        or not 0 <= seed <= 0xFFFFFFFF
        or split not in ("train", "validation")
    ):
        raise ValueError("Invalid comparison settings")
    adapter.validate_strength(strength)
    check()
    info, matrices = adapter.read(home, identifier)
    task = info["task"]
    if not info.get("dataset"):
        raise ValueError("此 LoRA 缺少训练数据集 ID。请在原曲库使用训练输出的适配器 ID 进行盲听。")
    try:
        _, data = dataset(home, info["dataset"])
    except FileNotFoundError as exc:
        raise ValueError("当前曲库缺少此 LoRA 的训练数据集。请切换到原曲库盲听，或用加载节点生成新歌。") from exc
    if data["task"] != task:
        raise ValueError("LoRA and dataset training tasks do not match")
    if data["depth"] != info["depth"]:
        raise ValueError("LoRA and dataset loop depths do not match")
    selected = [r for r in data["rows"] if r["split"] == split]
    if not 0 <= index < len(selected):
        raise ValueError(f"{split} has {len(selected)} songs. Choose train to audition a single-song experiment.")
    row = selected[index]
    report = dict(
        task=task,
        adapter=identifier,
        split=split,
        song=row["id"],
        seed=seed,
        strength=strength,
        seconds=seconds,
        steps=steps,
        index=index,
    )
    frames = len(row.get("codes", []))
    limit = min(seconds * 25, frames) if seconds else frames
    if task != "abc":
        if not 1 <= limit <= 15000:
            raise ValueError("Invalid full-song comparison length")
        report.update(requested_seconds=seconds, seconds=limit / 25, full_song=limit == frames)
        if row.get("encoder") == "recording_v1":
            report["encoder"] = "recording_v1"
    check()
    if adapter.base_hash(models, task) != info["base"]:
        raise ValueError("Adapter and base model do not match")
    check()
    # Only reserve model memory once the comparison is known to be runnable.
    return execute(lambda: _render(models, device, info, matrices, row, limit, report, check))


def _render(models, device, info, matrices, row, limit, report, check):
    from ..backend.pytorch.dit_noise import seeded_noise

    task, seed, strength, steps = report["task"], report["seed"], report["strength"], report["steps"]
    if task != "dit":
        lm = language(models, device, info["depth"])
        if task == "abc":
            limit = min(max(len(row["target"]) * 2, 256), 4096)
        original = sample(lm, row, task, seed, limit, check)
        adapter.apply(lm.model, task, matrices, strength)
        adapted = sample(lm, row, task, seed, limit, check)
        report["same_tokens"] = original == adapted
        del lm
        free(device)
        if task == "abc":
            return original, adapted, report
        codes = [original, adapted]
    else:
        codes = [row["codes"][:limit]] * 2
        report["same_tokens"] = True
    check()
    dit = acoustic(models, device)
    condition(dit, row["condition"])
    noise = seeded_noise(limit, seed)
    report["noise"] = digest(noise.numpy().tobytes())
    latents = []
    for i, tokens in enumerate(codes):
        check()
        if i and task == "dit":
            adapter.apply(dit.model, task, matrices, strength)
        value, _ = dit.generate(
            tokens,
            row["condition"],
            torch.empty(0, 128),
            noise=noise[: len(tokens)],
            full_context=True,
            steps=steps,
        )
        latents.append(value.cpu())
    del value, dit
    free(device)
    from ..backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

    decoder = AceMusicFlashAudioDecoder(Path(models) / "decoder", "cpu")
    decoder.device = device
    decoder.model.to(device)
    if device.type == "cuda":
        decoder.model.half()
        decoder.half = True
    outputs = []
    for latent in latents:
        check()
        pcm = decoder.decode(latent).cpu()
        if not torch.isfinite(pcm).all():
            raise ValueError("Non-finite audio")
        outputs.append(pcm)
    report["output_seconds"] = [len(pcm) / 48000 for pcm in outputs]
    report["identical_audio"] = torch.equal(*outputs)
    return *outputs, report
