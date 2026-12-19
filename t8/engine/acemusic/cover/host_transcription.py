"""Optional offline SheetSage2 for the host interpreter, with pinned local model code."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import threading
import time
from importlib.util import find_spec
from pathlib import Path

FILES = json.loads(Path(__file__).with_name("host_files.json").read_text("utf-8"))
PACKAGES = ("torch", "transformers", "safetensors", "torchaudio", "mir_eval", "pretty_midi", "mido")
_lock = threading.Lock()


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(folder):
    """Never execute arbitrary model code from a folder supplied to the node."""
    for name, expected in FILES.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing {name}. Run python setup.py --transcription-host")
        if path.suffix != ".safetensors" and _digest(path) != expected:
            raise ValueError(f"Unexpected SheetSage2 model code or configuration: {name}")


def status(folder, *, probe=False):
    result = dict(folder=str(folder), device="cpu", python=sys.executable, in_process=True, ready=False)
    try:
        check_files(folder)
    except (ValueError, OSError) as exc:
        return dict(result, ok=False, files_invalid=True, error=str(exc))
    try:
        missing = [name for name in PACKAGES if find_spec(name) is None]
        if missing:
            raise ValueError("Missing optional ComfyUI packages: " + ", ".join(missing))
        if probe:
            for name in PACKAGES:
                importlib.import_module(name)
        result.update(ready=True, ok=True, encoder="MERT-v2-FullSong")
    except (ValueError, ImportError, OSError, RuntimeError, AttributeError) as exc:
        result.update(ok=False, error=f"{exc}. Check torchaudio for this PyTorch and install mir_eval, pretty_midi, mido.")
    return result


def choose(folder, *, probe=True):
    mode = os.getenv("AMF_TRANSCRIPTION", "auto").strip().lower()
    if mode not in ("auto", "host", "isolated"):
        raise ValueError("AMF_TRANSCRIPTION must be auto, host or isolated")
    if mode == "isolated":
        return None
    result = status(folder, probe=probe)
    python = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    if (mode == "auto" and not result["ready"] and not result.get("files_invalid")
            and (folder / ".venv" / python).is_file()):
        return None
    return result


def transcribe(folder, audio, output_dir):
    """Use ComfyUI's decoded stereo PCM. No file decoder, subprocess or process-wide import changes."""
    import torch
    from transformers import AutoModel
    from transformers.dynamic_module_utils import HF_MODULES_CACHE

    with _lock, torch.inference_mode(), torch.device("cpu"):
        check_files(folder)
        start = time.perf_counter()
        # SheetSage2 checks the 2.5 GB MERT parent, including its code and weights, at load.
        if _digest(folder / "SheetSage2/model.safetensors") != FILES["SheetSage2/model.safetensors"]:
            raise ValueError("SheetSage2 model.safetensors checksum mismatch")
        # Transformers appends its module cache to sys.path on first load.
        # Never replace the list or remove other extensions' existing entries.
        existing = HF_MODULES_CACHE in sys.path
        try:
            model = AutoModel.from_pretrained(
                str(folder / "SheetSage2"), base_model_path=str(folder / "MERT-v2-FullSong"),
                local_files_only=True, trust_remote_code=True,
            ).eval()
        finally:
            if not existing and HF_MODULES_CACHE in sys.path:
                sys.path.remove(HF_MODULES_CACHE)
        loaded = time.perf_counter()
        output = model.transcribe(audio.T.copy(), sampling_rate=48000, output_dir=str(output_dir))
        problem = output.get("abc_error")
        if problem and "subbeat grid" in str(problem):
            from .grid_repair import rebuild
            notation = importlib.import_module(".notation_sheetsage2", type(model).__module__.rpartition(".")[0])
            try:
                abc, removed = rebuild(folder, output_dir, notation=notation)
            except Exception as exc:
                output["abc_error"] = f"{problem} (grid retry: {exc})"
            else:
                output.update(abc=abc, abc_error=None, warnings=[
                    *(output.get("warnings") or []),
                    f"SheetSage2 omitted {removed} sub-grid event(s) and revalidated the score. {problem}",
                ])
        return dict(
            abc=output.get("abc") or "", abc_error=output.get("abc_error"), warnings=output.get("warnings") or [],
            load_seconds=round(loaded - start, 2), transcribe_seconds=round(time.perf_counter() - loaded, 2),
        )
