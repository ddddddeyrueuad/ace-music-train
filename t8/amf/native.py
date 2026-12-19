"""Embedded executor. Importing this module must not initialize torch or probe CUDA."""

from __future__ import annotations

import sys
from copy import deepcopy
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

from .assets import FOLDERS, PYTHON


def transcription_status(folder):
    """Report host availability without loading the transcription model or starting a worker."""
    parent = __package__.rpartition(".")[0]
    module = import_module(f"{parent + '.' if parent else ''}engine.acemusic.cover.host_transcription")
    try:
        report = module.choose(folder, probe=False)
    except ValueError as exc:
        return dict(ready=False, error=str(exc))
    if report is not None:
        return report
    return dict(in_process=False, folder=str(folder), mode="isolated")


def host_issues():
    issues = []
    for name in ("torch", "safetensors", "numpy", "scipy", "yaml", "soundfile", "tinytag", "loguru"):
        if name not in sys.modules and find_spec(name) is None:
            issues.append("Missing " + ("PyYAML" if name == "yaml" else name))
    try:
        spec = find_spec("transformers")
    except (ImportError, ValueError):
        spec = None
    if not spec or not any(
        (Path(path) / "models/qwen3_5/modeling_qwen3_5.py").is_file()
        for path in spec.submodule_search_locations or ()
    ):
        issues.append(
            "需要支持 Qwen3.5 的 Transformers（已检查 5.20、5.27）。可使用兼容的 ComfyUI 环境或原独立后端。"
        )
    if "comfy.model_management" not in sys.modules:
        issues.append("Run this mode inside ComfyUI.")
    return issues


def prefer_host(config):
    runtime = config.get("runtime", "auto")
    if runtime != "auto":
        return runtime == "comfy"
    if "comfy.model_management" not in sys.modules:
        return False
    if (
        config.get("precision", "auto") in ("fp8", "mxfp8")
        or config.get("audio_backend", "auto") not in ("auto", "pytorch")
        or config.get("device") == "musa"
        or config.get("drafter")
        or config.get("split_vocab") is True
        or config.get("compile_audio") == "on"
    ):
        return False
    # Older installs can keep using their existing interpreter. Do not launch
    # a second engine in response to an inference failure or an OOM.
    return not PYTHON.is_file() or not host_issues()


class NativeExecutor:
    """Keep the controller's event contract without pipes or process-wide changes."""

    def __init__(self, out, cfg):
        issues = host_issues()
        if issues:
            raise RuntimeError("ComfyUI Python: " + " / ".join(issues))
        # Import relative to the installed node. Multiple extensions can ship
        # different versions of acemusic without competing for sys.path.
        parent = __package__.rpartition(".")[0]
        module = import_module(f"{parent + '.' if parent else ''}engine.acemusic.comfy_runtime")
        root = Path(cfg["models"])
        args = SimpleNamespace(
            out=out,
            models=root,
            target=root / FOLDERS[cfg["disk_precision"]],
            dit=root / "dit",
            decoder=root / "decoder",
            fixed_window=True,
            commands=None,
            load_only=not cfg.get("full_warmup", False),
            config=cfg.copy(),
        )
        self.out = out
        self.log = "ComfyUI console"
        self.events = Queue()
        self.closed = False
        self.executor = module.ComfyExecutor(args, lambda packet: self.events.put(deepcopy(packet)))
        self.executor.info.update(readiness="cold", in_process=True, loop_depth=cfg["loop_depth"])
        self.info = self.executor.info.copy()

    def call(self, op, data=None, timeout=None):
        if self.closed:
            raise RuntimeError("ACE executor is closed")
        if op in {"profile_options", "profile_validate", "profile"}:
            raise ValueError("The cross-backend benchmark needs an isolated runtime. Select vllm or transformers.")
        try:
            return deepcopy(self.executor.handle(op, deepcopy(data or {})))
        except (TypeError, KeyError) as exc:
            raise ValueError(str(exc)) from exc

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.executor.shutting_down.set()
                self.executor.close()
            finally:
                self.executor = None
                self.events.put(dict(kind="exit", message="ComfyUI ACE executor closed"))
