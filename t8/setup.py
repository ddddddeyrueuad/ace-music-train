"""ACE Music · https://acemusic.ai · Download host models or build optional isolated environments."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from amf.assets import (
    ENGINE,
    FOLDERS,
    PYTHON,
    RUNTIME,
    Download,
    select_weights,
    hardware,
    inspect_models,
    recommend,
)

WIN = sys.platform == "win32"
PY = Path("Scripts/python.exe" if WIN else "bin/python")
SHEETS = {
    "SheetSage2": "fc5537d158e6045d5f45b3410c831fce638ca4c1",
    "MERT-v2-FullSong": "ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683",
}


def run(*args, cwd=RUNTIME, **changes):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT")
    }
    env.update(
        PYTHONUTF8="1",
        UV_PYTHON_INSTALL_DIR=str(RUNTIME / "python"),
        UV_HTTP_TIMEOUT="300",
        UV_CACHE_DIR=os.getenv("UV_CACHE_DIR", str(RUNTIME / "uv-cache")),
        **changes,
    )
    subprocess.run([str(x) for x in args], env=env, cwd=cwd, check=True)


def find_uv():
    name = "uv.exe" if WIN else "uv"
    local = RUNTIME / "bootstrap" / "bin" / name
    found = os.getenv("AMF_UV") or shutil.which(name)
    if found:
        return found
    if not local.is_file():
        print("Installing uv in", local.parent, flush=True)
        run(sys.executable, "-m", "pip", "install", "--target", local.parent.parent, "uv==0.13.14")
    if not local.is_file():
        raise SystemExit("Install uv and set AMF_UV to its full path")
    return local


def environment(name, python, requirements, cpu=False):
    dest = RUNTIME / name
    uv = find_uv()
    if not (dest / PY).is_file():
        run(uv, "venv", dest, "--python", python)
    run(uv, "pip", "install", "--python", dest / PY, *(["--torch-backend", "cpu"] if cpu else []), *requirements)
    return dest / PY


def host_sheet():
    """Fetch pinned snapshots with ComfyUI's own Python. Never install or replace PyTorch."""
    from engine.acemusic.cover.host_transcription import check_files, status

    folder = Path(os.getenv("AMF_SHEETSAGE2", RUNTIME / "sheetsage2")).expanduser().resolve()
    print("Optional CC BY-NC 4.0 transcription models:", folder)
    try:
        check_files(folder)
    except (OSError, ValueError):
        from huggingface_hub import snapshot_download

        for name, revision in SHEETS.items():
            snapshot_download(
                "m-a-p/" + name, revision=revision, local_dir=str(folder / name),
                allow_patterns=["*.py", "*.safetensors", "*.json", "*.txt", "LICENSE*", "*.md"],
                ignore_patterns=["benchmarks/*", "render_assets/*", "assets/*", "tests/*"],
            )
    report = status(folder, probe=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ready"]:
        raise SystemExit(report["error"])


def sheet():
    print("Installing optional CC BY-NC 4.0 transcription models", flush=True)
    python = environment("fetch", "3.13", ["huggingface-hub==0.36.0"])
    for name, rev in SHEETS.items():
        run(
            python,
            "-c",
            """from huggingface_hub import snapshot_download
import sys
snapshot_download('m-a-p/'+sys.argv[1],revision=sys.argv[2],local_dir='sheetsage2/'+sys.argv[1],
    allow_patterns=['*.py','*.safetensors','*.json','*.txt','LICENSE*','*.md'],
    ignore_patterns=['benchmarks/*','render_assets/*','assets/*','tests/*'])""",
            name,
            rev,
        )
    requirements = RUNTIME / "sheetsage2/SheetSage2/requirements.txt"
    py = environment("sheetsage2/.venv", "3.11", ["-r", requirements, "soundfile==0.14.0"], cpu=True)
    run(
        py,
        ENGINE / "acemusic/cover/sheetsage2_runner.py",
        "--check",
        "--root",
        RUNTIME / "sheetsage2",
        HF_HUB_OFFLINE="1",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Install engine in AMF_HOME with uv")
    parser.add_argument("--backend", choices=["auto", "vllm", "pytorch", "mlx", "cpp"], default="auto")
    parser.add_argument("--download", action="store_true", help="Acquire pinned ACE Music weights")
    parser.add_argument("--precision", choices=["auto", *FOLDERS], default="auto")
    parser.add_argument("--drafter", action="store_true", help="Include the optional DSpark drafter")
    parser.add_argument("--prepare-drafter", action="store_true", help="Build local vLLM drafter cache")
    parser.add_argument(
        "--transcription", action="store_true", help="Install isolated CC BY-NC 4.0 SheetSage2 and MERT"
    )
    parser.add_argument(
        "--transcription-host", action="store_true", help="Download and check SheetSage2 and MERT for ComfyUI Python"
    )
    parser.add_argument("--notation", action="store_true", help="Install optional ABC to MIDI/MusicXML fallback")
    parser.add_argument("--verify", action="store_true", help="Check model hashes without downloading")
    parser.add_argument("--models", type=Path, help="Model root. Use AMF_MODELS to persist it")
    args = parser.parse_args()
    if args.models:
        os.environ["AMF_MODELS"] = str(args.models.expanduser().resolve())
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if args.transcription_host:
        host_sheet()
        if not any((args.install, args.download, args.prepare_drafter, args.transcription, args.notation, args.verify)):
            return
    gpu = next(iter(hardware()["gpus"]), {})
    rec = recommend(gpu)
    print(json.dumps({"runtime": str(RUNTIME), "device": gpu, "recommended": rec}, ensure_ascii=False))
    backend = args.backend
    if backend == "auto":
        backend = (
            "mlx"
            if platform.system() == "Darwin"
            else "vllm"
            if gpu.get("vendor") == "nvidia" or WIN
            else "pytorch"
        )
    prec = (
        args.precision
        if args.precision != "auto"
        else rec["precision"]
        if backend not in ("cpp", "mlx")
        else "bf16"
    )
    if args.install:
        if os.getenv("AMF_PYTHON"):
            raise SystemExit("Unset AMF_PYTHON to manage the bundled environment")
        if WIN and backend == "pytorch":
            # The upstream PyTorch extra pulls Linux-only Triton on Windows.
            backend = "vllm"
        extras = [] if backend == "cpp" else ["--extra", backend]
        run(
            find_uv(),
            "sync",
            "--project",
            ENGINE,
            "--python",
            "3.13",
            "--frozen",
            "--no-install-project",
            *extras,
            UV_PROJECT_ENVIRONMENT=str(RUNTIME / "engine"),
        )
        run(PYTHON, "-c", "from acemusic import engine; print('ACE engine imported')", cwd=ENGINE)
    draft = args.drafter or args.prepare_drafter
    root, _ = select_weights("auto", [prec], draft)
    if args.download:
        job = Download()
        job.start(root, prec, draft)
        try:
            while job.state["status"] == "running":
                status = job.state.copy()
                print(f"{100 * status['done'] / status['total']:5.1f}%   {status['file']}", flush=True)
                time.sleep(3)
        except KeyboardInterrupt:
            job.cancel.set()
            raise
        if job.state["status"] != "complete":
            raise SystemExit(job.state.get("error", "Download interrupted"))
    state = inspect_models(root, prec, draft, args.verify)
    print(json.dumps(state, ensure_ascii=False, indent=2))
    if (args.verify or args.download or args.prepare_drafter) and not state["ready"]:
        raise SystemExit("Model verification failed")
    if args.prepare_drafter:
        run(
            PYTHON,
            "-m",
            "acemusic.backend.pytorch.lm_reduce_drafter",
            root / "drafter",
            root / FOLDERS[prec],
            cwd=ENGINE,
        )
    if args.transcription:
        sheet()
    if args.notation:
        environment("notation", "3.13", ["music21==9.9.1", "verovio==6.4.1", "resvg-py==0.5.0"])
    print("Optional isolated runtime:", PYTHON, "installed" if PYTHON.exists() else "unused in comfy mode")


if __name__ == "__main__":
    main()
