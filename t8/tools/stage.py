"""Stage this checkout in an isolated local test ComfyUI."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / ".dev/comfy/custom_nodes/ComfyUI-ACE-Music-Flash"
if __name__ == "__main__":
    if not (TARGET.parent.parent / "main.py").is_file():
        raise SystemExit("Expected the test ComfyUI checkout at .dev/comfy")
    TARGET.mkdir(exist_ok=True)
    for sub in ("amf", "engine", "locales", "examples", "licenses"):
        shutil.copytree(
            ROOT / sub, TARGET / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for f in (
        "__init__.py", "LICENSE", "NOTICE", "pyproject.toml", "requirements.txt", "README.md",
        "README.en.md", "GUIDE.zh-CN.md", "VALIDATION.md", "setup.py",
    ):
        if (ROOT / f).is_file():
            shutil.copyfile(ROOT / f, TARGET / f)
