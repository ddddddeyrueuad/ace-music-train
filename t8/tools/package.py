"""Build a self-contained plugin archive without weights, caches, models or user data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "ComfyUI-ACE-Music-Flash"
DOCS = "__init__.py setup.py requirements.txt LICENSE NOTICE pyproject.toml README.md README.en.md GUIDE.zh-CN.md roadmap.md VALIDATION.md AUDIT.md BUGFIX.md RECHECK.md BRANCH_CHECKS.md LIBRARY_CHECKS.md PROMPT_CHECKS.md MEDIA_CHECKS.md SCORE_CHECKS.md RUNTIME_CHECKS.md BATCH_CONTROL_CHECKS.md HISTORY_CHECKS.md PROFILE_CHECKS.md EXPORT_CHECKS.md ENGINE_CHECKS.md CHECKPOINT_CHECKS.md".split()
DIRS = "amf locales engine licenses tools examples tests samples".split()
EXTS = {
    ".py",
    ".md",
    ".lock",
    ".toml",
    ".json",
    ".txt",
    ".jpg",
    ".png",
    ".flac",
    ".mp3",
    ".abc",
    ".wav",
}


def sources():
    for name in DOCS:
        yield ROOT / name
    for name in DIRS:
        for path in sorted((ROOT / name).rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlink in distribution: {path.name}")
            parts = path.relative_to(ROOT).parts
            if not path.is_file() or any(x.startswith(".") or x == "__pycache__" for x in parts):
                continue
            if path.name in ("LICENSE", "METADATA") or path.suffix in EXTS:
                if path.stat().st_size > 16 * 1024 * 1024:
                    raise ValueError(f"Unexpected size: {path.name}")
                yield path


def main():
    version = re.search(r'(?m)^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text("utf-8"))[1]
    target = ROOT / "dist" / f"{PLUGIN}-{version}.zip"
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as out:
        for path in sources():
            rel = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            if path.suffix == ".json":
                json.loads(data)
            if path.suffix == ".py":
                compile(data, rel, "exec")
            if str(ROOT).encode() in data or ROOT.as_posix().encode() in data:
                raise ValueError("Machine-specific path in " + rel)
            entry = ZipInfo(PLUGIN + "/" + rel, date_time=(2026, 12, 12, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(tmp) as arc:
        names = set(arc.namelist())
        assert arc.testzip() is None and len(names) == len(arc.namelist())
        for path in sources():
            assert arc.read(PLUGIN + "/" + path.relative_to(ROOT).as_posix()) == path.read_bytes()
        for graph in (ROOT / "examples").glob("*.json"):
            assert PLUGIN + "/examples/api/" + graph.name in names
        print(len(names), "verified files")
    tmp.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii")
    print(target, target.stat().st_size, digest)


if __name__ == "__main__":
    main()
