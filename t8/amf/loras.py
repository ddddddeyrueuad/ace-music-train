"""ComfyUI's shared LoRA folders and the private ACE library."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path, PureWindowsPath

from .training import module

USE_ID = "(use adapter ID)"
OFF = "(none)"


def relative(name):
    """Only portable, relative file names, including on a non-Windows host."""
    parts = name.replace("\\", "/").split("/")
    if any(
        not part
        or part != part.strip()
        or part.endswith(".")
        or PureWindowsPath(part).is_reserved()
        or re.search(r'[\x00-\x1f<>:"|?*]', part)
        for part in parts
    ):
        raise ValueError("Use a relative LoRA name, e.g. Album/Music.safetensors")
    return "/".join(parts)


def roots():
    import folder_paths

    folders = []
    try:
        names = folder_paths.get_folder_paths("loras")
    except KeyError as exc:
        raise ValueError("No LoRA directory registered in ComfyUI") from exc
    for name in names:
        try:
            folder = Path(name).resolve()
        except (OSError, RuntimeError):
            # An offline extra model drive must not hide the local library.
            continue
        if folder not in folders:
            folders.append(folder)
    if not folders:
        raise ValueError("No LoRA directory registered in ComfyUI")
    return folders


def locate(folders, name):
    stem, _, ext = name.rpartition(".")
    if ext.lower() != "safetensors":
        raise ValueError("Choose an ACE .safetensors file")
    name = relative(stem) + "." + ext
    for root in folders:
        file = root / name
        try:
            if not file.is_file():
                continue
            path = file.resolve(strict=True)
        except OSError:
            # Another registered root can hold an accessible copy.
            continue
        if not path.is_relative_to(root):
            raise ValueError("LoRA must stay inside its registered folder")
        return path
    raise FileNotFoundError(f"LoRA not found: {name}. Refresh ComfyUI's model list.")


@lru_cache(maxsize=4096)
def _task(path, size, mtime_ns, inode):
    from safetensors import SafetensorError, safe_open

    adapter = module("adapter")
    if not 8 < size <= adapter.MAX_BYTES:
        return None
    try:
        with safe_open(str(path), framework="np") as archive:
            if "amf" in (archive.metadata() or {}):
                return adapter.metadata(archive)["task"]
    except (SafetensorError, ValueError, TypeError, RecursionError):
        pass
    return None


def _refresh_index(folder_paths):
    # ComfyUI may also keep a short-lived cache while building object_info.
    for owner, key in ((folder_paths, "filename_list_cache"), (getattr(folder_paths, "cache_helper", None), "cache")):
        cache = getattr(owner, key, None)
        if isinstance(cache, dict):
            cache.pop("loras", None)


def choices():
    """Use ComfyUI's recursive index and precedence, never read tensor bodies here."""
    import folder_paths

    try:
        folders = roots()
    except (KeyError, ValueError, OSError):
        return {}
    try:
        items = folder_paths.get_filename_list("loras")
    except (KeyError, OSError):
        # Some ComfyUI versions stat cached directories even after a folder rename.
        _refresh_index(folder_paths)
        try:
            items = folder_paths.get_filename_list("loras")
        except (KeyError, OSError):
            return {}
    found = {}
    for item in items:
        if not isinstance(item, str) or not item.lower().endswith(".safetensors"):
            continue
        try:
            path = locate(folders, item)
            stat = path.stat()
            task = _task(path, stat.st_size, stat.st_mtime_ns, stat.st_ino)
            if task:
                found[relative(item)] = task
        except (OSError, ValueError, RuntimeError):
            # Ignore inaccessible files, broken links and files being replaced.
            continue
    return found


def select(home, identifier, filename=USE_ID, *, acoustic=None):
    """Pin a selected file by content so queued jobs survive renames and replacements."""
    if not filename or filename == USE_ID:
        if not identifier.strip():
            raise ValueError("请选择 ACE LoRA 文件，或填写训练输出的适配器 ID。")
        key = identifier.strip()
        return key, module("adapter").read(home, key)[0]
    path = locate(roots(), filename)
    adapter = module("adapter")
    if path.stat().st_size > adapter.MAX_BYTES:
        raise ValueError("Unexpected adapter size")
    with path.open("rb") as stream:
        data = stream.read(adapter.MAX_BYTES + 1)
    if len(data) > adapter.MAX_BYTES:
        raise ValueError("Unexpected adapter size")
    checksum = hashlib.sha256(data).hexdigest()
    key = checksum[:32]
    dest = module("data").child(home / "adapters", key, ".safetensors")

    def validate(folder):
        info, _ = adapter.read(folder, key, checksum)
        if acoustic is not None and (info["task"] == "dit") != acoustic:
            raise ValueError("Choose Music/ABC in the first slot and DiT in the second")
        return info

    if dest.exists():
        info = validate(home)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / "adapters" / dest.name
            staged.parent.mkdir()
            staged.write_bytes(data)
            info = validate(Path(tmp))
            staged.replace(dest)
    return key, info


def export_name(value):
    name = value.strip()
    if not name:
        return ""
    if name.lower().endswith(".safetensors"):
        name = name[: -len(".safetensors")]
    return relative(name) + ".safetensors"


def _install_posix(staged, file):
    """Do not overwrite an existing name, including on volumes without hard links."""
    try:
        os.link(staged, file)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        # Reserve our own name first. Empty files are excluded from the LoRA index.
        with file.open("xb"):
            pass
        try:
            staged.replace(file)
        except BaseException:
            file.unlink(missing_ok=True)
            raise


def publish(home, report, name, *, check=lambda: None):
    """Export only the selected weights. Keep reports, other steps and datasets private."""
    import folder_paths

    folders = roots()
    default = (Path(folder_paths.models_dir) / "loras").resolve()
    root = default if default in folders else folders[0]
    key = report["adapter"]
    source = module("data").child(home / "adapters", key, ".safetensors")
    if source.stat().st_size > module("adapter").MAX_BYTES:
        raise ValueError("Unexpected adapter size")
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != report["sha256"]:
        raise ValueError("LoRA changed before export")
    if not name:
        step = report["selected_step"]
        name = f"{report['task']}-step{step}-{key[:8]}.safetensors"
    target = root / "ACE-Music" / relative(name)
    # Resolve only existing components. A concurrent mkdir during a non-strict
    # Windows resolve can otherwise produce a spurious path mismatch.
    root.mkdir(parents=True, exist_ok=True)
    parent = root
    for part in target.parent.relative_to(root).parts:
        parent /= part
        parent.mkdir(exist_ok=True)
        if parent.resolve(strict=True) != parent:
            raise ValueError("LoRA export folders cannot redirect outside ACE-Music")
    # Stage in the same directory. A .safetensors entry must only become
    # visible after the whole file has been written and cancellation checked.
    with tempfile.TemporaryDirectory(dir=parent, prefix=".amf-") as tmp:
        staged = Path(tmp) / "weight.tmp"
        with staged.open("xb") as stream:
            for offset in range(0, len(data), 4 << 20):
                check()
                stream.write(memoryview(data)[offset : offset + (4 << 20)])
        for index in range(10000):
            check()
            file = target if not index else target.with_name(f"{target.stem}-{index:03d}.safetensors")
            rel = file.relative_to(root).as_posix()
            if any((p / rel).exists() for p in folders):
                continue
            try:
                if os.name == "nt":
                    staged.rename(file)  # fails on Windows if the destination exists
                else:
                    _install_posix(staged, file)
            except FileExistsError:
                continue
            _refresh_index(folder_paths)
            return rel
        raise FileExistsError("Pick a different LoRA name")
