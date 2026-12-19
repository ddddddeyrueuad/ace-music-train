"""Offline ACE training. Uses existing checkpoints read-only, never starts ComfyUI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amf.assets import choose_root, files
from amf.training import home, module, sources


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", type=Path, required=True, help="Song library containing amf.sqlite and versions"
    )
    parser.add_argument("--models", type=Path, help="ACE BF16 model root")
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("task", choices=("music", "dit", "abc"))
    p.add_argument(
        "--recordings",
        type=Path,
        help="JSON array with path, caption and optional lyrics, song, abc, bpm, timesignature, keyscale",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--sessions", nargs="+", default=[])
    p.add_argument("--pairs", type=Path, help="UTF-8 JSON array of original ABC pairs")
    p.add_argument("--rights", required=True)
    p.add_argument("--validation", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("train")
    p.add_argument("dataset_id")
    p.add_argument("--device", default="cpu")
    p.add_argument("--rank", type=int, default=8, choices=(8, 16, 32, 64))
    p.add_argument("--layers", type=int, choices=(1, 4, 8), default=1)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--optim", choices=("auto", "adamw", "adamw8bit"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-checkpoint", action="store_false", dest="recompute")
    p = commands.add_parser("merge")
    p.add_argument("adapter")
    p.add_argument("--strength", type=float, default=1)
    return vars(parser.parse_args())


def read_library(library, sessions):
    if not sessions:
        return
    db = sqlite3.connect((library / "amf.sqlite").as_uri() + "?mode=ro", uri=True)
    try:

        def get(sid):
            row = db.execute("SELECT data FROM song WHERE id=?", (sid,)).fetchone()
            if not row:
                raise KeyError(f"Unknown ACE session {sid}")
            return json.loads(row[0])

        def directory(sid):
            return module("data").child(library / "versions", sid)

        yield from sources(" ".join(sessions), get, directory)
    finally:
        db.close()


def main():
    options = arguments()
    action = options.pop("action")
    library = options.pop("library").resolve()
    models = (options.pop("models") or choose_root()).resolve()
    folder = home(SimpleNamespace(out=library))
    if action == "prepare" and options["recordings"]:
        if options["pairs"] or options["sessions"] or options["task"] == "abc":
            raise ValueError("Use --recordings alone with music or dit")
        manifest = options["recordings"].resolve()
        items = json.loads(manifest.read_text("utf-8-sig"))
        if not isinstance(items, list) or not all(
            isinstance(i, dict) and isinstance(i.get("path"), str) for i in items
        ):
            raise ValueError("Expected a list of recording paths with captions")
        records = [dict(i, path=str(manifest.parent / i["path"])) for i in items]
        result = module("recordings").prepare(
            folder,
            models,
            options["task"],
            records,
            options["rights"],
            options["validation"],
            options["seed"],
            options["device"],
        )
    elif action == "prepare":
        pairs = options.pop("pairs")
        result = module("data").prepare(
            folder,
            options.pop("task"),
            read_library(library, options.pop("sessions")),
            options.pop("rights"),
            options.pop("validation"),
            options.pop("seed"),
            json.loads(pairs.read_text("utf-8-sig")) if pairs else None,
            models,
        )
    elif action == "train":
        result = module("trainer").train(
            folder, models, **options, progress=lambda e: print(json.dumps(e), flush=True)
        )
    else:
        result = module("merge").export(
            folder,
            models,
            folder / "merged" / uuid.uuid4().hex,
            options["adapter"],
            options["strength"],
            files("bf16"),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
