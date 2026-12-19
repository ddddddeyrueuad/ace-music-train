"""One opt-in training job using the host Python. No ComfyUI server or other environment."""

import json
from pathlib import Path
import sys


def emit(event):
    print("AMF_TRAIN " + json.dumps(event, allow_nan=False), flush=True)


if __name__ == "__main__":
    # Running this file directly adds amf/ ahead of the standard library. Torch
    # imports cProfile, which must find stdlib profile, not the plugin's profile.py.
    folder = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == folder:
        sys.path.pop(0)
    sys.path.insert(0, str(folder.parent))
    from engine.acemusic.finetune.trainer import train

    report = train(**json.loads(sys.stdin.buffer.readline()), progress=emit)
    emit(dict(stage="done", adapter=report["adapter"]))
