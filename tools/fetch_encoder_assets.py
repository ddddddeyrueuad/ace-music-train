# -*- coding: utf-8 -*-
"""Download T8 recording_encoder assets from hf-mirror (CN mirror) with SHA256 verify."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(r"F:\ace lora\FLASH TRAIN")
MODELS = ROOT / "models"
BASE = MODELS / "recording_encoder"
MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# Copied from t8/engine/acemusic/finetune/recording_assets.py (pinned revisions)
TOKENIZER = "HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer/resolve/55b6fe2c7d22bd53b02761a1d8e0c7f101250a30"
NETWORK = "ManyOtherFunctions/Yue2-WannabeTokenizer/resolve/093dc3d008601abc2c3ae51eceebf61329805a40"
SPECTRAL = "romananderson/ACE-Music-V1-Flash-utils/resolve/489cf0671de7b5d0bf0d070ae833e470e87baee7"
COMPONENTS = {
    "flash-audiotok-v1.safetensors": (TOKENIZER, 1698037984, "7b5db1eab8f9ce013c2a2e3c4ca09b15a4a78aad938dd3b0ddd45ee960b8c113"),
    "wannabe_tokenizer/audio.py": (NETWORK, 5723, "de28ba5a1396a304bc6ae4db46bb3ff9be5c239838ddc609b5aefa423cc32731"),
    "wannabe_tokenizer/encoder.py": (NETWORK, 9946, "21267d279d26ce72e408e139755525e570e6ebfc2a9d7032ce0e195829da8799"),
    "wannabe_tokenizer/quantizer.py": (NETWORK, 10143, "fcdbc2d50c7cd599fa722063909dac1292b4e23b56f2f165c99fc51b70d61f01"),
    "ace_spec_encoder_v2.py": (SPECTRAL, 33490, "2c36799289d8f99226a07edbbfd8338d5e01f1ab63f6be5ccb5c519a44dee558"),
    "ace_spec_encoder_v2.safetensors": (SPECTRAL, 168874368, "eb2ae8878c7640df7ac08667d7b7135d11b6a2b1e4a65495709809b3de6605fd"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, (source, size, checksum) in COMPONENTS.items():
        if which == "music" and source == SPECTRAL:
            continue  # music task only needs the audio tokenizer
        dst = BASE / name
        if dst.exists() and dst.stat().st_size == size and sha256_file(dst) == checksum:
            print(f"OK (cached) {name}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{MIRROR}/{source}/{name}"
        print(f"GET {url} ({size/1048576:.1f} MB)", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        have = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if have else "wb") as f:
                while True:
                    buf = r.read(4 << 20)
                    if not buf:
                        break
                    f.write(buf)
        except Exception as e:
            print(f"  ERROR {type(e).__name__}: {e}", flush=True)
            continue
        if tmp.stat().st_size != size:
            print(f"  SIZE MISMATCH {tmp.stat().st_size} != {size}", flush=True)
            continue
        dig = sha256_file(tmp)
        if dig != checksum:
            print(f"  SHA256 MISMATCH {dig}", flush=True)
            continue
        tmp.replace(dst)
        print(f"  OK {name}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()