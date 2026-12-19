# -*- coding: utf-8 -*-
"""Extract lyrics (line tier) from CompMusic jingju TextGrid annotations.

The CompMusic 'Jingju a cappella singing dataset part1' ships Praat TextGrid
files with tiers: line (Chinese lyric lines), pinyin, syllable, phoneme, ...
We parse the 'line' tier text intervals -> join by newline -> per-sample lyrics.
"""
import json
import re
from pathlib import Path

TG_ROOT = Path(r"F:\ace lora\dataset\jingju_raw\jingju_a_cappella_singing_dataset\textgrid")
DATASET = Path(r"F:\ace lora\dataset\jingju_ready\dataset.json")


def parse_line_tier(path: Path):
    """Return list of non-empty texts in the 'line' tier."""
    data = path.read_bytes()
    if data.startswith(b"\xfe\xff") or data.startswith(b"\xff\xfe"):
        raw = data.decode("utf-16", errors="replace")   # CompMusic TextGrid is UTF-16
    else:
        try:
            raw = data.decode("utf-8")
        except UnicodeDecodeError:
            raw = data.decode("utf-8", errors="replace")
    # find item blocks; each has class, name, ..., text = "..."
    lines = raw.splitlines()
    texts = []
    in_line = False
    for ln in lines:
        s = ln.strip()
        m = re.match(r'name\s*=\s*"(.+?)"', s)
        if m:
            in_line = (m.group(1).strip().lower() == "line")
            continue
        if in_line:
            t = re.search(r'text\s*=\s*"(.*)"\s*$', s)
            if t:
                val = t.group(1).strip()
                if val:
                    texts.append(val)
    return texts


def main():
    index = {}
    for tg in TG_ROOT.rglob("*.TextGrid"):
        try:
            texts = parse_line_tier(tg)
            if texts:
                index[tg.stem.lower()] = "\n".join(texts)
        except Exception as e:
            print("parse fail", tg.name, e)
    print("textgrid with lyrics:", len(index))

    j = json.loads(DATASET.read_text(encoding="utf-8"))
    hit = 0
    for s in j["samples"]:
        stem = Path(s["audio_path"]).stem.lower()
        lyr = index.get(stem)
        if lyr:
            s["lyrics"] = lyr
            s["raw_lyrics"] = lyr
            s["formatted_lyrics"] = lyr
            hit += 1
    print("samples with lyrics:", hit, "/", len(j["samples"]))
    out = Path(r"F:\ace lora\dataset\jingju_ready\dataset_with_lyrics.json")
    out.write_text(json.dumps(j, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    # show a few
    for s in j["samples"]:
        if s["lyrics"]:
            print("---", s["audio_path"])
            print(s["lyrics"][:200])
            break


if __name__ == "__main__":
    main()