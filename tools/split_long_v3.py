# -*- coding: utf-8 -*-
"""Split all jingju recordings > 4800 frames using TextGrid line boundaries.

- 11 long recordings (with same-name TextGrid): split with greedy line-boundary
  groups under 192s (4800 frames).
- yutangchun: the two earlier parts are dropped; the ORIGINAL 655.6s audio is
  re-split from its original TextGrid into 4 groups.
- Output: jingju_data/recordings_v3.json + split_v3/*.wav
"""
import json
import re
from pathlib import Path

import soundfile as sf

ROOT = Path(r'F:\ace lora\FLASH TRAIN')
DATA = ROOT / 'jingju_data'
OUT_WAV = DATA / 'split_v3'
OUT_WAV.mkdir(parents=True, exist_ok=True)
TG_ROOT = Path(r'F:\ace lora\dataset\jingju_raw\jingju_a_cappella_singing_dataset\textgrid')
LIMIT_S = 192.0  # 4800 frames
SR = 48000


def parse_line_intervals(tg_path: Path):
    data = tg_path.read_bytes()
    raw = data.decode('utf-16') if data[:2] in (b'\xfe\xff', b'\xff\xfe') else data.decode('utf-8', 'replace')
    lines, in_line, cur = [], False, {}
    for ln in raw.splitlines():
        s = ln.strip()
        m = re.match(r'name\s*=\s*"(.+?)"', s)
        if m:
            in_line = (m.group(1).strip().lower() == 'line')
            continue
        if in_line:
            m = re.search(r'xmin\s*=\s*([0-9.]+)', s)
            if m: cur['xmin'] = float(m.group(1))
            m = re.search(r'xmax\s*=\s*([0-9.]+)', s)
            if m: cur['xmax'] = float(m.group(1))
            m = re.search(r'text\s*=\s*"(.*)"\s*$', s)
            if m:
                cur['text'] = m.group(1).strip()
                if cur.get('text') and cur.get('xmax', 0) > cur.get('xmin', 0):
                    lines.append((cur['xmin'], cur['xmax'], cur['text']))
                cur = {}
    return lines


def make_groups(lines, dur, limit=LIMIT_S):
    groups, i, start = [], 0, 0.0
    while i < len(lines):
        j = i
        while j < len(lines) and lines[j][1] <= start + limit:
            j += 1
        if j == i:
            cut = min(start + limit, dur)
            groups.append((start, cut, lines[i:j]))
            start = cut
            if cut >= dur:
                break
            continue
        cut = dur if j == len(lines) else min(start + limit, lines[j][0])
        groups.append((start, cut, lines[i:j]))
        start = cut
        i = j
        if start >= dur:
            break
    if start < dur:
        groups.append((start, dur, lines[i:]))
    return groups


def split_audio(src, groups, stem):
    x, sr = sf.read(str(src), always_2d=True, dtype='float32')
    out = []
    for k, (a, b, glines) in enumerate(groups):
        i0 = int(round(a * sr)); i1 = int(round(b * sr))
        p = OUT_WAV / f'{stem}__p{k+1}.wav'
        sf.write(str(p), x[i0:i1], sr, subtype='PCM_16')
        out.append((p, b - a, '\n'.join(t for _, _, t in glines)))
    return out


def main():
    recs = json.loads((DATA / 'recordings_v2.json').read_text(encoding='utf-8'))
    print('input recordings_v2:', len(recs))
    yt_caption = next(r['caption'] for r in recs if 'yutangchun' in r['path'])

    new_recs = []
    n_splits = 0

    for r in recs:
        stem = Path(r['path']).stem
        if stem.startswith('yutangchun_yutangchun_part'):
            continue  # drop old two parts; re-add below from original
        info = sf.info(r['path'])
        frames = int(info.frames * 48000 / info.samplerate) // 1920
        if frames <= 5000:
            new_recs.append(r)
            continue
        tg = None
        for cand in TG_ROOT.rglob(stem + '.TextGrid'):
            tg = cand; break
        if tg is None:
            print('NO TG for', stem); new_recs.append(r); continue
        lines = parse_line_intervals(tg)
        dur = info.duration
        groups = make_groups(lines, dur)
        parts = split_audio(r['path'], groups, stem)
        for k, (p, d, lyr) in enumerate(parts):
            new_recs.append(dict(r, path=str(p), lyrics=lyr, song=stem))
        n_splits += 1
        print(f'split {stem}: {frames}f -> {[round(d*25) for _,d,_ in parts]} frames; {len(parts)} parts')

    # yutangchun from the ORIGINAL audio
    orig = Path(r'F:\ace lora\dataset\jingju_ready\audio\yutangchun_yutangchun.wav')
    tg = next(TG_ROOT.rglob('yutangchun_yutangchun.TextGrid'))
    lines = parse_line_intervals(tg)
    dur = sf.info(orig).duration
    groups = make_groups(lines, dur)
    parts = split_audio(orig, groups, 'yutangchun_yutangchun')
    for k, (p, d, lyr) in enumerate(parts):
        new_recs.append(dict(path=str(p), caption=yt_caption, lyrics=lyr,
                             language='zh', song='yutangchun_yutangchun'))
    print('yutangchun original ->', [round(d * 25) for _, d, _ in parts], 'frames;', len(parts), 'parts')

    out = DATA / 'recordings_v3.json'
    out.write_text(json.dumps(new_recs, ensure_ascii=False, indent=2), encoding='utf-8')
    print('recordings_v3 entries:', len(new_recs), 'splits done:', n_splits)

    # verify frames of all entries <= 5000
    bad = []
    for r in new_recs:
        i = sf.info(r['path']); fr = int(i.frames * 48000 / i.samplerate) // 1920
        if fr > 5000: bad.append((r['path'], fr))
    print('over-5000 entries:', bad[:5], 'count', len(bad))


if __name__ == '__main__':
    main()
