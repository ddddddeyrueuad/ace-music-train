# -*- coding: utf-8 -*-
"""Plan splits for the 13 jingju recordings > 5000 frames (200s).

Uses the CompMusic TextGrid 'line' tier (UTF-16) to find lyric-line time
boundaries, then greedily groups lines into segments of <= 4800 frames
(192s) and cuts audio between groups.
"""
import json
import re
from pathlib import Path

import soundfile as sf

ROOT = Path(r'F:\ace lora\FLASH TRAIN')
DATA = ROOT / 'jingju_data'
TG_ROOT = Path(r'F:\ace lora\dataset\jingju_raw\jingju_a_cappella_singing_dataset\textgrid')
LIMIT_FRAMES = 4800  # 4800 frames @25fps = 192s


def parse_line_intervals(tg_path: Path):
    data = tg_path.read_bytes()
    raw = data.decode('utf-16') if data[:2] in (b'\xfe\xff', b'\xff\xfe') else data.decode('utf-8', 'replace')
    lines = []
    in_line = False
    cur = {}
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


def main():
    recs = json.loads((DATA / 'recordings_v2.json').read_text(encoding='utf-8'))
    long_recs = []
    for r in recs:
        info = sf.info(r['path'])
        frames = int(info.frames * 48000 / info.samplerate) // 1920
        if frames > 5000:
            long_recs.append((r, frames))
    print('long recordings:', len(long_recs))

    plan = []
    for r, frames in long_recs:
        stem = Path(r['path']).stem
        tg = None
        for cand in TG_ROOT.rglob(stem + '.TextGrid'):
            tg = cand
            break
        if tg is None:
            print('NO TEXTGRID for', stem, frames)
            continue
        lines = parse_line_intervals(tg)
        dur = sf.info(r['path']).duration
        print(f'{stem}: {frames} frames ({dur:.0f}s), {len(lines)} lines, TG={tg.name}')
        if not lines:
            continue
        # greedy grouping by frame budget
        groups = []
        cur = []
        cur_start = 0.0
        for (a, b, txt) in lines:
            # tentative end if we add this line: from cur_start to b
            if cur and (b - cur_start) * 25 > LIMIT_FRAMES:
                groups.append((cur_start, a, cur))  # cut at start of the line that doesn't fit
                cur = []
                cur_start = a
            if not cur:
                cur_start = cur_start if groups or not cur else cur_start
            cur.append((a, b, txt))
        if cur:
            groups.append((cur_start, dur, cur))
        print('   groups:', [(round(s, 1), round(e, 1), len(g)) for s, e, g in groups])
        plan.append({'path': r['path'], 'frames': frames, 'stem': stem,
                     'groups': [(s, e, [t for _, _, t in g]) for s, e, g in groups]})

    (DATA / 'long_split_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    print('wrote', DATA / 'long_split_plan.json', 'with', len(plan), 'plans')


if __name__ == '__main__':
    main()
