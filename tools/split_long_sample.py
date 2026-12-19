# -*- coding: utf-8 -*-
"""Split the one jingju sample that exceeds T8's 600s audio48() limit.

yutangchun_yutangchun.wav = 655.6s. Its TextGrid 'line' tier gives:
  30.3-76.5 玉堂春跪在督察院
  89.0-140.4 啊，大人哪！
  198.5-261.7 玉堂春本是公子他取的名。
  305.0-367.6 鸨儿买奴七岁整
  403.4-462.1 在院中住了整九春
  503.1-539.0 十六岁开怀是那王
  544.1-561.9 啊……王公子啊！
  600.4-639.0 他本事吏部堂上三舍人

We cut at 368.0s (right after the 4th line ends, before the 5th starts) ->
two halves < 400s. Lyrics are split accordingly.
"""
import json
from pathlib import Path

import soundfile as sf

ROOT = Path(r'F:\ace lora\FLASH TRAIN')
DATA = ROOT / 'jingju_data'
SPLIT = DATA / 'split'
SPLIT.mkdir(parents=True, exist_ok=True)
recs = json.loads((DATA / 'recordings.json').read_text(encoding='utf-8'))

CUT = 368.0
FIRST = ['玉堂春跪在督察院', '啊，大人哪！', '玉堂春本是公子他取的名。', '鸨儿买奴七岁整']
SECOND = ['在院中住了整九春', '十六岁开怀是那王', '啊……王公子啊！', '他本事吏部堂上三舍人']

out = []
for r in recs:
    p = Path(r['path'])
    if p.stem != 'yutangchun_yutangchun':
        out.append(r)
        continue
    x, sr = sf.read(str(p), always_2d=True, dtype='float32')
    n1 = int(round(CUT * sr))
    a1 = SPLIT / 'yutangchun_yutangchun_part1.wav'
    a2 = SPLIT / 'yutangchun_yutangchun_part2.wav'
    sf.write(str(a1), x[:n1], sr, subtype='PCM_16')
    sf.write(str(a2), x[n1:], sr, subtype='PCM_16')
    print('split:', a1.name, round(n1 / sr, 1), 's;', a2.name, round((len(x) - n1) / sr, 1), 's')
    out.append(dict(r, path=str(a1), lyrics='\n'.join(FIRST), song=p.stem + '_p1'))
    out.append(dict(r, path=str(a2), lyrics='\n'.join(SECOND), song=p.stem + '_p2'))

(DATA / 'recordings_v2.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print('recordings_v2 entries:', len(out))
