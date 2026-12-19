# -*- coding: utf-8 -*-
import json
from pathlib import Path

j = json.loads(Path(r'F:\ace lora\dataset\jingju_ready\dataset_with_lyrics.json').read_text(encoding='utf-8'))
miss = [s for s in j['samples'] if not s.get('lyrics')]
print('missing lyrics:', len(miss))
for s in miss:
    print(' ', s['audio_path'], round(s['duration'], 1))
# show a couple with lyrics
have = [s for s in j['samples'] if s.get('lyrics')]
print('have lyrics:', len(have))
for s in have[:3]:
    print('---', s['audio_path'])
    print(s['lyrics'][:120].replace('\n', ' | '))
