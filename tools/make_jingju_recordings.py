# -*- coding: utf-8 -*-
"""Build the full jingju recordings manifest for T8 recordings.prepare.

Uses the 64 samples that have real Chinese lyrics extracted from CompMusic
TextGrid 'line' tiers (the other 17 would be conditioned as [Instrumental],
which contradicts the a cappella singing audio -> excluded from the vocal run).
"""
import json
from pathlib import Path

BASE = Path(r'F:\ace lora\dataset\jingju_ready')
SRC = BASE / 'dataset_with_lyrics.json'
OUT = Path(r'F:\ace lora\FLASH TRAIN\jingju_data')
OUT.mkdir(parents=True, exist_ok=True)

j = json.loads(SRC.read_text(encoding='utf-8'))
recs, skipped = [], 0
for s in j['samples']:
    if not (s.get('lyrics') or '').strip():
        skipped += 1
        continue
    p = BASE / s['audio_path'].replace('./', '')
    if not p.exists():
        print('MISSING', p)
        continue
    recs.append({
        'path': str(p),
        'caption': s['caption'],
        'lyrics': s['lyrics'],
        'language': 'zh',
        'song': Path(p).stem,
    })

(OUT / 'recordings.json').write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding='utf-8')
print('recordings:', len(recs), 'skipped (no lyrics):', skipped)
print('total audio min:', round(sum(s['duration'] for s in j['samples'] if (s.get('lyrics') or '').strip()) / 60, 1))
print('wrote', OUT / 'recordings.json')
