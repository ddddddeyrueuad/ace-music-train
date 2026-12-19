# -*- coding: utf-8 -*-
"""Build smoke-test recordings JSON for T8 recordings.prepare (music/dit).

Pick 2 jingju samples that have real lyrics extracted from TextGrid.
"""
import json
from pathlib import Path

with_lyrics = json.loads(Path(r'F:\ace lora\dataset\jingju_ready\dataset_with_lyrics.json').read_text(encoding='utf-8'))
samples = with_lyrics['samples']

picked = []
for s in samples:
    if s['lyrics'].strip() and 40 <= s['duration'] <= 120:
        picked.append(s)
    if len(picked) >= 3:
        break

smoke_dir = Path(r'F:\ace lora\FLASH TRAIN\smoke_data')
smoke_dir.mkdir(parents=True, exist_ok=True)
rec = []
for s in picked:
    src = Path(r'F:\ace lora\dataset\jingju_ready') / s['audio_path'].replace('./', '')
    dst_name = Path(s['audio_path']).name
    dst = smoke_dir / dst_name
    if not dst.exists():
        import shutil
        shutil.copy2(src, dst)
    rec.append({
        'path': dst_name,
        'caption': s['caption'],
        'lyrics': s['lyrics'],
        'language': 'zh',
    })
    print('picked:', dst_name, round(s['duration'], 1), 's')
    print('   lyrics:', s['lyrics'][:80].replace('\n', ' / '))

out = smoke_dir / 'recordings.json'
out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding='utf-8')
print('wrote', out, 'with', len(rec), 'recordings')
