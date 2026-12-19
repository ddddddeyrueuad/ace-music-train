# -*- coding: utf-8 -*-
"""Run T8 recordings.prepare on the full 64-sample jingju dataset for both
tasks: music (LM token targets) and dit (flow-matching latents).
Writes the resulting dataset ids to jingju_lib/dataset_ids.json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(r'F:\ace lora\FLASH TRAIN')
sys.path.insert(0, str(ROOT / 't8'))
sys.stdout.reconfigure(encoding='utf-8')

from engine.acemusic.finetune import recordings  # noqa: E402

HOME = ROOT / 'jingju_lib'
HOME.mkdir(exist_ok=True)
MODELS = ROOT / 'models'
manifest = sys.argv[2] if len(sys.argv) > 2 else 'recordings_v2.json'
fraction = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
recs = json.loads((ROOT / 'jingju_data' / manifest).read_text(encoding='utf-8'))
task = sys.argv[1] if len(sys.argv) > 1 else 'music'

t0 = time.time()
s = recordings.prepare(HOME, MODELS, task, recs, 'CC-BY-NC-4.0 research', fraction, 42, 'cuda:1',
                       progress=lambda *a: print(' progress', a, flush=True))
print('SUMMARY', json.dumps(s, ensure_ascii=False), 'elapsed_s', round(time.time() - t0, 1), flush=True)
ids_path = HOME / ('dataset_ids_v3.json' if 'v3' in manifest else 'dataset_ids.json')
ids = json.loads(ids_path.read_text(encoding='utf-8')) if ids_path.exists() else {}
ids[task] = s['dataset']
ids_path.write_text(json.dumps(ids, ensure_ascii=False, indent=2), encoding='utf-8')
print('saved dataset ids:', ids)
