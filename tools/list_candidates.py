import json
j = json.load(open(r'F:\ace lora\dataset\jingju_ready\dataset.json', encoding='utf-8'))
s = j['samples']
cand = [x for x in s if 40 <= x['duration'] <= 120]
print('candidates 40-120s:', len(cand))
for x in cand[:15]:
    print('%6.1fs  %s' % (x['duration'], x['audio_path']))
    print('    caption:', x['caption'][:110])
