"""Count score changes between +4 and +12 s on the same reminder with opposite known labels."""
import csv
import json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
with (ROOT/'reference.csv').open() as f: gold={r['endpoint_id']:r['reference'] for r in csv.DictReader(f)}
out={}
for f in sorted((ROOT/'decisions').glob('*.json')):
    d=json.loads(f.read_text())
    states=[gold[d['id']+'@'+str(h)] for h in (4,12)]
    if set(states)!={'VALID','INVALID'}:continue
    s=json.loads((ROOT/'secondary'/f.name).read_text())
    scope='transfer' if f.name.startswith('breakfast') else 'first_person'
    direction=' to '.join(states)
    for model,rows,key in [('Qwen',d['opportunities'],'latest'),('Smol',s['opportunities'],'prediction')]:
        scores=[r[key]['relative_option_scores'][0] for r in sorted(rows,key=lambda o:o['delay_s'])]
        delta=scores[states.index('VALID')]-scores[states.index('INVALID')]
        counts=out.setdefault(scope,{}).setdefault(direction,{}).setdefault(model,Counter())
        counts['correct' if delta>0 else 'tie' if delta==0 else 'reversed']+=1
(ROOT/'within_reminder.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
