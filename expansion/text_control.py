"""Cross-fitted shortcut: rank Qwen's pending text without inspecting any frames."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def rows(name):
    with (ROOT/name).open() as f: return list(csv.DictReader(f))
refs={r['endpoint_id']:r for r in rows('reference.csv') if r['clock']!='trigger'}
on_time={r['opportunity_id'] for r in rows('baseline_predictions.csv') if r['policy']=='latest_direct' and r['decision']!='timeout'}
out={}
for scope,sources in [('first_person',{'gtea','HoloAssist'}),('transfer',{'breakfast'})]:
    counts=Counter()
    for src in sorted(sources):
        for delay in ('4','12'):
            pool=[r for r in refs.values() if r['source']==src and r['clock']==delay]
            ranked=[]
            for r in pool:
                if r['endpoint_id'] not in on_time: continue
                group='participant' if r['participant'] else 'video_id'
                train=[x for x in pool if x[group]!=r[group]]
                prior=(1+sum(x['reference']=='VALID' for x in train))/(2+len(train))
                exact=[x for x in train if x['candidate']==r['candidate'] and x['task']==r['task']]
                score=(sum(x['reference']=='VALID' for x in exact)+prior)/(len(exact)+1)
                tie=hashlib.sha256(r['endpoint_id'].encode()).hexdigest()
                ranked.append((-score,tie,r['reference']))
            counts.update(z[2] for z in sorted(ranked)[:len(ranked)//4])
    out[scope]=dict(sorted(counts.items()))
(ROOT/'text_control.json').write_text(json.dumps(out,indent=2)+'\n')
