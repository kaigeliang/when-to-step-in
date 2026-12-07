"""Within-candidate change in measured staleness with paired source-video resampling."""
from collections import defaultdict
import csv
import numpy as np
from common import HERE,save_json
def main():
    with (HERE/'opportunity_reference.csv').open() as stream: rows=list(csv.DictReader(stream))
    grouped=defaultdict(dict)
    for r in rows:grouped[r['candidate_id']][r['clock']]=r
    videos=sorted({r['video_id'] for r in rows});source={vid:[0,0,0] for vid in videos}
    for obs in grouped.values():
        if obs['trigger']['reference']!='VALID':continue
        counts=source[obs['4']['video_id']];counts[0]+=1
        for j,h in enumerate(['4','12'],1):counts[j]+=int(obs[h]['reference']=='INVALID')
    data=np.array(list(source.values()));rng=np.random.default_rng(20261202)
    sampled=data[rng.integers(0,len(videos),(5000,len(videos)))].sum(1);valid=sampled[:,0]>0
    delta=(sampled[valid,2]-sampled[valid,1])/sampled[valid,0]
    save_json(HERE/'paired_staleness.json',{'denominator':'All jointly VALID at trigger, including display UNKNOWN and DISPUTED in the denominator. Measures transitions to jointly INVALID. A resolved-obsolete event cannot be inferred for ambiguous endpoints. Intervals resample the ten source videos paired across delays.','trigger_valid_sources_with_nonzero_denominator':int(sum(data[:,0]>0)),'per_video_counts':{k:dict(zip(('trigger_valid','to_invalid_4s','to_invalid_12s'),a)) for k,a in source.items()},'pooled_counts':list(map(int,data.sum(0))),'paired_12minus4_transition_rate':(data[:,2].sum()-data[:,1].sum())/data[:,0].sum(),'bootstrap_95pct':list(np.quantile(delta,[.025,.975])) if len(delta) else None,'defined_draws':int(valid.sum()),'undefined_draws':int((~valid).sum()),'seed':20261202})
if __name__=='__main__':main()
