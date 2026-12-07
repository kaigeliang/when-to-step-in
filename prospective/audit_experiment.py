"""Verify each causal trace and summarize service and coverage independent of reference labels."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,statistics
import numpy as np
from common import HERE,read_json,save_json
def main():
    ledger=read_json(HERE/'run_complete.json')
    rows=[read_json(f) for f in sorted((HERE/'records').glob('*.json'))]
    assert len(rows)==60 and len(ledger['records'])==60
    services=defaultdict(list);decisions=defaultdict(Counter);by_video=Counter();strictly_late=0
    delays=[];finish_deltas=[];ages=[];matched_gaps=[]
    def frames_at(frames,t):
        assert len(frames)==4 and all(f['relative_pts_s']<=f['request_s']+1e-8<=t+1e-7 and f['request_s']-f['relative_pts_s']<.5 for f in frames)
        assert sorted(f['source_pts'] for f in frames)==[f['source_pts'] for f in frames]
        ages.append(t-frames[-1]['relative_pts_s'])
    for r in rows:
        p=HERE/'records'/(r['id']+'.json')
        assert ledger['records'][r['id']]==hashlib.sha256(p.read_bytes()).hexdigest()
        by_video[r['video_id']]+=1;assert len(r['opportunities'])==2
        t=r['trigger_s'];ready=r['ready_s'];frames_at(r['trigger_frames'],t)
        assert abs(ready-t-r['proposal']['service_s'])<1e-6
        services['proposal'].append(r['proposal']['service_s'])
        for o in r['opportunities']:
            h=o['delay_s'];d=o['planned_display_s'];c=o['check_start_s'];assert t+h==d and abs(c-max(ready,d-2))<1e-8
            frames_at(o['check_frames'],c);frames_at(o['display_frames'],d)
            for arm,a in o['arms'].items():
                if arm in ('send_all','ttl'):assert a['finish_s']==ready
                else:assert abs(a['finish_s']-(c+a['service_s']))<1e-7
                if a['finish_s']>d:assert a['decision']=='timeout'
                if a['decision']=='send':assert a['arrival_s']==d and a['finish_s']<=d
                if a['decision']!='send':assert a['arrival_s'] is None
                services[arm].append(a['service_s']);decisions[f'{h}|{arm}'][a['decision']]+=1
            if h==4:
                f=r['completion'];actual=o['arms']['latest_direct']['finish_s'];assert abs(actual-f['arrival_s'])<1e-7
                if f['decision']=='send':assert actual<=t+16
                if f['frames']: frames_at(f['frames'],actual)
                finish_deltas.append(actual-t);matched_gaps.append(d-actual);strictly_late+=int(actual>d)
                decisions['completion|latest_direct'][f['decision']]+=1
    assert len(by_video)==10 and set(by_video.values())=={6}
    def desc(v):
        return dict(zip(('n','p50','p95','max'),[len(v),float(np.median(v)),float(np.quantile(v,.95)),max(v)]))
    out={'video_counts':dict(by_video),'traces':60,'fixed_opportunities':120,'immediate_commit_opportunities':60,'services_s':{k:desc(v) for k,v in services.items()},'state_blind_decision_counts':dict(decisions),'immediate_commit_delay_s':desc(finish_deltas),'scheduled_minus_immediate_s':desc(matched_gaps),'commit_after_4s':strictly_late,'latest_evidence_age_s':desc(ages),'causality_check':'All trial-level selected source PTS <= observation tick <= clock, measured service charged, timeouts and dispatch assertions checked.'}
    save_json(HERE/'trace_audit.json',out)
if __name__=='__main__':main()
