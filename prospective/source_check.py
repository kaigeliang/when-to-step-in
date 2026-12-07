"""Compare proposed instruction identities with official action intervals, after prediction freeze."""
from collections import Counter,defaultdict
from argparse import ArgumentParser
from pathlib import Path
import hashlib
from common import HERE,read_json,save_json
ROOT=HERE/'sources'
from evaluate import load_votes,bound_votes

def describe(segments,index,t):
    valid=[r for r in segments if isinstance(r.get('instruction'),int) and isinstance(r.get('startTime'),(int,float)) and isinstance(r.get('endTime'),(int,float)) and r['endTime']>r['startTime']]
    chosen=[(s['startTime'],s['endTime']) for s in valid if s['instruction']==index]
    earlier=[e for a,e in chosen if e<=t];later=[a for a,e in chosen if a>t]
    active=sum(a<=t<e for a,e in chosen)
    category='ACTIVE' if active else 'REPEATS' if earlier and later else 'ENDED' if earlier else 'FUTURE' if later else 'UNRECORDED'
    return {'category':category,'valid_segment_count':len(valid),'selected_step_intervals':len(chosen),'earlier_gap_s':t-max(earlier) if earlier else None,'later_gap_s':min(later)-t if later else None,'source_active_any':sum(s['startTime']<=t<s['endTime'] for s in valid),'source_active_selected':active}
def main():
    p=ArgumentParser();p.add_argument('--a',type=Path);p.add_argument('--b',type=Path);args=p.parse_args()
    assert bool(args.a)==bool(args.b)
    src=ROOT/'data/egooops_annotations_20261122/meta/metadata.json'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==read_json(HERE/'source_check_amendment.json')['source_annotation_sha256']
    labels={}
    if args.a:
        va=bound_votes('a',load_votes(args.a));vb=bound_votes('b',load_votes(args.b));assert va.keys()==vb.keys()
        labels={k:(v if v==vb[k] else 'DISPUTED') for k,v in va.items()}
    assert (HERE/'run_complete.json').exists()
    dataset=read_json(src);videos={v['video_id']:v for v in dataset['videos']};out=[];clocks=defaultdict(Counter);per_source=defaultdict(Counter);cross=defaultdict(Counter)
    for f in sorted((HERE/'records').glob('*.json')):
        r=read_json(f);vid=r['video_id'];source=videos.get(vid)
        j=ord(r['proposal']['choice'])-65;assert dataset['instructions'][r['task']][j]==r['candidate']
        endpoints=[('trigger',r['trigger_s'])]+[(str(o['delay_s']),o['planned_display_s']) for o in r['opportunities']]
        if r['completion']['frames']:endpoints.append(('finish',r['completion']['arrival_s']))
        for key,t in endpoints:
            s=describe(source['segments'] if source else [],j,t);internal=r['id']+'_'+key
            entry={'id':internal,'video_id':vid,'task':r['task'],'clock':key,'t_s':t,'selected_source_instruction_index':j,**s}
            clocks[key][s['category']]+=1;per_source[vid+'_'+key][s['category']]+=1
            if labels:
                entry['ai_reference']=labels[internal];cross[key][s['category']+'|'+labels[internal]]+=1
            out.append(entry)
    save_json(HERE/('source_check_with_ai.json' if labels else 'source_check.json'),{'frozen_analysis':'source_check_amendment.json','proposals':60,'videos':10,'clock_counts':dict(clocks),'source_counts':dict(per_source),'category_by_ai_reference':dict(cross),'rows':out,'semantics':'Action interval match is a task-progression proxy. Source intervals annotate attempted steps including incorrect instances. An interval ending alone cannot establish successful completion, recommendation invalidity or the absence of repetition. Missing step annotations are unrecorded and excluded from any rate requiring observed step identity; local inspector records source_active_any and repeated instances.'})
if __name__=='__main__':main()
