"""Make human-readable, media-free event-reference and policy-action data tables."""
import argparse,csv
from pathlib import Path
from common import HERE,read_json
from evaluate import load_votes,bound_votes
def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--a',type=Path,required=True);p.add_argument('--b',type=Path,required=True);args=p.parse_args()
    a=bound_votes('a',load_votes(args.a));b=bound_votes('b',load_votes(args.b));assert a.keys()==b.keys()
    notes=[];actions=[]
    for f in sorted((HERE/'records').glob('*.json')):
        r=read_json(f);key=r['id'];t=r['trigger_s'];z=r['completion']
        endpoints=[('trigger',t,r['trigger_frames'])]+[(str(o['delay_s']),o['planned_display_s'],o['display_frames']) for o in r['opportunities']]
        if z['frames']:endpoints.append(('finish',z['arrival_s'],z['frames']))
        for h,clock,frames in endpoints:
            eid=key+'_'+h
            notes.append({'endpoint_id':eid,'candidate_id':key,'video_id':r['video_id'],'task':r['task'],'candidate':r['candidate'],'clock':h,'trigger_s':t,'assessment_s':clock,'latest_evidence_s':frames[-1]['relative_pts_s'],'source_pts':' '.join(str(v['source_pts']) for v in frames),'time_base':frames[-1]['time_base'],'judge_a':a[eid],'judge_b':b[eid],'reference':a[eid] if a[eid]==b[eid] else 'DISPUTED'})
        def action(h,name,decision,service,finish,arrival,check,latest):
            actions.append({'endpoint_id':key+'_'+h,'candidate_id':key,'video_id':r['video_id'],'clock':h,'arm':name,'trigger_s':t,'proposal_ready_s':r['ready_s'],'check_s':check,'last_verifier_frame_s':latest,'verifier_service_s':service,'ready_or_finish_s':finish,'delivered_s':arrival,'decision':decision})
        for o in r['opportunities']:
            for arm,v in o['arms'].items():
                uses=arm not in ('send_all','ttl');tail=r['trigger_frames'] if arm=='trigger_direct' else o['check_frames']
                action(str(o['delay_s']),arm,v['decision'],v['service_s'],v['finish_s'],v['arrival_s'],o['check_start_s'] if uses else None,tail[-1]['relative_pts_s'] if uses else None)
            if o['delay_s']==4:
                d=o['arms']['latest_direct'];action('finish','latest_direct',z['decision'],d['service_s'],d['finish_s'],z['arrival_s'] if z['decision']=='send' else None,o['check_start_s'],o['check_frames'][-1]['relative_pts_s'])
    assert len(notes)==len(a) and len(actions)==60*13
    save_csv(HERE/'opportunity_reference.csv',notes);save_csv(HERE/'policy_decisions.csv',actions)
if __name__=='__main__':main()
