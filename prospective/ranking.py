"""Secondary threshold-free diagnostic using single-call scores; no fitted model or cut."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from common import HERE,read_json,save_json
from evaluate import load_votes,bound_votes

def ranking(rows,weights):
    s,y,v=rows
    weights=weights[v]
    p=weights[y==1].sum();n=weights[y==0].sum()
    if not p or not n:return (np.nan,np.nan)
    # Group exact ties before computing normalized Mann–Whitney and step average precision.
    ix=np.argsort(-s,kind='stable');s=s[ix];w=weights[ix];y=y[ix]
    last=np.flatnonzero(np.r_[s[1:]!=s[:-1],True])
    tp=np.cumsum(w*y)[last];fp=np.cumsum(w*(1-y))[last]
    tp=np.r_[0.,tp];fp=np.r_[0.,fp]
    auc=np.sum(np.diff(fp)*(tp[1:]+tp[:-1]))/(2*p*n)
    precision=np.divide(tp[1:],tp[1:]+fp[1:],out=np.zeros(len(tp)-1),where=tp[1:]+fp[1:]>0)
    ap=np.sum(np.diff(tp)*precision)/p
    return (float(auc),float(ap))
def main():
    parser=ArgumentParser();parser.add_argument('--a',type=Path,default=HERE/'votes/a');parser.add_argument('--b',type=Path,default=HERE/'votes/b');args=parser.parse_args()
    aa=bound_votes('a',load_votes(args.a));bb=bound_votes('b',load_votes(args.b));assert set(aa)==set(bb)
    gold={k:(v if v==bb[k] else 'DISPUTED') for k,v in aa.items()}
    rows=[read_json(f) for f in sorted((HERE/'records').glob('*.json'))]
    assert len(rows)==60
    letter=(read_json(HERE/'letter_summary.json')['ensemble_per_opportunity'] if (HERE/'letter_summary.json').exists() else {})
    vids=sorted({r['video_id'] for r in rows});groups=defaultdict(lambda:defaultdict(list));status=defaultdict(Counter)
    for row in rows:
        v=vids.index(row['video_id']);rid=row['id']
        for op in row['opportunities']:
            h=str(op['delay_s']);y=gold[rid+'_'+h]
            for clock in (h,'pooled'):
                status[clock][y]+=1
                if y not in ('VALID','INVALID'):continue
                for method in ('trigger_direct','latest_direct','latest_clause','motion'):
                    s=op['arms'][method]['score']
                    if method=='motion':s=-s
                    groups[clock][method].append((s,int(y=='VALID'),v))
                if letter: groups[clock]['four_order_ensemble'].append((letter[rid+'_'+h]['mean_semantic_valid'],int(y=='VALID'),v))
    g=np.random.default_rng(20261202);weights=g.multinomial(len(vids),np.full(len(vids),1/len(vids)),5000)
    out={}
    for h,pol in groups.items():
        state={}
        for name,items in pol.items():
            arr=tuple(np.array(i) for i in zip(*items));point=ranking(arr,np.ones(len(vids)));draw=np.array([ranking(arr,w) for w in weights]);state[name]=(point,draw)
        result={}
        for name,(point,draw) in state.items():
            def describe(value,vec):
                valid=vec[np.isfinite(vec)]
                return {'point':float(value) if np.isfinite(value) else None,'interval':list(np.quantile(valid,[.025,.975])) if len(valid) else None,'defined_resamples':len(valid)}
            base,basedraw=state['trigger_direct']
            result[name]={k:describe(point[i],draw[:,i]) for i,k in enumerate(('AUROC','average_precision'))}
            result[name]['paired_difference_vs_trigger_direct']={k:describe(point[i]-base[i],draw[:,i]-basedraw[:,i]) for i,k in enumerate(('AUROC','average_precision'))}
        out[h]=result
    save_json(HERE/'score_ranking.json',{'scope':'Exploratory analysis added after viewing model action counts. Raw A scores prespecified for learned arms; continuous motion uses negative distance. AUROC and threshold-free step average precision condition on agreed VALID or INVALID, before applying deadline or decision. Video-cluster paired bootstrap, test labels never set a threshold. Small class counts and 10 video clusters limit precision.','reference_counts':dict(status),'scores':out,'replicates':5000,'seed':20261202})
if __name__=='__main__':main()
