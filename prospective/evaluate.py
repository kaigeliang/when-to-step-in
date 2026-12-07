"""Compute paired opportunity outcomes from blind reviewer files and video clusters."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from common import HERE,read_json,save_json
STATES=('VALID','INVALID','UNKNOWN','DISPUTED')
METRICS=('valid_per_100','invalid_per_100','unknown_per_100','disputed_per_100','known_send_error','valid_retention','invalid_send_rate','coverage','timeout_rate','stale_per_100')
def load_votes(p):
    if p.is_dir():
        merged={}
        for shard in sorted(p.glob('*.json')):
            votes=load_votes(shard)
            if merged.keys() & votes.keys(): raise ValueError(f'Duplicate vote across shards in {p}')
            merged.update(votes)
        return merged
    if p.suffix=='.jsonl':rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    else:
        d=read_json(p); rows=d if isinstance(d,list) else d.get('records',d.get('votes'))
    assert isinstance(rows,list)
    votes={}
    for r in rows:
        assert r['label'] in STATES[:3] and r['id'] not in votes
        votes[r['id']]=r['label']
    return votes
def bound_votes(key,source):
    m={}
    expected=set()
    released=HERE/'blind_mappings.json'
    if released.exists():
        maps=read_json(released)[key]
    else:
        maps=[read_json(f) for f in (HERE/'private/coordinator'/key).glob('*.json')]
    for d in maps:
        expected.add(d['id'])
        if d['id'] not in source: raise ValueError(f'Missing primary judgment for {key}: {d["id"]}')
        for k in d['keys']:
            assert k not in m
            m[k]=source[d['id']]
    qc=HERE/'controls_map.json'
    allowable={i for i,r in read_json(qc).items() if r['reviewer']==key} if qc.exists() else set()
    extra=set(source)-expected
    if extra-allowable: raise ValueError(f'Unexpected or wrong-reviewer IDs in votes for {key}: {sorted(extra-allowable)}')
    return m
def totals(entries):
    c=Counter()
    for state,trigger,decision in entries:
        c['n']+=1;c['eligible_'+state]+=1;c[decision]+=1
        if decision=='send':
            c['sent_'+state]+=1
            if trigger=='VALID' and state=='INVALID':c['stale']+=1
    return c
def vector(c):
    s=np.array([c['sent_'+v] for v in STATES],dtype=float)
    d=lambda a,b:float(a/b) if b else None
    return [*list(s*100/c['n']),d(s[1],s[0]+s[1]),d(s[0],c['eligible_VALID']),d(s[1],c['eligible_INVALID']),c['send']/c['n'],c['timeout']/c['n'],100*c['stale']/c['n']]
def main():
    p=ArgumentParser();p.add_argument('--a',type=Path,default=HERE/'votes'/'a');p.add_argument('--b',type=Path,default=HERE/'votes'/'b');args=p.parse_args()
    a=bound_votes('a',load_votes(args.a));b=bound_votes('b',load_votes(args.b));assert set(a)==set(b)
    gold={k:(v if v==b[k] else 'DISPUTED') for k,v in a.items()}
    all_rows=[read_json(f) for f in sorted((HERE/'records').glob('*.json'))]
    assert len(all_rows)==60 and (HERE/'run_complete.json').exists()
    import hashlib
    ledger=read_json(HERE/'run_complete.json')['records']
    assert len(ledger)==60 and all(hashlib.sha256((HERE/'records'/f'{r["id"]}.json').read_bytes()).hexdigest()==ledger[r['id']] for r in all_rows)
    expected={r['id']+'_'+suffix for r in all_rows for suffix in ['trigger','4','12']+(['finish'] if r['completion']['frames'] else [])}
    assert set(gold)==expected
    out={};trans=Counter();matrix=Counter();methods=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    # A source PTS tuple can serve two clocks for one candidate. Count that evidence once for rater reliability.
    by_key={}
    for r in all_rows:
        endpoints=[('trigger',r['trigger_frames'])]+[(str(o['delay_s']),o['display_frames']) for o in r['opportunities']]
        if r['completion']['frames']: endpoints.append(('finish',r['completion']['frames']))
        for suffix,fs in endpoints:
            internal=r['id']+'_'+suffix
            identity=(r['id'],tuple(f['source_pts'] for f in fs))
            pair=(a[internal],b[internal])
            if identity in by_key: assert by_key[identity]==pair
            by_key[identity]=pair
    unique=Counter(by_key.values())
    n_unique=len(by_key)
    po=sum(n for (x,y),n in unique.items() if x==y)/n_unique
    expected_agreement=sum(sum(n for (x,y),n in unique.items() if x==state)*sum(n for (x,y),n in unique.items() if y==state) for state in STATES[:3])/n_unique**2
    kappa=(po-expected_agreement)/(1-expected_agreement) if expected_agreement<1 else None
    reliability={'n_unique_cards':n_unique,'n_clock_endpoints':len(a),'exact_agreement':po,'cohen_kappa':kappa,'unique_card_confusion':{'|'.join(k):v for k,v in unique.items()}}
    for k in a:matrix[a[k]+'_'+b[k]]+=1
    for r in all_rows:
        vid=r['video_id'];key=r['id'];anchor=gold[key+'_trigger']
        for op in r['opportunities']:
            horizon=str(op['delay_s']);state=gold[key+'_'+horizon];trans[f'{horizon}|{anchor}|{state}']+=1
            for arm,v in op['arms'].items():
                for h in [horizon,'pooled']:methods[h][arm][vid].append((state,anchor,v['decision']))
        w=r['completion']
        if w['frames']:methods['completion']['latest_direct'][vid].append((gold[key+'_finish'],anchor,w['decision']))
    rng=np.random.default_rng(20261202);base='trigger_direct'
    for h,policies in methods.items():
        vids=sorted(set.union(*(set(by) for by in policies.values())))
        draws=rng.integers(0,len(vids),(5000,len(vids)))
        out[h]={};raw={}
        for method,by in policies.items():
            counts=[totals(by[v]) for v in vids]
            c=sum(counts,Counter());m=vector(c)
            # The row counts are paired for all methods; draw whole videos once and reuse for each policy.
            obs=np.array([vector(sum((counts[i] for i in ix),Counter())) for ix in draws],dtype=float)
            raw[method]=obs
            def ci(v):
                v=v[np.isfinite(v)]
                return {'defined_resamples':len(v),'interval':list(np.quantile(v,[.025,.975])) if len(v) else None}
            bounds=([c['sent_INVALID']/c['send'],(c['sent_INVALID']+c['sent_UNKNOWN']+c['sent_DISPUTED'])/c['send']] if c['send'] else None)
            out[h][method]={'counts':dict(c),'point':dict(zip(METRICS,m)),'cluster_intervals':{n:ci(obs[:,j]) for j,n in enumerate(METRICS)},'possible_invalid_share_all_delivered_treating_unresolved_as_either':bounds}
        if base in raw:
            for name in raw:
                delta=raw[name]-raw[base]
                pair={}
                for j,n in enumerate(METRICS):
                    left=out[h][name]['point'][n];right=out[h][base]['point'][n]
                    pair[n]={'point':(left-right if left is not None and right is not None else None),**ci(delta[:,j])}
                out[h][name]['paired_delta_vs_trigger_direct']=pair
    save_json(HERE/'evaluation.json',{'sources':len({r['video_id'] for r in all_rows}),'counts_per_original_source':True,'methods':out,'rater_confusion_by_labeled_endpoint':dict(matrix),'rater_reliability':reliability,'conditioned_transition_counts':dict(trans),'cluster_bootstrap_seed':20261202,'cluster_bootstrap_draws':5000,'label_scope':'Two isolated AI judgments. Physical unobservability requires agreement on UNKNOWN, disagreements counted separately.'})
if __name__=='__main__': main()
