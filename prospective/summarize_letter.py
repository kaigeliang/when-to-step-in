"""Aggregate meaning and letter consistency, preserving candidate/video clustering."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
from common import HERE,read_json,save_json
import numpy as np
def desc(seq):return {'n':len(seq),'median':float(np.median(seq)),'p95':float(np.quantile(seq,.95)),'total':sum(seq)}
def main():
    done=read_json(HERE/'letter_probe_complete.json');r=[]
    for uid,expected in done['records'].items():
        p=HERE/'letter_records'/f'{uid}.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==expected;r.append(read_json(p))
    assert len(r)==120
    sem=defaultdict(Counter);raw=defaultdict(Counter);scores=defaultdict(list);consistent=0;same_letter=0;stable_count=Counter();neutral=Counter();repeat=Counter();reps=[];perm_times=[];nt=[];rt=[];vote_majority=Counter();marginals={}
    for row in r:
        events=row['real_image'];assert {e['valid_letter'] for e in events}==set('ABCD')
        preds=[];letters=[]
        for i,e in enumerate(events):
            q=e['valid_letter'];sem[q][e['semantic_choice']]+=1;raw[q][e['raw_choice']]+=1;scores[q].append(e['semantic_valid_score'])
            preds.append(e['semantic_choice']);letters.append(e['raw_choice'])
            if i:perm_times.append(e['service_s'])
        consistent+=int(len(set(preds))==1);same_letter+=int(len(set(letters))==1)
        stable_count[str(len(set(preds)))]+=1
        votes=Counter(preds);win=max(votes.values());w=[v for v,n in votes.items() if n==win];vote_majority[w[0] if len(w)==1 else 'TIE']+=1
        marginals[row['id']]={'mean_semantic_valid':float(np.mean([e['semantic_valid_score'] for e in events])),'semantic_valid_votes':sum(p=='VALID' for p in preds),'semantic_unanimous':len(set(preds))==1}
        if 'neutral_image' in row:
            e=row['neutral_image'];neutral[events[0]['semantic_choice']+'|'+e['semantic_choice']]+=1;nt.append(e['service_s'])
        if 'canonical_repeat' in row:
            e=row['canonical_repeat'];repeat[events[0]['semantic_choice']+'|'+e['semantic_choice']]+=1
            reps.append(max(abs(e['letter_scores'][k]-events[0]['letter_scores'][k]) for k in 'ABCD'));rt.append(e['service_s'])
    out={'n_opportunities':len(r),'meaning_counts_by_valid_letter':dict(sem),'raw_letter_counts_by_valid_letter':dict(raw),'mean_semantic_valid_score_by_valid_letter':{k:float(np.mean(v)) for k,v in scores.items()},'same_semantic_choice_all_four':consistent,'same_raw_letter_all_four':same_letter,'distinct_semantic_choices_per_case':dict(stable_count),'plurality_meaning_ties_separate':dict(vote_majority),'same_four_sec_case_real_vs_neutral':dict(neutral),'canonical_vs_repeat':dict(repeat),'max_abs_probability_deviation_canonical_repeat':max(reps),'extra_compute_s':{'three_permutations':desc(perm_times),'neutral_controls':desc(nt),'canonical_repeats':desc(rt)},'ensemble_per_opportunity':marginals,'scope':'AI-reference-free mechanism analysis; original+3 real cyclic permutations, one neutral test per candidate, first trigger rerun once per video. Cyclic orders balance semantic identity and letter, while label identity and statement position remain confounded. All 4-way ensembles cost four calls; primary policy remains unchanged.'}
    save_json(HERE/'letter_summary.json',out)
if __name__=='__main__':main()
