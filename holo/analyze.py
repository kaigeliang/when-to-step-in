"""Recalculate delay-state transitions, matched-volume controls and clustered uncertainty."""
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = 20000
SEED = 20261202
STATES = "VIU"
GEOM = ["ttl", "last_qwen", "four_qwen", "qty0", "qty56", "qty112", "geo_none", "geo_grid", "geo_box"]
REL = ["direct_8b", "send_old", "direct_matched", "evidence_head"]


def read_csv(name):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream))


@lru_cache(None)
def cluster_weights(clusters):
    # Fixed cohort mixture. Sample source videos with replacement inside each cohort.
    rng = np.random.default_rng(SEED)
    w = np.empty((B,len(clusters)),dtype=np.int32)
    for cohort in sorted({c for c,_ in clusters}):
        idx = [i for i, (c,_) in enumerate(clusters) if c == cohort]
        w[:,idx] = rng.multinomial(len(idx), np.full(len(idx),1/len(idx)),size=B)
    return w


def ratio(rows, numerator, denominator):
    groups = [(r["cohort"],r["video"]) for r in rows]
    clusters = tuple(sorted(set(groups)))
    mapping = {k:i for i,k in enumerate(clusters)}
    codes = [mapping[k] for k in groups]
    n = np.bincount(codes,weights=numerator,minlength=len(clusters))
    d = np.bincount(codes,weights=denominator,minlength=len(clusters))
    numer = cluster_weights(clusters)@n
    denom = cluster_weights(clusters)@d
    keep = denom>0
    ci = np.quantile(numer[keep]/denom[keep], [.025,.975]) if keep.any() else [None,None]
    return dict(n=float(n.sum()), d=float(d.sum()), value=n.sum()/d.sum() if d.sum() else None,
                ci=list(ci), valid_draws=int(keep.sum()))


def states(rows, field):
    return np.array([r[field] for r in rows])


def state_counts(y, selection):
    return [float(np.sum(selection*(y==k))) for k in STATES]


def agreement(a,b):
    codes = {k:i for i,k in enumerate(STATES)}
    m = np.zeros((3,3), dtype=int)
    for lhs,rhs in zip(a,b,strict=True):
        m[codes[lhs],codes[rhs]] += 1
    observed = float(np.trace(m)/m.sum())
    chance = (m.sum(0)/m.sum())@(m.sum(1)/m.sum())
    return dict(matrix=m.tolist(), row_and_column_order=list(STATES), n=int(m.sum()),
                exact=int(np.trace(m)), kappa=(observed-chance)/(1-chance))


def threshold(cal, method, delay, alpha):
    values = sorted(float(r[method]) for r in cal if r["delay"]==delay and r["state"]=="I")
    rank = math.ceil((len(values)+1)*(1-alpha))
    return float("inf") if rank>len(values) else values[rank-1]+1e-9


def top_volume(scores, fraction):
    count = int(round(len(scores)*fraction))
    if not count:
        return np.zeros(len(scores))
    boundary = np.sort(scores)[-count]
    tie = scores==boundary
    # Expected counts under uniform random selection among equal scores at the boundary.
    mask = (scores>boundary).astype(float)
    mask[tie] = (count-mask.sum())/tie.sum()
    assert np.isclose(mask.sum(),count)
    return mask


def same_obsolete_rate(scores, labels, fraction):
    # A randomized ROC point. Include every endpoint above the obsolete-score boundary.
    negatives=scores[labels=="I"]
    target=fraction*len(negatives)
    if not len(negatives):
        raise ValueError("Matched-risk diagnostic requires obsolete endpoints")
    rank=max(1,int(np.ceil(target)))
    boundary=np.sort(negatives)[-rank]
    above=int(np.sum(negatives>boundary))
    mask=(scores>boundary).astype(float)
    mask[scores==boundary]=(target-above)/np.sum(negatives==boundary)
    assert np.isclose(mask[labels=="I"].sum(),target)
    return mask


def policy_summary(y,sent):
    v,i,u = state_counts(y,sent)
    nv,ni,nu = Counter(y)["V"],Counter(y)["I"],Counter(y)["U"]
    return dict(sends=[v,i,u], support=[nv,ni,nu], coverage=(v+i+u)/len(y),
                valid_recall=v/nv if nv else None, obsolete_fpr=i/ni if ni else None,
                known_send_error=i/(i+v) if i+v else None,
                unknown_send_rate=u/nu if nu else None,
                error_if_all_unknown_wrong=(i+u)/(v+i+u) if v+i+u else None)


def main():
    data,cal = read_csv("endpoints.csv"),read_csv("calibration.csv")
    archive = json.loads((HERE/"provenance.json").read_text())
    assert len(data)==448 and len({r["video"] for r in data})==56 and len({r["event"] for r in data})==112
    assert all(sum(x["event"]==e for x in data)==4 for e in {r["event"] for r in data})
    differences = []
    for event in sorted({r["event"] for r in data}):
        rows = [r for r in data if r["event"]==event]
        differences.append(min(abs(float(a["anchor_s"])-float(b["anchor_s"]))
                               for a in rows if a["delay"]=="4" for b in rows if b["delay"]=="12"))
    results = dict(resamples=B,seed=SEED, events_sharing_anchor_within_1s=sum(v<=1 for v in differences),
                   nearest_cross_delay_anchor_seconds=[min(differences),float(np.median(differences)),max(differences)],
                   transitions={}, agreement={}, operating_points={}, matched_volume={}, matched_obsolete_rate={}, contrasts={})
    for channel in ["ai","second"]:
        base = data if channel=="ai" else [r for r in data if r["cohort"]=="geometry"]
        for group in ["all",*sorted({r["cohort"] for r in base})]:
            for d in ["all","4","12"]:
                rows = [r for r in base if group in ("all",r["cohort"]) and d in ("all",r["delay"])]
                a,y = states(rows,channel+"_anchor"),states(rows,channel+"_state")
                valid = a=="V"
                results["transitions"][f"{channel}/{group}/{d}"] = dict(
                    endpoints=len(rows), state_matrix=agreement(a,y)["matrix"],
                    counts_at_valid_anchor=state_counts(y,valid),
                    obsolete_among_valid=ratio(rows,valid&(y=="I"),valid))
    geo = [r for r in data if r["cohort"]=="geometry"]
    for label,f,g in [("AI reviewers","ai_1_state","ai_2_state"),("Second reviewers","second_a_state","second_b_state"),
                      ("Consensus channels","ai_state","second_state")]:
        results["agreement"][label]=agreement(states(geo,f),states(geo,g))
    common=(states(geo,"ai_anchor")=="V")&(states(geo,"second_anchor")=="V")
    results["common_valid_anchor_geometry"]={channel:state_counts(states(geo,channel+"_state"),common)
                                              for channel in ["ai","second"]}
    reference_checks=0
    for group in ["geometry","relation1","relation2","relation_pooled"]:
        geom=group=="geometry"
        sources = ["relation1","relation2"] if group=="relation_pooled" else [group]
        arms=GEOM if geom else REL
        for d in ["4","12"]:
            rows=[r for r in data if r["cohort"] in sources and r["delay"]==d]
            masks={}
            for m in arms:
                tau=threshold(cal,m,d,.05) if geom else archive["archived_relation_cutoffs"][d][m]
                scores=np.array([float(r[m]) for r in rows])
                masks[m]=scores>=tau
            channels = ["ai","second","second_a","second_b"] if geom else ["ai"]
            for channel in channels:
                y=states(rows,channel+"_state")
                for m in arms:
                    prefix=f"{group}/{channel}/{d}/{m}"
                    out=policy_summary(y,masks[m])
                    results["operating_points"][prefix]=out
                    sourcekey=prefix if geom else f"{group}/{d}/{m}"
                    if sourcekey in archive["archived_counts"]:
                        assert out["sends"]==archive["archived_counts"][sourcekey], (sourcekey,out)
                        reference_checks+=1
                    for frac in [.125,.25,.5]:
                        # Apply equal budgets independently in each source cohort to preserve case mixture.
                        mask=np.zeros(len(rows),float)
                        for cohort in sources:
                            idx=np.array([i for i,r in enumerate(rows) if r["cohort"]==cohort])
                            mask[idx]=top_volume(np.array([float(rows[i][m]) for i in idx]),frac)
                        results["matched_volume"][prefix+f"/{frac}"]=policy_summary(y,mask)
                    for fpr in [.05,.1,.2]:
                        mask=np.zeros(len(rows),float)
                        for cohort in sources:
                            idx=np.array([i for i,r in enumerate(rows) if r["cohort"]==cohort])
                            mask[idx]=same_obsolete_rate(np.array([float(rows[i][m]) for i in idx]),y[idx],fpr)
                        results["matched_obsolete_rate"][prefix+f"/{fpr}"]=policy_summary(y,mask)
                comparators = [("geo_box","four_qwen"),("geo_box","geo_grid"),("geo_box","geo_none")] if geom else [
                    ("evidence_head","direct_matched"),("evidence_head","direct_8b")]
                for arm,control in comparators:
                    delta=masks[arm].astype(int)-masks[control].astype(int)
                    key=f"{group}/{channel}/{d}/{arm}-{control}"
                    results["contrasts"][key]={k:ratio(rows,delta*(y==k),y==k) for k in STATES}
    assert reference_checks==len(archive["archived_counts"]), reference_checks
    results["archived_VIU_triples_reproduced"]=reference_checks
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(f"Verified {reference_checks} archived triples. Analyzed {len(data)} endpoints across 56 videos.")


if __name__=="__main__":
    main()
