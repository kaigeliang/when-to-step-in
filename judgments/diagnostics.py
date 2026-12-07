"""Reference quality controls and clustered paired expiry estimates on the fixed reserve."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
STUDY=HERE.parent/"prospective"
def read(p):
    return json.loads(p.read_text())

def main():
    maps=read(STUDY/"blind_mappings.json")
    votes={w:{r["id"]:r["label"] for r in read(HERE/f"{w}.json")} for w in ("a","b")}
    controls=read(STUDY/"controls_map.json")
    tests=defaultdict(Counter)
    for oid,r in controls.items():
        who=r["reviewer"];kind=r["kind"];v=votes[who]
        tests[who][kind]+=1
        expected="INVALID" if kind=="unrelated" else v[r["original"]]
        tests[who][kind+"_passed"]+=int(v[oid]==expected)
    other={tuple(sorted(r["keys"])):r["id"] for r in maps["b"]}
    confusion=Counter();gold={};rows=[]
    for r in maps["a"]:
        keys=tuple(sorted(r["keys"]))
        aid=r["id"];bid=other[keys]
        a=votes["a"][aid];b=votes["b"][bid]
        confusion[a,b]+=1
        for key in keys:
            gold[key]=a if a==b else "DISPUTED"
            rows.append({"endpoint_key":key,"rater_a_id":aid,"rater_b_id":bid,
                         "rater_a":a,"rater_b":b,"reference":gold[key]})
    cats=("VALID","INVALID","UNKNOWN")
    n=sum(confusion.values())
    observed=sum(confusion[t,t] for t in cats)/n
    expected=sum(sum(confusion[t,u] for u in cats)*sum(confusion[u,t] for u in cats) for t in cats)/n**2
    kappa=(observed-expected)/(1-expected)
    per_video=defaultdict(Counter)
    for path in sorted((STUDY/"records").glob("*.json")):
        case=read(path);c=per_video[case["video_id"]];key=case["id"]
        if gold[key+"_trigger"]=="VALID":
            c["n"]+=1
            for horizon in ("4","12"):
                c[horizon]+=int(gold[key+"_"+horizon]=="INVALID")
    counts=np.array([[r["n"],r["4"],r["12"]] for r in per_video.values()])
    rng=np.random.default_rng(20261202)
    boot=rng.multinomial(len(counts),np.full(len(counts),1/len(counts)),size=10000)@counts
    defined=boot[boot[:,0]>0]
    def describe(nums,den):
        prop=nums/den
        return [float(x) for x in np.quantile(prop,[.025,.975])]
    table={"observed":counts.sum(0).tolist(),"video_clusters":len(counts),
           "clusters_with_valid_anchor":int((counts[:,0]>0).sum()),
           "defined_draws":len(defined),"ci4":describe(defined[:,1],defined[:,0]),
           "ci12":describe(defined[:,2],defined[:,0]),
           "ci12_minus_4":describe(defined[:,2]-defined[:,1],defined[:,0])}
    out={"unique_votes":n,"agreement":observed,"kappa":kappa,"vote_matrix":{a+"|"+b:c for (a,b),c in confusion.items()},
         "qc":dict(tests),"originally_valid_transitions":table}
    (HERE/"diagnostics.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    with (STUDY/"reference.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:r["endpoint_key"]))
    print(json.dumps(out))


if __name__=="__main__":
    main()
