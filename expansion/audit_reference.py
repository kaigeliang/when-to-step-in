"""Prepare and score the 60-item source-balanced blind audit specified without labels."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def prepare():
    from review_packets import write_view
    from benchmark import metadata
    media,_=metadata();sources=defaultdict(list)
    for k,row in media.items():sources[row["source"]].append(k)
    items=[];mapping=[]
    for source,keys in sorted(sources.items()):
        keys.sort(key=lambda i:h("blind-cross-source-reference-v1|"+i))
        for rank,k in enumerate(keys[:20]):
            j=1+int(h("cross-source-candidate|"+k),16)%6;clock=("trigger","4","12")[rank%3]
            ident=k+"__"+str(j);p=json.loads((HERE/"proposals"/(ident+".json")).read_text())
            opaque=h("fresh-audit|"+ident+"@"+clock)[:12]
            items.append({"id":opaque,"task":p["task"],"candidate":p["candidate"],"frames":p["frames"][clock]})
            mapping.append({"id":opaque,"endpoint_id":ident+"@"+clock,"source":source})
    assert len(items)==60
    items.sort(key=lambda r:r["id"]);mapping.sort(key=lambda r:r["id"])
    for i in range(0,60,12):
        write_view(HERE/"private/panels/w"/f"wave-{i//12+1:04d}",items[i:i+12])
    (HERE/"audit_reference_map.json").write_text(json.dumps(mapping,indent=2)+"\n")


def analyze():
    with (HERE/"reference.csv").open() as f:refs={r["endpoint_id"]:r for r in csv.DictReader(f)}
    mapping=json.loads((HERE/"audit_reference_map.json").read_text());votes={}
    for p in (HERE/"votes/w").glob("*.json"):
        for r in json.loads(p.read_text()):
            assert r["id"] not in votes and r["label"] in ("VALID","INVALID","UNKNOWN") and r["evidence"].strip()
            votes[r["id"]]=r
    assert len(votes)==60
    mat=defaultdict(Counter);counts=defaultdict(Counter)
    for item in mapping:
        row=refs[item["endpoint_id"]];v=votes[item["id"]]["label"];main=row["reference"]
        for group in ("all",item["source"]):
            counts[group]["n"]+=1;mat[group][main+"|"+v]+=1
            if main=="DISPUTED":
                counts[group]["primary_disputed"]+=1;counts[group]["matches_one_of_split"]+=int(v in (row["vote_1"],row["vote_2"]))
            else:
                counts[group]["primary_agreement"]+=1;counts[group]["matches_primary_agreement"]+=int(v==main)
                if main in ("VALID","INVALID"):
                    counts[group]["primary_known"]+=1;counts[group]["matches_primary_known"]+=int(v==main)
    (HERE/"audit_reference_results.json").write_text(json.dumps({"counts":dict(counts),"matrix_primary_vs_auditor":dict(mat)},indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","analyze"))
    a=p.parse_args();(prepare if a.action=="prepare" else analyze)()
