"""Build and score an independent third-reader sensitivity without revealing earlier votes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import textwrap


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def read(p):
    return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
def token(s):
    return hashlib.sha256(s.encode()).hexdigest()
def mappings(module):
    if module=="prospective":
        m=read(ROOT/module/"blind_mappings.json")
        return {who:{tuple(sorted(r["keys"])):r["id"] for r in rows} for who,rows in m.items()}
    return {who:{(key,):oid for oid,key in read(ROOT/module/f"mapping_{who}.json").items()} for who in ("a","b")}

def prepare():
    from PIL import Image,ImageDraw,ImageFont
    entries=[]
    for module in ("prospective","defer"):
        label_dir=HERE if module=="prospective" else ROOT/module/"judgments"
        votes={who:{r["id"]:r["label"] for r in read(label_dir/f"{who}.json")} for who in ("a","b")}
        maps=mappings(module)
        assert set(maps["a"])==set(maps["b"])
        same=[]
        mixed=[]
        for keys,aid in maps["a"].items():
            a=votes["a"][aid];b=votes["b"][maps["b"][keys]]
            rec=(module,keys,aid,a,b)
            (same if a==b else mixed).append(rec)
        same.sort(key=lambda row:token("agree-sample-2027|"+"|".join(row[1])))
        entries.extend(mixed+same[:12])
    entries.sort(key=lambda row:token("judge-c-v1|"+row[0]+"|"+"|".join(row[1])))
    info=[]
    for i,(module,keys,aid,a,b) in enumerate(entries):
        cid=token("judge-c-v1|"+module+"|"+"|".join(keys))[:14]
        targets=list((ROOT/module/"private/packets/a").glob("*/"+aid+".json"))
        assert len(targets)==1
        original=read(targets[0]); imagepath=targets[0].parent/original["evidence"]
        batch=HERE/"private/packets/c"/token("judge-c-shard-"+str(i//8))[:14]
        batch.mkdir(exist_ok=True,parents=True)
        (batch/f"{cid}.jpg").write_bytes(imagepath.read_bytes())
        write(batch/f"{cid}.json",{"id":cid,"task":original["task"],"reminder":original["reminder"],"evidence":cid+".jpg"})
        info.append({"module":module,"keys":list(keys),"id":cid,"a":a,"b":b})
    for batch in sorted((HERE/"private/packets/c").iterdir()):
        cards=[read(p) for p in sorted(batch.glob("*.json")) if p.name not in ("index.json","READY.json")]
        write(batch/"index.json",cards)
        for start in range(0,len(cards),4):
            group=cards[start:start+4]
            sheet=Image.new("RGB",(1600,282*len(group)),"white");draw=ImageDraw.Draw(sheet)
            for y,r in enumerate(group):
                with Image.open(batch/r["evidence"]) as pic:
                    for n in range(4):
                        x=(n%2)*448;top=(n//2)*255
                        sheet.paste(pic.crop((x,top,x+448,top+248)).resize((400,221)),(400*n,282*y))
                text=r["id"]+"   "+r["task"]+"   "+r["reminder"]
                draw.multiline_text((6,282*y+224),"\n".join(textwrap.wrap(text,150)),fill="black",font=ImageFont.load_default(size=17))
            sheet.save(batch/f"sheet-{start//4+1}.jpg",quality=88)
        write(batch/"READY.json",{"items":len(cards)})
    write(HERE/"adjudication_map.json",info)
    print("Blind items",len(info))

def analyze():
    votes={}
    for p in sorted((HERE/"c").glob("*.json")):
        for r in read(p):
            assert r["id"] not in votes and r["label"] in ("VALID","INVALID","UNKNOWN") and r["evidence"].strip()
            votes[r["id"]]=r
    info=read(HERE/"adjudication_map.json")
    assert set(votes)=={r["id"] for r in info}
    write(HERE/"c.json",[votes[i] for i in sorted(votes)])
    counts=defaultdict(Counter)
    adjudicated={}
    for r in info:
        m=r["module"];c=votes[r["id"]]["label"]
        if r["a"]==r["b"]:
            counts[m]["agreement_controls"]+=1
            counts[m]["controls_confirmed"]+=int(c==r["a"])
        else:
            result=c if c in (r["a"],r["b"]) else "DISPUTED"
            counts[m]["original_disputes"]+=1
            counts[m]["resolves_to_"+result]+=1
            for key in r["keys"]:
                adjudicated[m,key]=result
    sensitivity=defaultdict(Counter)
    for module in ("prospective","defer"):
        label_dir=HERE if module=="prospective" else ROOT/module/"judgments"
        m=mappings(module)
        a={r["id"]:r["label"] for r in read(label_dir/"a.json")}
        b={r["id"]:r["label"] for r in read(label_dir/"b.json")}
        gold={}
        for keys,aid in m["a"].items():
            for k in keys:
                gold[k]=a[aid] if a[aid]==b[m["b"][keys]] else adjudicated[module,k]
        if module=="prospective":
            for path in (ROOT/module/"records").glob("*.json"):
                row=read(path)
                for opp in row["opportunities"]:
                    k=row["id"]+"_"+str(opp["delay_s"])
                    for arm,r in opp["arms"].items():
                        if r["decision"]=="send":
                            sensitivity[f"prospective_{arm}"][gold[k]]+=1
        else:
            for r in read(ROOT/module/"endpoint_ledger.json"):
                if r["first_clear_s"] is not None and r["dt"]==r["first_clear_s"]:
                    sensitivity["defer_first_clear"][gold[r["key"]]]+=1
    write(HERE/"adjudication_results.json",{"counts":dict(counts),"sensitivity":dict(sensitivity)})
    print(dict(counts))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","analyze"));args=parser.parse_args()
    (prepare if args.action=="prepare" else analyze)()
