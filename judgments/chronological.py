"""Stage same-stream monotone review waves and audit their independent votes."""
import argparse
import csv
import hashlib
import json
import shutil
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "prospective"
PRIVATE = HERE / "private" / "chronological"
MAP = HERE / "chronological_map.json"
RATERS = ("d", "e")
STATES = ("VALID", "INVALID", "UNKNOWN")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:14]


def prepare():
    from PIL import Image, ImageDraw, ImageFont
    with (STUDY / "opportunity_reference.csv").open() as stream:
        # Only identifiers, source time, task and candidate text enter the stimulus.
        source = {r["endpoint_id"]:r for r in csv.DictReader(stream)}
    entries = defaultdict(list)
    for item in read(STUDY / "blind_mappings.json")["a"]:
        r = source[item["keys"][0]]
        assert all(source[k]["source_pts"] == r["source_pts"] for k in item["keys"])
        entries[r["video_id"]].append((float(r["latest_evidence_s"]),item,r))
    for rows in entries.values():
        rows.sort(key=lambda z:(z[0],z[1]["id"]))
    output = []
    for person in RATERS:
        for j in range(max(map(len,entries.values()))):
            wave = f"wave-{j+1:02d}"
            batch = PRIVATE / "staged" / person / wave
            batch.mkdir(parents=True,exist_ok=True)
            cards = []
            for video, rows in entries.items():
                if j >= len(rows):
                    continue
                pts, prior, r = rows[j]
                oid = digest(person + "|temporal-v1|" + prior["id"])
                pic, = (STUDY / "private/packets/a").glob("*/"+prior["id"]+".jpg")
                shutil.copyfile(pic,batch/(oid+".jpg"))
                cards.append({"id":oid,"task":r["task"],"reminder":r["candidate"],"evidence":oid+".jpg"})
                output.append({"reviewer":person,"wave":wave,"id":oid,"source":video,"last_pts_s":pts,"keys":prior["keys"]})
            cards.sort(key=lambda r:r["id"])
            write(batch / "index.json",cards)
            for start in range(0,len(cards),5):
                group=cards[start:start+5]
                sheet=Image.new("RGB",(1600,282*len(group)),"white")
                draw=ImageDraw.Draw(sheet)
                for y,card in enumerate(group):
                    with Image.open(batch/card["evidence"]) as pic:
                        for n in range(4):
                            x=(n%2)*448; top=(n//2)*255
                            sheet.paste(pic.crop((x,top,x+448,top+248)).resize((400,221)),(400*n,282*y))
                    title=card["id"]+"    "+card["task"]+"    "+card["reminder"]
                    draw.multiline_text((6,282*y+224),"\n".join(textwrap.wrap(title,145)),fill="black",font=ImageFont.load_default(size=17))
                sheet.save(batch/f"sheet-{start//5+1}.jpg",quality=88)
    write(MAP,output)
    for person in RATERS:
        (HERE/"chronological_votes"/person).mkdir(parents=True,exist_ok=True)
        release(person)


def validate(votes, ids):
    assert len(votes)==len(ids) and {r["id"] for r in votes}==set(ids)
    assert all(r["label"] in STATES and r["evidence"].strip() for r in votes)


def release(person):
    base=PRIVATE/"staged"/person
    for batch in sorted(base.glob("wave-*")):
        out=HERE/"chronological_votes"/person/(batch.name+".json")
        if out.is_file():
            validate(read(out),[r["id"] for r in read(batch/"index.json")])
            continue
        target=PRIVATE/"released"/person/batch.name
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(batch,target)
        print(target)
        return
    print("All waves complete",person)


def analyze():
    import numpy as np
    mapping=read(MAP)
    votes={}; keys=set()
    for p in RATERS:
        cohort=[r for r in mapping if r["reviewer"]==p]
        timeline=defaultdict(list)
        for r in cohort:
            timeline[r["source"]].append((r["wave"],r["last_pts_s"]))
        assert all([t for w,t in sorted(rows)]==sorted(t for w,t in rows) and len(set(w for w,t in rows))==len(rows) for rows in timeline.values())
        for wave in sorted(set(r["wave"] for r in cohort)):
            group={r["id"]:r for r in cohort if r["wave"]==wave}
            submitted=read(HERE/"chronological_votes"/p/(wave+".json"))
            validate(submitted, group)
            for row in submitted:
                ident=tuple(sorted(group[row["id"]]["keys"]));keys.add(ident)
                votes[p,ident]=row["label"]
    confusion=Counter(); gold={}
    for ids in sorted(keys):
        a,b=(votes[p,ids] for p in RATERS)
        confusion[a,b]+=1
        for k in ids:
            gold[k]=a if a==b else "DISPUTED"
    n=len(keys);agree=sum(confusion[s,s] for s in STATES)/n
    expected=sum(sum(confusion[s,t] for t in STATES)*sum(confusion[t,s] for t in STATES) for s in STATES)/n**2
    by_video=defaultdict(lambda:np.zeros(3,dtype=int)); anchors=Counter(); transit=defaultdict(Counter); arms=defaultdict(Counter)
    with (STUDY/"reference.csv").open() as source:
        orig={r["endpoint_key"]:r["reference"] for r in csv.DictReader(source)}
    common=0
    shared_transitions=Counter()
    for path in sorted((STUDY/"records").glob("*.json")):
        r=read(path);vid=r["video_id"];i=r["id"];v=by_video[vid]
        label=gold[i+"_trigger"];anchors[label]+=1
        if label=="VALID":
            v[0]+=1;common+=int(orig[i+"_trigger"]=="VALID")
        for j,opp in enumerate(r["opportunities"],1):
            state=gold[i+"_"+str(opp["delay_s"])]
            if label=="VALID":
                v[j]+=int(state=="INVALID");transit[str(opp["delay_s"])][state]+=1
                endpoint=i+"_"+str(opp["delay_s"])
                if orig[i+"_trigger"]=="VALID" and orig[endpoint]==state=="INVALID":
                    shared_transitions[str(opp["delay_s"])]+=1
            for name,arm in opp["arms"].items():
                if arm["decision"]=="send":
                    arms[name][state]+=1
    arr=np.array(list(by_video.values()));rng=np.random.default_rng(20261202)
    boot=rng.multinomial(len(arr),np.ones(len(arr))/len(arr),size=10000)@arr
    boot=boot[boot[:,0]>0]
    ci=lambda num:np.quantile(num/boot[:,0],[.025,.975]).tolist()
    write(HERE/"chronological_results.json",{"n_cards":n,"n_endpoints":len(gold),"agreement":agree,"kappa":(agree-expected)/(1-expected),"anchor":anchors,"shared_valid_anchor":common,"both_pairs_valid_to_invalid":shared_transitions,"n_contributing_videos":int(sum(arr[:,0]>0)),"anchor_transitions":dict(transit),"expiry_ci":{"4":ci(boot[:,1]),"12":ci(boot[:,2]),"12_minus_4":ci(boot[:,2]-boot[:,1])},"sends":dict(arms),"original_reference_equal":sum(orig[k]==v for k,v in gold.items()),"reference":gold})
    print(n,anchors,dict(transit),dict(arms))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","release","analyze"))
    parser.add_argument("person",choices=RATERS,nargs="?")
    args=parser.parse_args()
    if args.action=="prepare": prepare()
    elif args.action=="release": release(args.person)
    else: analyze()
