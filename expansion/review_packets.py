"""Release per-reviewer monotone visual frontiers and commit evidence-backed ratings."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import string
import sys
import textwrap

ROOT=Path(__file__).resolve().parent
RATERS="xyzuv"
STATES=("VALID","INVALID","UNKNOWN")


def read(path):
    return json.loads(path.read_text())


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".new")
    temp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    temp.replace(path)


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def raters(key):
    if (ROOT/"quarantined_videos.json").is_file() and key in read(ROOT/"quarantined_videos.json"):
        return list("uv")
    omitted=int(h("temporal-review-pair-v1|"+key),16)%3
    return [w for i,w in enumerate("xyz") if i!=omitted]


def bank():
    groups=defaultdict(list)
    for path in sorted((ROOT/"proposals").glob("*.json")):
        groups[path.stem.rsplit("__",1)[0]].append(path)
    cards={}
    for key,paths in groups.items():
        if len(paths)!=6:continue
        if (ROOT/"private/pause-breakfast").exists() and key.startswith("breakfast__"):continue
        cache=ROOT/"private/visual-bank"/(key+".json")
        if cache.is_file():
            cards[key]=read(cache);continue
        dedup={}
        for path in paths:
            r=read(path)
            for clk,frames in r["frames"].items():
                sig=h("|".join([key,r["candidate"],*(f["sha256"]+"@"+str(f["source_pts"]) for f in frames)]))[:20]
                if sig not in dedup:
                    dedup[sig]={"card":sig,"task":r["task"],"candidate":r["candidate"],"frames":frames,
                                "last_pts_s":frames[-1]["relative_pts_s"],"keys":[]}
                dedup[sig]["keys"].append(r["id"]+"@"+clk)
        unique=sorted(dedup.values(),key=lambda a:(a["last_pts_s"],a["card"]))
        save(cache,unique);cards[key]=unique
    return cards


def get_done(w):
    done={}
    for path in sorted((ROOT/"votes"/w).glob("*.json")):
        for r in read(path):
            if r["id"] in done:raise ValueError("Repeated reviewer vote "+r["id"])
            done[r["id"]]=r
    return done


def opaque(w,card):
    return h("chronological-expansion-"+w+"|"+card)[:12]


def write_view(bucket,items):
    from PIL import Image, ImageDraw, ImageFont
    try: font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf",18)
    except OSError:font=ImageFont.load_default(size=18)
    bucket.mkdir(parents=True,exist_ok=True)
    idx=[]
    for r in items:
        pic=Image.new("RGB",(1600,244),"#f5f5f5")
        for j,f in enumerate(r["frames"]):
            with Image.open(ROOT/f["path"]) as im:
                im=im.convert("RGB");im.thumbnail((397,242),Image.Resampling.LANCZOS)
                pic.paste(im,(400*j+(400-im.width)//2,(244-im.height)//2))
        pic.save(bucket/(r["id"]+".jpg"),quality=90)
        idx.append({"id":r["id"],"task":r["task"],"reminder":r["candidate"],"image":r["id"]+".jpg"})
    save(bucket/"index.json",idx)
    for i in range(0,len(idx),4):
        group=idx[i:i+4];sheet=Image.new("RGB",(1600,293*len(group)),"white");draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(group):
            with Image.open(bucket/r["image"]) as im:sheet.paste(im,(0,293*j))
            draw.multiline_text((8,293*j+246),"\n".join(textwrap.wrap(r["id"]+"    "+r["task"]+"    "+r["reminder"],151)),font=font,fill="black")
        sheet.save(bucket/f"sheet-{i//4+1}.jpg",quality=88)


def next_wave(w):
    parent=ROOT/"private/panels"/w
    done=get_done(w)
    previous=sorted(parent.glob("wave-*"))
    if previous:
        open_wave=previous[-1]
        prev=read(open_wave/"index.json")
        if any(r["id"] not in done for r in prev):
            print(open_wave);return
    cards=bank();avail=[]
    for key,items in cards.items():
        if w not in raters(key):continue
        for pos,r in enumerate(items):
            oid=opaque(w,r["card"])
            if oid not in done:
                avail.append((pos,h(w+"|"+key),dict(r,id=oid,source_key=key)))
                break
    complete=(ROOT/"proposal_complete.json").exists()
    if not avail and complete:
        print("COMPLETE",w,len(done));return
    if len(avail)<5 and not complete:
        print("WAIT",w,"for additional completed source videos");return
    # Prefer progressing open videos, then a hash order for unrelated source streams.
    avail.sort(key=lambda a:(-a[0],a[1]))
    group=[r for _,_,r in avail[:12]]
    name=f"wave-{len(previous)+1:04d}"
    write_view(parent/name,group)
    save(ROOT/"review_maps"/w/(name+".json"),[{"id":r["id"],"source_key":r["source_key"],"card":r["card"],
                      "last_pts_s":r["last_pts_s"],"keys":r["keys"]} for r in group])
    print(parent/name)


def commit(w,wave):
    out=ROOT/"votes"/w/(wave+".json")
    if out.exists():raise ValueError("Earlier votes are immutable")
    bucket=ROOT/"private/panels"/w/wave;idx=read(bucket/"index.json")
    rows=json.load(sys.stdin)
    if len(rows)!=len(idx):raise ValueError(f"Expected {len(idx)} votes, received {len(rows)}")
    votes=[]
    for item,(label,evidence) in zip(idx,rows):
        if label not in STATES or not isinstance(evidence,str) or len(evidence.strip())<5:raise ValueError("Incomplete visual vote")
        votes.append({"id":item["id"],"label":label,"evidence":evidence.strip()})
    save(out,votes)
    print("Committed",w,wave,len(votes))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("next","commit"))
    parser.add_argument("reviewer",choices=tuple(RATERS+"w"));parser.add_argument("wave",nargs="?")
    a=parser.parse_args();lock=ROOT/"private/packet-coordinator.lock";lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if a.action=="next" and a.reviewer=="w":
            for batch in sorted((ROOT/"private/panels/w").glob("wave-*")):
                if not (ROOT/"votes/w"/(batch.name+".json")).exists():
                    print(batch);break
            else:print("COMPLETE w")
        elif a.action=="next":next_wave(a.reviewer)
        else:commit(a.reviewer,a.wave)
