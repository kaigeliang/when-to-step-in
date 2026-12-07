"""Run causal task-conditioned proposals and paired delivery policies on the expansion."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import string
import time

import av
import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent/"prospective/private/model"
WEIGHTS = "636982419c940321ac0f7793dc9dc3575a4ee4843a6b167b2e8c3d3cd25dacf4"
DIRECT = ("Should this exact reminder be delivered now? A. Still applicable and helpful. "
          "B. Already completed or now inapplicable. C. Cannot tell from these observations. "
          "D. Wrong or unrelated. Answer with one letter.")
DOMAINS = ("gtea", "external", "holo")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pathkey(row):
    return row["source"]+"__"+row["video_id"]


class Video:
    def __init__(self, domain, row):
        self.video = pathkey(row)
        self.breakfast = row["source"]=="breakfast"
        path = ROOT/domain/(row.get("media_path") or row["path"])
        assert sha(path) == row["sha256"], path
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.start = self.stream.start_time or 0
        self.tb = self.stream.time_base
        self.duration = float(self.stream.duration*self.tb) if self.stream.duration else self.container.duration/1e6
        assert abs(self.duration-row["duration_s"]) < max(.15, .00001*self.duration), (self.duration,row["duration_s"])
        self.cache = {}

    def frame(self, tick):
        if tick in self.cache:
            return self.cache[tick]
        target = Fraction(tick,5)
        preroll = math.ceil(1/self.tb) if self.breakfast else 0
        offset = max(self.start,self.start+math.floor(target/self.tb)-preroll)
        self.container.seek(offset,stream=self.stream,any_frame=False,backward=True)
        best = None
        for f in self.container.decode(self.stream):
            stamp = f.dts if self.breakfast else f.pts
            if stamp is None:
                continue
            if (stamp-self.start)*f.time_base>target:
                break
            best=f
        if best is None:
            raise ValueError(f"No causal frame for {self.video} at {target}")
        best_stamp=best.dts if self.breakfast else best.pts
        actual = (best_stamp-self.start)*best.time_base
        assert 0 <= target-actual < Fraction(1,2),(self.video,tick,actual)
        path = ROOT/"private/frames"/self.video/(str(tick)+".jpg")
        if not path.is_file():
            path.parent.mkdir(parents=True,exist_ok=True)
            pic=best.to_image().convert("RGB");pic.thumbnail((640,480),Image.Resampling.LANCZOS)
            pic.save(path,quality=91)
        meta={"tick":tick,"source_pts":best_stamp,"raw_frame_pts":best.pts,"timestamp_basis":"ffmpeg_best_effort_via_decoded_dts" if self.breakfast else "frame_pts","time_base":str(best.time_base),"start_pts":self.start,
              "relative_pts_s":float(actual),"path":path.relative_to(ROOT).as_posix(),"sha256":sha(path)}
        self.cache[tick]=meta
        return meta

    def sample(self,clock):
        return [self.frame(math.floor((clock-k)*5+1e-7)) for k in (3,2,1,0)]


def images(frames):
    result=[]
    for f in frames:
        with Image.open(ROOT/f["path"]) as pic:
            img=pic.convert("RGB");img.thumbnail((448,448),Image.Resampling.LANCZOS);result.append(img)
    return result


class Model:
    def __init__(self,path):
        assert sha(path/"model.safetensors")==WEIGHTS
        mx.set_default_device(mx.gpu)
        self.model,self.proc=load(str(path))
        self.model.vision_tower.set_dtype(mx.bfloat16)
        self.config=read(path/"config.json")
        tokens=[self.proc.tokenizer.encode(c,add_special_tokens=False) for c in string.ascii_uppercase]
        assert all(len(v)==1 for v in tokens)
        self.letters=[v[0] for v in tokens]
        self.predict("Select letter A or B.",[Image.new("RGB",(320,180),(75,75,75))]*4,2)

    def predict(self,prompt,imgs,count):
        assert 2<=count<=26
        t=time.perf_counter()
        chat=apply_chat_template(self.proc,self.config,prompt,num_images=len(imgs))
        result=generate(self.model,self.proc,prompt=chat,image=imgs,max_tokens=1,temperature=0.0,verbose=False)
        lp=mx.array(result.logprobs).reshape(-1)
        probs=mx.softmax(lp[mx.array(self.letters[:count])].astype(mx.float32)).tolist()
        assert np.all(np.isfinite(probs))
        return {"choice":string.ascii_uppercase[int(np.argmax(probs))],"relative_option_scores":probs,
                "input_tokens":result.prompt_tokens,"service_s":time.perf_counter()-t}


def propose(model,src,row,terms,j):
    t0=4+(src.duration-21)*j/7
    all_frames=src.sample(t0)
    options="\n".join(f"{letter}. {term}" for letter,term in zip(string.ascii_uppercase,terms))
    prompt=("Task: "+row["task"]+"\nFour chronological images. Choose the ONE instruction below that is most "
            "appropriate as an unfinished action to remind the user about NOW. Use only the current visual evidence. "
            "Output only its letter.\n"+options)
    out=model.predict(prompt,images(all_frames),len(terms))
    return {"id":f"{pathkey(row)}__{j}","source":row["source"],"video_id":row["video_id"],"task":row["task"],
            "participant":row.get("participant") or row.get("participant_id"),"media_sha256":row["sha256"],
            "duration_s":src.duration,"trigger_s":t0,"ordinal":j,"candidate":terms[string.ascii_uppercase.index(out["choice"])],
            "options":terms,"proposal":out,"frames":{"trigger":all_frames,"4":src.sample(t0+4),"12":src.sample(t0+12)}}


def check(model,src,r):
    t0=r["trigger_s"];ready=t0+r["proposal"]["service_s"]
    prompt="Task: "+r["task"]+"\nReminder: "+r["candidate"]+"\nFour chronologically ordered images. "+DIRECT
    trigger=r["frames"]["trigger"]
    xt=images(trigger)
    trig=model.predict(prompt,xt,4)
    out=[]
    for h in (4,12):
        deadline=t0+h;start=max(ready,deadline-2)
        if start>src.duration:
            raise ValueError("Service extends past the available evidence stream")
        current=src.sample(start); xc=images(current)
        tic=time.perf_counter()
        one=np.asarray(xt[-1].resize((64,36)),dtype=np.float32);two=np.asarray(xc[-1].resize((64,36)),dtype=np.float32)
        motion=float(np.mean(np.abs(one-two))/255); motion_s=time.perf_counter()-tic
        latest=model.predict(prompt,xc,4)
        arms={}
        for name,wants,finish in (("send_all",True,ready),("ttl",h<=8,ready),("motion",motion<=.10,start+motion_s),
                                  ("trigger_direct",trig["choice"]=="A",start+trig["service_s"]),
                                  ("latest_direct",latest["choice"]=="A",start+latest["service_s"])):
            arms[name]={"decision":("timeout" if finish>deadline else "send" if wants else "withhold"),"finish_s":finish}
        out.append({"delay_s":h,"display_s":deadline,"start_s":start,"frames":current,"motion":motion,
                    "motion_s":motion_s,"latest":latest,"arms":arms})
    return {"id":r["id"],"ready_s":ready,"trigger_direct":trig,"opportunities":out}


def step(model,stage,domain):
    folder=ROOT/domain
    if domain=="external" and (ROOT/"private/pause-breakfast").exists():return False
    if not (folder/"manifest.jsonl").exists() or not (folder/"vocabulary.json").exists():
        return False
    vocab=read(folder/"vocabulary.json")
    rows=[json.loads(x) for x in (folder/"manifest.jsonl").read_text().splitlines() if x.strip()]
    for row in rows:
        if row["duration_s"]<=21:continue
        key=pathkey(row)
        pending=[]
        for j in range(1,7):
            ident=f"{key}__{j}.json"
            if (ROOT/("proposals" if stage=="propose" else "decisions")/ident).exists():continue
            if stage=="check" and not (ROOT/"proposals"/ident).exists():continue
            pending.append((j,ident))
        if not pending:continue
        src=Video(domain,row)
        try:
            for j,ident in pending:
                if stage=="propose":save(ROOT/"proposals"/ident,propose(model,src,row,vocab[row["task"]],j))
                else:save(ROOT/"decisions"/ident,check(model,src,read(ROOT/"proposals"/ident)))
        finally:
            src.container.close()
        print(stage,domain,key,len(pending),flush=True)
        return True
    return False


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--goal-videos",type=int,required=True,help="Final number of eligible source recordings")
    parser.add_argument("--stage",choices=("all","propose","check"),default="all")
    args=parser.parse_args()
    model=Model(args.model)
    for stage in (("propose","check") if args.stage=="all" else (args.stage,)):
        target=ROOT/("proposals" if stage=="propose" else "decisions")
        while len(list(target.glob("*.json"))) < 6*args.goal_videos:
            progress=False
            for domain in DOMAINS:
                if step(model,stage,domain): progress=True
            if not progress:time.sleep(3)
