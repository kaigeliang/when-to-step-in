"""Replay the second frozen verifier on the same causal inputs and original candidate clocks."""
import argparse
import json
from pathlib import Path
import string
import time
from PIL import Image
import mlx.core as mx
from mlx_vlm import load
from measure import ROOT, DIRECT, Model, images, read, save, sha


class Secondary(Model):
    def __init__(self,path):
        cfg=read(ROOT/"secondary_model.json")
        assert sha(path/"model.safetensors")==cfg["files"]["model.safetensors"]["sha256"]
        mx.set_default_device(mx.gpu)
        self.model,self.proc=load(str(path))
        video_size=read(path/"preprocessor_config.json")["video_sampling"]["video_size"]
        self.proc.image_processor.size=video_size
        self.proc.image_processor.do_image_splitting=False
        self.config=read(path/"config.json")
        tokens=[self.proc.tokenizer.encode(c,add_special_tokens=False) for c in string.ascii_uppercase[:4]]
        assert all(len(v)==1 for v in tokens),tokens
        self.letters=[v[0] for v in tokens]
        self.warmup=self.predict("Select one letter A or B.",[Image.new("RGB",(320,180),(75,75,75))]*4,2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",action="store_true");parser.add_argument("--model",type=Path,default=ROOT/"private/secondary-model")
    args=parser.parse_args()
    if args.wait:
        while not (ROOT/"model_complete.json").is_file():time.sleep(5)
    seal=read(ROOT/"model_complete.json")
    model=Secondary(args.model)
    out=ROOT/"secondary";out.mkdir(exist_ok=True)
    for key,hashval in sorted(seal["records"].items()):
        path=ROOT/"decisions"/(key+".json");assert sha(path)==hashval
        target=out/(key+".json")
        if target.exists():continue
        p=read(ROOT/"proposals"/(key+".json"));d=read(path)
        prompt="Task: "+p["task"]+"\nReminder: "+p["candidate"]+"\nFour chronologically ordered images. "+DIRECT
        ops=[]
        for o in d["opportunities"]:
            pred=model.predict(prompt,images(o["frames"]),4)
            finish=o["start_s"]+pred["service_s"]
            ops.append({"delay_s":o["delay_s"],"frames_sha256":[f["sha256"] for f in o["frames"]],"prediction":pred,
                        "start_s":o["start_s"],"finish_s":finish,"deadline_s":o["display_s"],
                        "decision":"timeout" if finish>o["display_s"] else "send" if pred["choice"]=="A" else "withhold"})
        save(target,{"id":key,"opportunities":ops})
        if p["ordinal"]==6:print(key,flush=True)
    files=sorted(out.glob("*.json"));assert len(files)==len(seal["records"])
    save(ROOT/"secondary_complete.json",{"n_proposals":len(files),"n_calls":len(files)*2,"warmup":model.warmup,
         "protocol_sha256":sha(ROOT/"secondary_protocol.md"),"script_sha256":sha(Path(__file__)),
         "model":read(ROOT/"secondary_model.json")["revision"],"frame_preprocessing":"512 longest edge, four unsplit frames","records":{p.stem:sha(p) for p in files}})


if __name__=="__main__":main()
