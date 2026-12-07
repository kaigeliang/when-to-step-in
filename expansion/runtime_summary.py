"""Summarize observed, synchronized policy service on the common execution host."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())


def main():
    values=defaultdict(lambda:defaultdict(list))
    for f in sorted((ROOT/"proposals").glob("*.json")):
        proposal=read(f);direct=read(ROOT/"decisions"/f.name);alternative=read(ROOT/"secondary"/f.name)
        for group in ("all",proposal["source"]):
            v=values[group];v["qwen_proposal"].append(proposal["proposal"]["service_s"])
            v["qwen_trigger"].append(direct["trigger_direct"]["service_s"])
            for o in direct["opportunities"]:
                v["qwen_latest"].append(o["latest"]["service_s"])
                v["latest_evidence_age_at_display"].append(o["display_s"]-o["frames"][-1]["relative_pts_s"])
                v["motion"].append(o["motion_s"])
            for o in alternative["opportunities"]:v["smol_latest"].append(o["prediction"]["service_s"])
    out={}
    for group,v in values.items():
        out[group]={k:{"n":len(z),"median_s":float(np.median(z)),"p95_s":float(np.quantile(z,.95)),"total_s":float(sum(z))} for k,z in v.items()}
    (ROOT/"runtime_summary.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":main()
