"""Post-hoc matched coverage on opportunities both models completed by deadline."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(727)
with (ROOT / "reference.csv").open() as f:
    reference = {r["endpoint_id"]: r for r in csv.DictReader(f)}
groups = {}
for path in sorted((ROOT / "decisions").glob("*.json")):
    primary = json.loads(path.read_text())
    secondary = json.loads((ROOT / "secondary" / path.name).read_text())
    for q, s in zip(primary["opportunities"], secondary["opportunities"]):
        assert q["delay_s"] == s["delay_s"]
        if "timeout" in (q["arms"]["latest_direct"]["decision"], s["decision"]):
            continue
        ident = primary["id"] + "@" + str(q["delay_s"])
        r = reference[ident]
        groups.setdefault((r["source"], q["delay_s"]), []).append((
            r["video_id"], hashlib.sha256(ident.encode()).hexdigest(),
            q["latest"]["relative_option_scores"][0], s["prediction"]["relative_option_scores"][0],
            r["reference"]))

out = {}
for scope, sources in [("first_person", ["HoloAssist", "gtea"]), ("transfer", ["breakfast"])]:
    tally = np.zeros((5001, 3, 2, 4), dtype=int)
    for source in sources:
        videos = sorted({r["video_id"] for r in reference.values() if r["source"] == source})
        weights = rng.multinomial(len(videos), np.full(len(videos), 1/len(videos)),size=5000)
        weights = np.vstack([np.ones(len(videos), dtype=int), weights])
        for delay in (4,12):
            rows = groups[source,delay]
            for model in (0,1):
                seq = sorted(rows,key=lambda r:(-r[2+model],r[1]))
                w = weights[:,[videos.index(r[0]) for r in seq]]
                end = w.cumsum(axis=1)
                labels = np.array([r[-1] for r in seq])
                for j, frac in enumerate((.1,.25,.5)):
                    quota = np.floor(end[:,-1]*frac).astype(int)
                    kept = np.clip(quota[:,None]-end+w,0,w)
                    for k, state in enumerate(("VALID","INVALID","UNKNOWN","DISPUTED")):
                        tally[:,j,model,k] += kept[:,labels==state].sum(axis=1)
    out[scope] = {}
    for j, frac in enumerate((.1,.25,.5)):
        a = tally[:,j]
        total = a[:,0].sum(axis=1)
        assert np.array_equal(total,a[:,1].sum(axis=1))
        delta = 100*(a[:,1,0]-a[:,0,0])/total
        out[scope][str(frac)] = dict(sends=int(total[0]),qwen=a[0,0].tolist(),smol=a[0,1].tolist(),
            valid_delta_pp=float(delta[0]),ci95=np.quantile(delta[1:],[.025,.975]).tolist())
    out[scope]["common_on_time"] = sum(len(v) for (s,h),v in groups.items() if s in sources)
(ROOT/"matched_gates.json").write_text(json.dumps(out,indent=2)+"\n")
