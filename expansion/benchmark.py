"""Build the expansion tables; score complete external predictions on fixed delivery clocks."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOMAINS = ("holo", "gtea", "external")
LABELS = ("VALID","INVALID","UNKNOWN","DISPUTED")
POLICIES = ("send_all","ttl","motion","trigger_direct","latest_direct")
BASELINE_EVIDENCE = {
    "send_all": "none", "ttl": "none", "motion": "latest",
    "trigger_direct": "trigger", "latest_direct": "latest", "smolvlm2_latest": "latest",
}


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    text = json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+"\n"
    path.write_text(text)


def csv_write(path,rows):
    with path.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def csv_read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def metadata():
    by_key={};exclude=[];all_records=[]
    for domain in DOMAINS:
        folder=HERE/domain
        for line in (folder/"manifest.jsonl").read_text().splitlines():
            rec=json.loads(line)
            key=rec["source"]+"__"+rec["video_id"]
            if key in by_key:raise ValueError("Nonunique recording "+key)
            all_records.append(rec)
            if rec["duration_s"]<=21:exclude.append({"source":rec["source"],"video_id":rec["video_id"],"duration_s":rec["duration_s"],"reason":"Duration <=21 s"});continue
            by_key[key]=rec
    assert len(set(r["sha256"] for r in all_records))==len(all_records)
    return by_key,exclude


def accepted_pairs():
    mapping={};by_reviewer={}
    quarantined=set(read(HERE/"quarantined_videos.json"))
    for w in "xyzuv":
        maps={p.name:p for p in (HERE/"review_maps"/w).glob("*.json")}
        votes={p.name:p for p in (HERE/"votes"/w).glob("*.json")}
        if set(maps)!=set(votes): raise ValueError(f"Incomplete review stream {w}")
        last={};n=0
        for file in sorted(votes):
            assigned=read(maps[file]);actual=read(votes[file])
            assert len(actual)==len(assigned) and len(set(r["source_key"] for r in assigned))==len(assigned)
            for a,v in zip(assigned,actual):
                key=a["source_key"]; omitted=int(hashlib.sha256(("temporal-review-pair-v1|"+key).encode()).hexdigest(),16)%3
                assert a["id"]==v["id"] and v["label"] in LABELS[:3] and v["evidence"].strip()
                if key in quarantined and w in "xyz":
                    continue  # Retain early, retired-clock votes in their raw files.
                assert (w in "uv" and key in quarantined) or (w in "xyz" and key not in quarantined and w!="xyz"[omitted])
                assert a["last_pts_s"]>=last.get(key,-1)
                last[key]=a["last_pts_s"];n+=1
                for k in a["keys"]:
                    if w in mapping.setdefault(k,{}):raise ValueError("Duplicate reference vote "+k)
                    mapping[k][w]=(a["id"],v["label"],a["card"])
        by_reviewer[w]=n
    result={}
    for key,value in mapping.items():
        assert len(value)==2
        a,b=sorted(value)
        aid,al,sig=value[a];bid,bl,bsig=value[b]
        assert sig==bsig
        result[key]={"visual_card":sig,"rater_1":a,"vote_id_1":aid,"vote_1":al,"rater_2":b,"vote_id_2":bid,"vote_2":bl,
                     "reference":al if al==bl else "DISPUTED"}
    return result,by_reviewer


def frameinfo(frames,t):
    assert all(0<=f["relative_pts_s"]<=f["tick"]/5+1e-6<=t+1e-5 for f in frames)
    assert len(frames)==4 and len({f["source_pts"] for f in frames})==4
    return {"source_pts":" ".join(str(f["source_pts"]) for f in frames),"frame_ticks":" ".join(str(f["tick"]) for f in frames),
            "time_base":frames[-1]["time_base"],"start_pts":frames[-1]["start_pts"],"last_evidence_s":frames[-1]["relative_pts_s"]}


def build(reference_only=False):
    media,exclusions=metadata()
    gold,reviewers=accepted_pairs()
    refs=[];inputs=[];predictions=[]
    expected={v+"__"+str(j) for v in media for j in range(1,7)}
    folders=("proposals",) if reference_only else ("proposals","decisions","secondary")
    for folder in folders:
        if {p.stem for p in (HERE/folder).glob("*.json")}!=expected:raise ValueError("Incomplete or unmatched "+folder)
    assert set(gold)=={i+"@"+h for i in expected for h in ("trigger","4","12")}
    for ident in sorted(expected):
        p=read(HERE/"proposals"/(ident+".json"));r=media[ident.rsplit("__",1)[0]]
        assert p["id"]==ident and p["media_sha256"]==r["sha256"] and p["proposal"]["service_s"]>0
        assert p["options"][ord(p["proposal"]["choice"])-65]==p["candidate"]
        assert len(set(p["options"]))==len(p["options"]) and p["proposal"]["choice"]==chr(65+int(np.argmax(p["proposal"]["relative_option_scores"])))
        t0=p["trigger_s"];assert abs(t0-(4+(p["duration_s"]-21)*p["ordinal"]/7))<1e-6
        info={"candidate_id":ident,"source":p["source"],"video_id":p["video_id"],"participant":p.get("participant") or "",
              "task":p["task"],"candidate":p["candidate"],"trigger_s":t0}
        for clock in ("trigger","4","12"):
            eid=ident+"@"+clock;t=t0 if clock=="trigger" else t0+int(clock)
            identity=[ident.rsplit("__",1)[0],p["candidate"],*(f["sha256"]+"@"+str(f["source_pts"]) for f in p["frames"][clock])]
            assert hashlib.sha256("|".join(identity).encode()).hexdigest()[:20]==gold[eid]["visual_card"],eid
            refs.append({"endpoint_id":eid,**info,"clock":clock,"assessment_s":t,**frameinfo(p["frames"][clock],t),**gold[eid]})
        if reference_only:continue
        d=read(HERE/"decisions"/(ident+".json"))
        assert d["id"]==ident and abs(d["ready_s"]-t0-p["proposal"]["service_s"])<1e-6
        assert {o["delay_s"] for o in d["opportunities"]}=={4,12}
        sec=read(HERE/"secondary"/(ident+".json"))
        assert sec["id"]==ident and len(sec["opportunities"])==2
        secops={r["delay_s"]:r for r in sec["opportunities"]}
        for o in d["opportunities"]:
            h=o["delay_s"];eid=ident+"@"+str(h);start=o["start_s"];deadline=t0+h;finfo=frameinfo(o["frames"],start)
            assert abs(deadline-o["display_s"])<1e-6 and abs(start-max(d["ready_s"],deadline-2))<1e-6 and set(o["arms"])==set(POLICIES)
            inputs.append({"opportunity_id":eid,**info,"delay_s":h,"ready_s":d["ready_s"],"check_start_s":start,"deadline_s":deadline,**finfo})
            for arm in POLICIES:
                result=o["arms"][arm];finish=result["finish_s"]
                if arm=="send_all":wants,service,base=True,0,d["ready_s"]
                elif arm=="ttl":wants,service,base=h<=8,0,d["ready_s"]
                elif arm=="motion":wants,service,base=o["motion"]<=.10,o["motion_s"],start
                else:
                    v=d["trigger_direct"] if arm=="trigger_direct" else o["latest"]
                    wants,service,base=v["choice"]=="A",v["service_s"],start
                    assert v["choice"]==chr(65+int(np.argmax(v["relative_option_scores"])))
                assert abs(finish-(base+service))<1e-6
                expected_decision="timeout" if finish>deadline else "send" if wants else "withhold"
                assert expected_decision==result["decision"]
                predictions.append({"opportunity_id":eid, "policy":arm, "decision":expected_decision,
                                    "evidence_mode":BASELINE_EVIDENCE[arm], "start_s":base, "finish_s":finish})
            s=secops[h];v=s["prediction"];finish=s["finish_s"]
            assert len(v["relative_option_scores"])==4 and v["choice"]==chr(65+int(np.argmax(v["relative_option_scores"])))
            assert s["frames_sha256"]==[f["sha256"] for f in o["frames"]] and abs(s["start_s"]-start)<1e-6
            assert abs(finish-start-v["service_s"])<1e-6 and v["service_s"]>0
            action="timeout" if finish>deadline else "send" if v["choice"]=="A" else "withhold"
            assert action==s["decision"]
            predictions.append({"opportunity_id":eid, "policy":"smolvlm2_latest", "decision":action,
                                "evidence_mode":BASELINE_EVIDENCE["smolvlm2_latest"], "start_s":start, "finish_s":finish})
    csv_write(HERE/"reference.csv",refs)
    if reference_only:return refs,[],[]
    csv_write(HERE/"opportunities.csv",inputs);csv_write(HERE/"baseline_predictions.csv",predictions)
    save(HERE/"eligibility.json",{"eligible_videos":len(media),"excluded":exclusions,"candidates":len(expected),"opportunities":len(inputs),
                                "endpoints":len(refs),"unique_cards":len({r["visual_card"] for r in refs}),"visual_votes_by_reviewer":reviewers})
    return refs,inputs,predictions


def boot_config(rows,group):
    # For participant sensitivity, an unidentified HoloAssist recording is never treated as a person.
    units=defaultdict(set)
    for r in rows:
        unit=r["video_id"] if group=="video" else r["participant"]
        if not unit:raise ValueError("Unidentified participant")
        units[r["source"]].add(unit)
    keys=[];parts=[]
    rng=np.random.default_rng(20261203)
    for source,ids in sorted(units.items()):
        n=len(ids);keys.extend((source,i) for i in sorted(ids))
        parts.append(rng.multinomial(n,np.ones(n)/n,size=5000))
    return keys,np.concatenate(parts,axis=1)


def estimate(num,den,weights):
    total=float(den.sum());numer=float(num.sum())
    bd=weights@den;bn=weights@num;ok=bd>0
    return {"point":numer/total if total else None,"ci95":np.quantile(bn[ok]/bd[ok],[.025,.975]).tolist() if ok.any() else None,
            "n_defined_resamples":int(ok.sum()),"numerator":int(numer),"denominator":int(total)}


def stats(refs,opps,preds,group="video"):
    keys,w=boot_config(opps,group);index={k:i for i,k in enumerate(keys)}
    def unit(r):return index[r["source"],r["video_id"] if group=="video" else r["participant"]]
    reference={r["endpoint_id"]:r for r in refs};opmap={r["opportunity_id"]:r for r in opps}
    anchored=np.zeros((len(keys),3),dtype=int)
    trans={h:Counter() for h in ("4","12")};anchor=Counter()
    for r in refs:
        if r["clock"]!="trigger":continue
        a=r["reference"];anchor[a]+=1
        if a=="VALID":
            c=anchored[unit(r)];c[0]+=1
            for j,h in enumerate(("4","12"),1):
                state=reference[r["candidate_id"]+"@"+h]["reference"];trans[h][state]+=1;c[j]+=state=="INVALID"
    cards={r["visual_card"]:r for r in refs}
    agreed=sum(r["vote_1"]==r["vote_2"] for r in cards.values())
    pair_groups=defaultdict(Counter)
    for r in cards.values():
        pair_groups[r["rater_1"]+"-"+r["rater_2"]][r["vote_1"],r["vote_2"]]+=1
    agreement_by_pair={}
    for pair,table in sorted(pair_groups.items()):
        n=sum(table.values());agree=sum(table[v,v] for v in LABELS[:3])/n
        pe=sum(sum(table[a,t] for t in LABELS[:3])*sum(table[t,a] for t in LABELS[:3]) for a in LABELS[:3])/n**2
        agreement_by_pair[pair]={"n_unique_cards":n,"raw_agreement":agree,"cohen_kappa":(agree-pe)/(1-pe) if pe<1 else None}
    results={};armvec={}
    for name in sorted({r["policy"] for r in preds}):
        items=[r for r in preds if r["policy"]==name]; counts=Counter()
        uv=np.zeros((len(keys),7),dtype=int)
        for row in items:
            eid=row["opportunity_id"];decision=row["decision"];state=reference[eid]["reference"]
            counts[state if decision=="send" else decision]+=1;c=uv[unit(opmap[eid])]
            c[0]+=1
            if decision=="send":
                c[1+LABELS.index(state)]+=1
                c[5]+=1
            if decision=="timeout":c[6]+=1
        armvec[name]=uv
        results[name]={"counts":dict(counts),"valid_per_opportunity":estimate(uv[:,1],uv[:,0],w),
                       "invalid_per_opportunity":estimate(uv[:,2],uv[:,0],w),
                       "joint_unknown_per_opportunity":estimate(uv[:,3],uv[:,0],w),
                       "disputed_per_opportunity":estimate(uv[:,4],uv[:,0],w),
                       "send_coverage":estimate(uv[:,5],uv[:,0],w),
                       "timeout_per_opportunity":estimate(uv[:,6],uv[:,0],w),
                       "known_send_error":estimate(uv[:,2],uv[:,1]+uv[:,2],w)}
    paired={}
    if {"latest_direct","trigger_direct"}<=set(armvec):
        a=armvec["latest_direct"];b=armvec["trigger_direct"];assert np.array_equal(a[:,0],b[:,0])
        paired={name:estimate(a[:,j]-b[:,j],a[:,0],w) for j,name in ((1,"valid_delta_per_opportunity"),(2,"invalid_delta_per_opportunity"))}
    alt={}
    if {"latest_direct","smolvlm2_latest"}<=set(armvec):
        a=armvec["smolvlm2_latest"];b=armvec["latest_direct"];assert np.array_equal(a[:,0],b[:,0])
        alt={name:estimate(a[:,j]-b[:,j],a[:,0],w) for j,name in ((1,"valid_delta_per_opportunity"),(2,"invalid_delta_per_opportunity"))}
    return {"n_videos":len({(r["source"],r["video_id"]) for r in refs}),"n_tasks":len({(r["source"],r["task"]) for r in refs}),
            "n_unique_candidate_texts":len({r["candidate"] for r in refs}),"n_candidates":sum(anchor.values()),
            "n_opportunities":len(opps),"anchor_states":dict(anchor),"valid_anchor_transitions":{h:dict(c) for h,c in trans.items()},
            "expiry4":estimate(anchored[:,1],anchored[:,0],w),"expiry12":estimate(anchored[:,2],anchored[:,0],w),
            "expiry_12_minus_4":estimate(anchored[:,2]-anchored[:,1],anchored[:,0],w),
            "n_bootstrap_clusters":len(keys),"n_valid_anchor_clusters":int((anchored[:,0]>0).sum()),
            "agree_unique_cards":[agreed,len(cards)],"agreement_by_reviewer_pair":agreement_by_pair,"policies":results,"paired_latest_minus_trigger":paired,"paired_smol_minus_qwen_latest":alt}


def sliced(refs,opps,preds):
    scopes={"all":set(r["source"] for r in refs),"egocentric":{"HoloAssist","gtea"}}
    scopes.update({r["source"]:{r["source"]} for r in refs})
    out={}
    for name,sources in scopes.items():
        rr=[r for r in refs if r["source"] in sources];oo=[r for r in opps if r["source"] in sources]
        ids={r["opportunity_id"] for r in oo};pp=[p for p in preds if p["opportunity_id"] in ids]
        out[name]=stats(rr,oo,pp)
        bydelay={}
        for h in (4,12):
            timed=[r for r in oo if int(r["delay_s"])==h]
            timed_ids={r["opportunity_id"] for r in timed}
            summary=stats(rr,timed,[p for p in pp if p["opportunity_id"] in timed_ids])
            bydelay[str(h)]={"n_opportunities":len(timed),"policies":summary["policies"],
                              "paired_latest_minus_trigger":summary["paired_latest_minus_trigger"],"paired_smol_minus_qwen_latest":summary["paired_smol_minus_qwen_latest"]}
        out[name]["by_delay"]=bydelay
        if all(r["participant"] for r in rr):out[name]["participant_cluster_sensitivity"]=stats(rr,oo,pp,"participant")
    return out


def submission_time(row, field):
    try:
        value = float(row.get(field))
    except (TypeError, ValueError):
        raise ValueError(f"{row['opportunity_id']}: expected a finite {field}") from None
    if not np.isfinite(value):
        raise ValueError(f"{row['opportunity_id']}: expected a finite {field}")
    return value


def checked_action(row, opportunity):
    """Validate the caller's declared evidence and replay clocks, then charge the deadline."""
    ident = row["opportunity_id"]
    decision = row.get("decision")
    if decision not in ("send", "withhold", "timeout"):
        raise ValueError(f"{ident}: invalid decision")
    mode = row.get("evidence_mode")
    if mode not in ("none", "trigger", "latest", "custom"):
        raise ValueError(f"{ident}: invalid or missing evidence_mode")

    earliest = float(opportunity["ready_s"])
    if mode == "custom":
        latest_used = submission_time(row, "latest_used_s")
        if latest_used < 0:
            raise ValueError(f"{ident}: latest_used_s precedes the video start")
        earliest = max(earliest, latest_used)
    else:
        if row.get("latest_used_s") not in ("", None):
            raise ValueError(f"{ident}: latest_used_s applies only to custom evidence")
        if mode == "trigger":
            earliest = max(earliest, float(opportunity["trigger_s"]))
        elif mode == "latest":
            earliest = max(earliest, float(opportunity["check_start_s"]))

    start = submission_time(row, "start_s")
    finish = submission_time(row, "finish_s")
    if start < earliest:
        raise ValueError(f"{ident}: start precedes candidate readiness or evidence availability")
    if finish < start:
        raise ValueError(f"{ident}: finish precedes start")
    return "timeout" if finish > float(opportunity["deadline_s"]) else decision


def score_file(path,out):
    refs=csv_read(HERE/"reference.csv");opps=csv_read(HERE/"opportunities.csv")
    ids={r["opportunity_id"]:r for r in opps}
    rows=list(csv_read(path));seen=set();normalized=[]
    for r in rows:
        i=r.get("opportunity_id", "")
        if i not in ids or i in seen:raise ValueError(f"Unknown or duplicate opportunity {i!r}")
        decision=checked_action(r,ids[i])
        normalized.append({"opportunity_id":i,"decision":decision,"policy":"submitted"});seen.add(i)
    if seen!=set(ids):raise ValueError(f"Missing {len(set(ids)-seen)} opportunities")
    save(out,sliced(refs,opps,normalized))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True);sub.add_parser("build");sub.add_parser("reference")
    sc=sub.add_parser("score");sc.add_argument("predictions",type=Path);sc.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="build":
        refs,opps,preds=build();save(HERE/"results.json",sliced(refs,opps,preds))
    elif args.action=="reference":build(reference_only=True)
    else:score_file(args.predictions,args.out)
