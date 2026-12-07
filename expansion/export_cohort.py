"""Expose one frozen identity row per acquired recording, including duration exclusions."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    rows=[]
    for folder in ("holo","gtea","external"):
        for line in (HERE/folder/"manifest.jsonl").read_text().splitlines():
            m=json.loads(line);eligible=m["duration_s"]>21
            rows.append({"source":m["source"],"video_id":m["video_id"],"task":m["task"],"participant":m.get("participant") or m.get("participant_id") or "",
                         "session":m.get("session") or m["video_id"],"view":"exocentric" if folder=="external" else "egocentric",
                         "benchmark_role":("external_transfer" if folder=="external" else "egocentric_evaluation") if eligible else "duration_exclusion",
                         "original_source_partition":m.get("source_split",""),"eligible":int(eligible),"duration_s":m["duration_s"],
                         "candidate_occurrences":6 if eligible else 0,"media_sha256":m["sha256"]})
    assert len(rows)==150 and sum(r["eligible"] for r in rows)==149
    with (HERE/"cohort.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(sorted(rows,key=lambda r:(r["source"],r["video_id"])))
    print("150 source identities; 149 eligible")


if __name__=="__main__":main()
