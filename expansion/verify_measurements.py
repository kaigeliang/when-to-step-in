"""Verify fixed source, model, rule and observation identities without licensed inputs."""
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for stem in ("protocol","review_protocol","clock_amendment","secondary_protocol","audit_reference_protocol"):
        assert sha(ROOT/(stem+".md"))==(ROOT/(stem+".sha256")).read_text().split()[0],stem
    for receipt,folder in (("proposal_complete.json","proposals"),("model_complete.json","decisions"),("secondary_complete.json","secondary")):
        rec=load(ROOT/receipt);expected=rec["records"]
        files={p.stem:p for p in (ROOT/folder).glob("*.json")}
        assert len(expected)==894 and set(files)==set(expected)
        for ident,digest in expected.items():assert sha(files[ident])==digest,ident
    for folder in ("proposals","decisions"):
        s=load(ROOT/("proposal_complete.json" if folder=="proposals" else "model_complete.json"))
        assert s["protocol_sha256"]==sha(ROOT/"protocol.md") and s["clock_amendment_sha256"]==sha(ROOT/"clock_amendment.md")
        assert s["measurement_script_sha256"]==sha(ROOT/"measure.py")
        assert s["weight_sha256"]=="636982419c940321ac0f7793dc9dc3575a4ee4843a6b167b2e8c3d3cd25dacf4"
    s=load(ROOT/"secondary_complete.json")
    assert s["protocol_sha256"]==sha(ROOT/"secondary_protocol.md") and s["model"]==load(ROOT/"secondary_model.json")["revision"]
    assert s["script_sha256"]==sha(ROOT/"secondary.py")
    assert s["n_calls"]==1788
    duration=load(ROOT/"external/audit_receipt.json");seek=load(ROOT/"external/seek_receipt.json")
    assert duration["eligible_recordings"]==49 and seek["eligible_videos"]==49
    frame_audit=load(ROOT/"frame_audit.json")
    media={}
    for folder in ("holo","gtea","external"):
        for line in (ROOT/folder/"manifest.jsonl").read_text().splitlines():
            row=json.loads(line)
            if row["duration_s"]>21:
                media[row["source"],row["video_id"]]=row["sha256"]
    assert len(media)==frame_audit["n_videos"]==len(frame_audit["videos"])==149
    assert media=={(r["source"],r["video_id"]):r["source_sha256"] for r in frame_audit["videos"]}
    assert frame_audit["n_unique_video_ticks"]==sum(r["verified_ticks"] for r in frame_audit["videos"])
    print("Three raw result ledgers, all 2,682 per-model/per-stage files, five rule hashes and source clock receipts checked.")


if __name__=="__main__":main()
