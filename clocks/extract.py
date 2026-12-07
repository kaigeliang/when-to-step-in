"""Create a portable extract from the five explicitly enumerated opened cohorts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATURAL = "p3i_natural_dev_20261122"
EXPANDED = "p3i_expanded_dev_20261122"
EGO = "egooops_reserve_20261122"
SOURCES = [
    ("P3I", "natural-exploration", NATURAL, "opportunity_lock", "exploration_ai_consensus", "check_scores_exploration_history4"),
    ("P3I", "expanded-development", EXPANDED, "opportunity_lock", "ai_consensus", "scores"),
    ("EgoOops", "development-1", EGO, "opportunity_lock", "ai_consensus", "check_scores"),
    ("EgoOops", "development-2", EGO, "wave2_opportunity_lock", "wave2_ai_consensus", "wave2_check_scores"),
    ("EgoOops", "development-3", EGO, "next_development_opportunity_lock", "next_development_ai_consensus", "next_development_target_scores"),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_sources(root, folder, names):
    receipts, files = {}, []
    for name in names:
        relative = Path("data") / folder / (name + ".json")
        data = (root / relative).read_bytes()
        receipts[str(relative)] = sha(data)
        files.append(json.loads(data))
    return receipts, files


def reviewer_votes(gold):
    votes = {}
    for item in gold.get("reviews", gold.get("records")):
        ids = item.get("opportunity_ids") or [item["opportunity_id"]]
        a, b = item.get("ai_a", item.get("label_a")), item.get("ai_b", item.get("label_b"))
        for uid in ids:
            if uid in votes or item["consensus"] != (a if a == b else "UNKNOWN"):
                raise ValueError(f"Unexpected duplicate or inconsistent vote {uid}")
            votes[uid] = a, b, item["consensus"]
    return votes


def export(root, dest):
    rows, manifest = [], {}
    used_videos, used_turns = {}, {}
    for dataset, cohort, folder, ledger_name, gold_name, score_name in SOURCES:
        receipts, (ledger, gold, checker) = load_sources(root, folder, (ledger_name, gold_name, score_name))
        ledger_hash = next(iter(receipts.values()))
        if gold.get("opportunity_lock_sha256", gold.get("opportunity_sha256")) != ledger_hash:
            raise ValueError(f"Consensus and source ledger fingerprint differ in {cohort}")
        votes = reviewer_votes(gold)
        if set(votes) != set(gold["labels_by_opportunity"]) or set(votes) != set(checker["results"]):
            raise ValueError(f"Incomplete votes/scores for {cohort}")
        count = 0
        for row in ledger["opportunities"]:
            uid = row["id"]
            if uid not in votes:
                continue  # The natural-exploration ledger also indexes unlabeled items.
            text_sha = sha(row["text"].encode())
            key = dataset, row["video_id"], row["turn"]
            video_key = key[:2]
            if used_videos.setdefault(video_key, cohort) != cohort:
                raise ValueError(f"Cross-cohort video overlap: {video_key}")
            identity = text_sha, row["candidate_id"], row["evidence_us"]
            if used_turns.setdefault(key, identity) != identity:
                raise ValueError(f"Cross-clock generator identity mismatch: {key}")
            clock, delay = row["trace_id"], row["delay_us"]
            if uid != f"{clock}:{row['candidate_id']}:{delay}" or row["ready_us"] + delay != row["display_us"]:
                raise ValueError(f"Inconsistent identity or clock for {uid}")
            if row["check_us"] + row["checker_budget_us"] != row["display_us"]:
                raise ValueError(f"Unexpected checker clock for {uid}")
            a, b, consensus = votes[uid]
            if consensus != gold["labels_by_opportunity"][uid]:
                raise ValueError(f"Consensus mismatch for {uid}")
            score = checker["results"][uid]
            if "control" in score:
                control = score["control"]
                direct = control["orders"]["direct"]
                service, timing_unit = control["service_us"], "two_prompts_joint"
            else:
                direct = score["direct"]
                service, timing_unit = direct["service_us"], "one_prompt"
            probabilities = direct["scores"]
            if len(probabilities) != 4 or max(probabilities.values()) == 0:
                raise ValueError(uid)
            rows.append(dict(dataset=dataset, cohort=cohort, video=row["video_id"], turn=row["turn"],
                             candidate_id=row["candidate_id"], text_sha256=text_sha, text=row["text"], clock=clock,
                             offset_us=delay, evidence_us=row["evidence_us"], ready_us=row["ready_us"],
                             display_us=row["display_us"], budget_us=row["checker_budget_us"],
                             vote_a=a, vote_b=b, label=consensus, service_us=service, service_unit=timing_unit,
                             direct_valid=probabilities["VALID"], direct_stale=probabilities["STALE"],
                             direct_inapplicable=probabilities["INAPPLICABLE"], direct_unknown=probabilities["UNKNOWN"]))
            count += 1
        if count != len(votes):
            raise ValueError(f"Ledger does not cover labeled points in {cohort}")
        manifest[cohort] = {"inputs_sha256": receipts, "rows": count,
                            "gpu": checker.get("gpu"), "score_input_sha256": checker.get("input_sha256", checker.get("opportunity_lock_sha256"))}
    rows.sort(key=lambda r: (r["dataset"], r["video"], r["turn"], r["offset_us"], r["clock"]))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "observations.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest["csv_sha256"] = sha((dest / "observations.csv").read_bytes())
    (dest / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[2])
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.root, args.out)
