"""Regenerate shareable numeric inputs from the local HoloAssist research archive."""
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_risk_control_e1 as historical_calibration

SOURCES = {}


def load(path):
    source = ROOT / path
    blob = source.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(blob).hexdigest()
    if source.suffix == ".jsonl":
        return [json.loads(line) for line in blob.splitlines()]
    return json.loads(blob)


def save_csv(name, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def category(value):
    return {"VALID": "V", "COMPLETED": "I", "INAPPLICABLE": "I", "UNKNOWN": "U"}[value]


def matched_scores(rows, direct, legacy, model):
    """Historical seven-prompt linear readout, evaluated from archived logits."""
    names = ["full_applicability", "full_usefulness", "terminal_applicability"]
    probs = np.array([[legacy[row["id"]], *[v for name in names for v in direct[row["id"]]["values"][name]]]
                      for row in rows])
    probs = np.clip(probs, 1e-6, 1-1e-6)
    logits = np.log(probs / (1-probs))
    full, terminal = logits[:, :5].mean(1), logits[:, 5:].mean(1)
    features = np.column_stack((logits, full, terminal, full-terminal, logits.std(1)))
    scaled = np.clip((features-model["center"])/model["scale"], -6, 6)
    return dict(zip((row["id"] for row in rows), scaled @ model["beta"] + model["bias"], strict=True))


def main():
    geom = "data/send_head_supervision_validation/"
    rel = "data/send_head_endpoint/"
    comp = "data/send_head_compute_human/"
    report = "reports/send-head-compute-human-20261120/"
    e2 = "artifacts/e2-geometry128-human-review-20261123/"
    sets = {"geometry": load(geom+"consensus.json"), "relation1": load(rel+"gold.json"),
            "relation2": load(comp+"ai_blind_consensus.json")}
    scores = {"geometry": load(geom+"predictions.json"), "relation1": load(rel+"predictions.json"),
              "relation2": load(comp+"predictions.json")}
    sources_e2 = []
    e2_labels = {}
    for reviewer in ["A", "B"]:
        key = load(e2+f"coordinator_keys/key_{reviewer}.json")
        votes = load(e2+f"submissions/reviewer_{reviewer}_raw.json")
        e2_labels[reviewer] = {key[x["id"]]["orig_id"]: x for x in votes["records"]}
        assert len(e2_labels[reviewer]) == 128
        sources_e2.append(votes.get("source"))
    e2_merged = {r["id"]: r for r in load("reports/course-report-final-20261123/e2_human_gold/human_consensus_128.json")}
    model = load(report+"development.json")["model"]["direct_head"]
    relation_arms = ["evidence_head", "direct_matched", "direct_8b", "send_old"]
    for cohort, phase in [("relation1","replay"),("relation2","fresh")]:
        direct = load(comp+phase+"_direct/results.json")
        assert direct["identity"]["total_calls_with_legacy_direct"] == 7
        reconstructed = matched_scores(sets[cohort], direct["cases"], scores[cohort]["direct_8b"], model)
        if cohort == "relation2":
            assert all(abs(s-scores[cohort]["direct_matched"][i]) < 1e-10 for i,s in reconstructed.items())
        scores[cohort]["direct_matched"] = reconstructed

    history = load("data/send_head_relations/historical.json")
    supplements = load("data/send_head_supervision_expand/fit_supplement.jsonl")
    cal_rows, cal_scores = historical_calibration.compute_calibration_scores()
    for path in [geom+"models.pt", "data/send_head_relations/historical/features.npz",
                 geom+"dense_history_dense/features.npz", "scripts/run_risk_control_e1.py"]:
        SOURCES[path] = hashlib.sha256((ROOT/path).read_bytes()).hexdigest()

    geom_arms = sorted(scores["geometry"])
    save_csv("calibration.csv", [dict(delay=r["age"], state=category(r["applicability"]),
        **{m:cal_scores[m][r["id"]] for m in geom_arms}) for r in cal_rows])
    ref_groups = {**sets, "geo_calibration": cal_rows,
                 "historical_fit_dev": [r for r in history if r["set"] in ["fit","dev"]],
                 "geometry_supplement": supplements}
    signatures = {}
    for group, rows in ref_groups.items():
        signatures[group] = {"ids": {r["id"] for r in rows}, "events": {r["event"] for r in rows},
            "video_sha256": {r["video_sha256"] for r in rows}, "video_name": {r["video"].lower() for r in rows},
            "frame_sha256": {f["image_sha256"] for r in rows for f in r["frames"]}}
    overlap = {}
    for a,b in itertools.combinations(signatures,2):
        d = {key:len(values & signatures[b][key]) for key,values in signatures[a].items()}
        if a in sets and b in sets:
            assert not any(d.values()), (a,b,d)
        overlap[a+" / "+b] = d
    video_keys = {k:f"v{i+1:03d}" for i,k in enumerate(sorted(set.union(*(s["video_sha256"] for k,s in signatures.items() if k in sets))))}
    event_keys = {k:f"e{i+1:03d}" for i,k in enumerate(sorted(set.union(*(s["events"] for k,s in signatures.items() if k in sets))))}
    outputs = []
    for cohort, rows in sets.items():
        for row in rows:
            key = row["id"]
            f0, f1 = row["frames"][0], row["frames"][-1]
            votes = row["votes"]
            obs = dict(cohort=cohort, video=video_keys[row["video_sha256"]], event=event_keys[row["event"]],
                       delay=row["age"], batch=row["batch"], anchor_s=round(float(f0["requested_s"]),6),
                       endpoint_s=round(float(f1["requested_s"]),6), ai_anchor=category(row["anchor"]),
                       ai_state=category(row["applicability"]))
            for i,v in enumerate(votes):
                obs[f"ai_{i+1}_state"] = category(v["label"])
                obs[f"ai_{i+1}_anchor"] = category(v["anchor"])
            if cohort == "geometry":
                second = e2_merged[key]
                for person, col in [("A","a"),("B","b")]:
                    vote = e2_labels[person][key]
                    assert vote["label"] == second["human_"+col]
                    obs[f"second_{col}_state"] = category(vote["label"])
                    obs[f"second_{col}_anchor"] = category(vote["anchor"])
                obs["second_state"] = category(second["applicability"])
                obs["second_anchor"] = obs["second_a_anchor"] if obs["second_a_anchor"] == obs["second_b_anchor"] else "U"
            arms = geom_arms if cohort == "geometry" else relation_arms
            outputs.append({**obs, **{m:scores[cohort][m][key] for m in arms}})
    save_csv("endpoints.csv", outputs)
    lock = load(report+"lock.json")
    cutoffs = {d:{m: v[m]["cut"] for m in relation_arms} for d,v in lock["cutoffs"].items()}
    references = {}
    for group, file in [("relation1","replay.json"),("relation2","ai_blind_metrics.json")]:
        for delay, val in load(report+file)["test"].items():
            for arm in relation_arms:
                point = val["all"]["arms"][arm]["point"]
                references[f"{group}/{delay}/{arm}"] = [point[k] for k in ["valid_sent","obsolete_sent","unresolved_sent"]]
    for channel, path in [("ai", "e1_risk_control/E1_RESULTS.json"), ("second", "e2_human_gold/E2_HUMAN_GOLD_RESULTS.json")]:
        prior = load("reports/course-report-final-20261123/"+path)
        for delay, dist in prior["delays"].items():
            for arm in geom_arms:
                point = dist["crc_0.05"][arm]["combined"]
                references[f"geometry/{channel}/{delay}/{arm}"] = [point[k] for k in ["valid_sent","obsolete_sent","unknown_sent"]]
    metadata = dict(sha256=SOURCES, split_unique_counts={k:{col:len(vals) for col,vals in s.items()} for k,s in signatures.items()},
                    pairwise_exact_overlap=overlap, second_channel_source_fields=sources_e2,
                    archived_relation_cutoffs=cutoffs, archived_counts=references)
    (OUT/"provenance.json").write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
