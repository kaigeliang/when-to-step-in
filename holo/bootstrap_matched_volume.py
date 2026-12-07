"""Paired whole-video interval for the 12-second HoloAssist relation-head comparison."""
import json
from pathlib import Path

import numpy as np

from analyze import B, SEED, cluster_weights, read_csv, top_volume


HERE = Path(__file__).resolve().parent
COHORTS = ("relation1", "relation2")
HEADS = ("evidence_head", "direct_matched")
FRACTION = 0.25


def valid_sends(scores, valid, indices):
    """Recompute each head's quota cut on the sampled endpoints, splitting boundary ties."""
    return np.array([
        top_volume(head[indices], FRACTION) @ valid[indices] for head in scores
    ])


def main():
    endpoints = [
        row for row in read_csv("endpoints.csv")
        if row["delay"] == "12" and row["cohort"] in COHORTS
    ]
    clusters = tuple(sorted({(row["cohort"], row["video"]) for row in endpoints}))
    draws = cluster_weights(clusters)
    boot_counts = np.zeros((B, len(HEADS)))
    point = np.zeros(len(HEADS))
    cohorts = {}

    for cohort in COHORTS:
        rows = [row for row in endpoints if row["cohort"] == cohort]
        columns = [i for i, (name, _) in enumerate(clusters) if name == cohort]
        videos = [clusters[i][1] for i in columns]
        by_video = [[i for i, row in enumerate(rows) if row["video"] == video] for video in videos]
        # Each video contributes four endpoints at this delay, keeping the quota fixed in every draw.
        assert len(videos) == 20 and all(len(indices) == 4 for indices in by_video)
        indices_by_video = np.asarray(by_video)
        scores = [np.array([float(row[head]) for row in rows]) for head in HEADS]
        valid = np.array([row["ai_state"] == "V" for row in rows])
        observed = valid_sends(scores, valid, np.arange(len(rows)))
        point += observed
        cohorts[cohort] = {
            "videos": len(videos), "opportunities": len(rows), "sends_per_head": round(len(rows) * FRACTION),
            "valid_sends": dict(zip(HEADS, observed.tolist())),
        }
        for b, weights in enumerate(draws[:, columns]):
            sampled = np.repeat(indices_by_video, weights, axis=0).ravel()
            boot_counts[b] += valid_sends(scores, valid, sampled)

    delta = boot_counts[:, 0] - boot_counts[:, 1]
    result = {
        "delay_seconds": 12, "send_fraction_per_cohort": FRACTION, "reference": "ai_state",
        "seed": SEED, "resamples": B, "cohorts": cohorts,
        "opportunities": len(endpoints), "sends_per_head": sum(c["sends_per_head"] for c in cohorts.values()),
        "valid_sends": dict(zip(HEADS, point.tolist())),
        "relation_minus_direct_valid_sends": float(point[0] - point[1]),
        "percentile_95_interval_valid_sends": np.quantile(delta, [0.025, 0.975]).tolist(),
        "method": "Sample whole videos within each cohort, use the same draw for both heads, and "
                  "rerank all sampled endpoints per head and cohort. Boundary ties share the remaining quota.",
    }
    (HERE / "matched_volume_interval.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("relation_minus_direct_valid_sends",
                                             "percentile_95_interval_valid_sends")}))


if __name__ == "__main__":
    main()
