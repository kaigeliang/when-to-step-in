"""Recompute clock-pair tables from the portable observation CSV (Python standard library)."""
import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOCKS = ("fixed2", "native_fifo")
LABELS = ("VALID", "INVALID", "UNKNOWN")
LOW, HIGH = 1_200_000, 7_000_000
DRAWS, SEED = 10_000, 20261202


def load(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("turn", "offset_us", "evidence_us", "ready_us", "display_us", "budget_us", "service_us"):
            row[key] = int(row[key])
        for key in ("direct_valid", "direct_stale", "direct_unknown", "direct_inapplicable"):
            row[key] = float(row[key])
        if row["clock"] not in CLOCKS or row["label"] not in LABELS:
            raise ValueError(row)
    return rows


def candidate(r):
    return r["video"], r["turn"], r["text_sha256"], r["evidence_us"]


def grouped(rows, by):
    groups = defaultdict(list)
    for row in rows:
        groups[by(row)].append(row)
    return groups


def pair_outcomes(rows, dimensions, levels, axis):
    pairs = []
    for members in grouped(rows, dimensions).values():
        mapped = {row[axis]: row for row in members}
        if len(mapped) != len(members):
            raise ValueError("Duplicate observation for pair key")
        if all(level in mapped for level in levels):
            pairs.append(tuple(mapped[level] for level in levels))
    return pairs


def direct(row):
    return row["service_us"] <= row["budget_us"] and row["direct_valid"] > max(
        row["direct_stale"], row["direct_inapplicable"], row["direct_unknown"])


def table(pairs, key="label"):
    counts = Counter((left[key], right[key]) for left, right in pairs)
    return {left: {right: counts[left, right] for right in LABELS} for left in LABELS}


def quantile(values, probability):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * probability
    weight = pos - int(pos)
    return values[int(pos)] * (1 - weight) + values[math.ceil(pos)] * weight


def video_counts(pairs, roster):
    counts = {v: Counter() for v in roster}
    for left, right in pairs:
        a, b = left["label"], right["label"]
        c = counts[left["video"]]
        c["all"] += 1
        c["changed"] += a != b
        c["both_known"] += "UNKNOWN" not in (a, b)
        c["known_switch"] += {a, b} == {"VALID", "INVALID"}
        c["unknown_switch"] += (a == "UNKNOWN") != (b == "UNKNOWN")
        c["valid_diff"] += int(b == "VALID") - int(a == "VALID")
        c["direct_changes"] += direct(left) != direct(right)
    return counts


METRICS = {
    "any_change": ("changed", "all"),
    "known_switch_all": ("known_switch", "all"),
    "known_switch_both_known": ("known_switch", "both_known"),
    "unknown_switch": ("unknown_switch", "all"),
    "valid_fraction_change": ("valid_diff", "all"),
    "direct_decision_change": ("direct_changes", "all"),
}


def estimates(pairs, roster):
    by_video = video_counts(pairs, roster)
    totals = {k: sum(c[k] for c in by_video.values()) for k in set(k for pair in METRICS.values() for k in pair)}
    rng = random.Random(SEED)
    draws = {m: [] for m in METRICS}
    values = list(by_video.values())
    for _ in range(DRAWS):
        selected = rng.choices(values, k=len(values))
        summed = {key: sum(v[key] for v in selected) for key in totals}
        for m, (num, den) in METRICS.items():
            if summed[den]:
                draws[m].append(summed[num] / summed[den])
    return {m: {"numerator": totals[num], "denominator": totals[den],
                "estimate": totals[num] / totals[den] if totals[den] else None,
                "video_bootstrap_ci95": [quantile(draws[m], 0.025), quantile(draws[m], 0.975)],
                "undefined_draws": DRAWS - len(draws[m])} for m, (num, den) in METRICS.items()}, by_video


def characterize(pairs, roster):
    intervals, by_video = estimates(pairs, roster)
    shifts = [(r["display_us"] - l["display_us"]) / 1e6 for l, r in pairs]
    order = Counter("positive" if x > 0 else "negative" if x < 0 else "zero" for x in shifts)
    chronological = [(l, r) if l["display_us"] < r["display_us"] else (r, l) for l, r in pairs if l["display_us"] != r["display_us"]]
    both_agreed = [(l, r) for l, r in pairs if l["vote_a"] == l["vote_b"] and r["vote_a"] == r["vote_b"]]
    direct_matrix = Counter((int(direct(l)), int(direct(r))) for l, r in pairs)
    vote_origins = {}
    for i, slot in enumerate(("left", "right")):
        unknown = [p[i] for p in pairs if p[i]["label"] == "UNKNOWN"]
        vote_origins[slot] = {"all_unknown": len(unknown), "agreed_unknown": sum(r["vote_a"] == r["vote_b"] for r in unknown)}
    return {"n_pairs": len(pairs), "n_videos": sum(c["all"] > 0 for c in by_video.values()),
            "n_candidates": len({candidate(l) for l, _ in pairs}), "table": table(pairs),
            "table_chronological": table(chronological), "votes_a": table(pairs, "vote_a"),
            "votes_b": table(pairs, "vote_b"), "both_unanimous_n": len(both_agreed),
            "both_unanimous_table": table(both_agreed), "unknown_sources": vote_origins,
            "right_minus_left_seconds": {"directions": dict(order), "min": min(shifts, default=None),
                                         "p25": quantile(shifts, .25), "median": quantile(shifts, .5),
                                         "p75": quantile(shifts, .75), "max": max(shifts, default=None)},
            "direct_decision_0withhold_1send": {f"{a}_to_{b}": direct_matrix[a, b] for a, b in product((0, 1), repeat=2)},
            "metrics": intervals, "per_video": {k: dict(v) for k, v in sorted(by_video.items())}}


def policy_summary(pairs):
    counts = {}
    for idx, clock in enumerate(CLOCKS):
        groups = grouped((p[idx] for p in pairs), candidate)
        policies = {p: Counter() for p in ("send_first", "always_withhold", "direct_argmax", "sampled_oracle")}
        for members in groups.values():
            members = sorted(members, key=lambda r: r["offset_us"])
            checks = {"send_first": members[0], "always_withhold": None,
                      "direct_argmax": next((r for r in members if direct(r)), None),
                      "sampled_oracle": next((r for r in members if r["label"] == "VALID"), None)}
            for method, row in checks.items():
                policies[method][row["label"] if row else "WITHHELD"] += 1
        counts[clock] = {method: {label: results[label] for label in (*LABELS, "WITHHELD")}
                         for method, results in policies.items()}
    return counts


def cohort_summary(rows):
    result = {"rows": len(rows), "videos": len({r["video"] for r in rows})}
    for clock in CLOCKS:
        batch = [r for r in rows if r["clock"] == clock]
        by_label = Counter(r["label"] for r in batch)
        result[clock] = {"rows": len(batch), "candidates": len({candidate(r) for r in batch}),
                         "videos": len({r["video"] for r in batch}), "labels": dict(by_label),
                         "service_overtime": sum(r["service_us"] > r["budget_us"] for r in batch)}
    pairs = pair_outcomes(rows, lambda r: (*candidate(r), r["offset_us"]), CLOCKS, "clock")
    result["pair_intersection"] = {"offset_pairs": len(pairs), "candidates": len({candidate(l) for l, _ in pairs}),
                                   "unpaired_rows": len(rows) - 2 * len(pairs),
                                   "by_offset_us": dict(sorted(Counter(l["offset_us"] for l, _ in pairs).items()))}
    return result


def report_dataset(rows):
    roster = sorted({r["video"] for r in rows})
    pairs = pair_outcomes(rows, lambda r: (*candidate(r), r["offset_us"]), CLOCKS, "clock")
    primary = [p for p in pairs if p[0]["offset_us"] == LOW]
    policies = policy_summary(pairs)
    result = {"coverage": cohort_summary(rows), "primary": characterize(primary, roster),
              "all_shared_offsets": characterize(pairs, roster), "candidate_policies": policies,
              "earliest_common_offset_us": dict(sorted(Counter(min(r["offset_us"] for r in items)
                  for items in grouped((l for l, _ in pairs), candidate).values()).items())), "within_clock": {}}
    for clock in CLOCKS:
        batch = [r for r in rows if r["clock"] == clock]
        endpoints = pair_outcomes(batch, candidate, (LOW, HIGH), "offset_us")
        result["within_clock"][clock] = characterize(endpoints, roster)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "observations.csv")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    rows = load(args.input)
    result = {"bootstrap_draws": DRAWS, "seed": SEED,
              "cohorts": {k: cohort_summary(v) for k, v in grouped(rows, lambda r: r["cohort"]).items()},
              "datasets": {k: report_dataset(v) for k, v in grouped(rows, lambda r: r["dataset"]).items()}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
