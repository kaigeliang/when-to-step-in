"""Participant-disjoint action-duration experiment. Requires Python 3.10+ and NumPy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


SOURCE = "https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/ea8b40457a400c3fffa1c7f406ef3dc169cc2522/"
FILES = {
    "EPIC_100_train.csv": "a3a7ef2e397bd8af12bd0496b09d61b1f2c1f3f6e1726fa86af50a27f4855e87",
    "EPIC_100_validation.csv": "35f7932ba0a1127a96cac215a98d35398946f343e3cea9ad6688ed17eee9d75d",
}
DELAYS = np.array([250, 500, 1000, 2000, 4000, 8000, 12000])
PROBES = [250, 360, 500, 1000, 2000, 4000, 4270, 8000, 12000]
METHODS = ("clock", "verb_clock", "verb_noun_clock")


def milliseconds(timestamp):
    hours, minutes, seconds = timestamp.split(":")
    whole, _, fraction = seconds.partition(".")
    assert not fraction[3:].strip("0"), timestamp
    return (int(hours) * 3600 + int(minutes) * 60 + int(whole)) * 1000 + int(fraction.ljust(3, "0")[:3])


def read_segments(cache, download):
    cache.mkdir(parents=True, exist_ok=True)
    segments = {}
    excluded = 0
    for name, checksum in FILES.items():
        source = cache / name
        if download and not source.is_file():
            with urlopen(SOURCE + name, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Downloaded annotations differ from pinned source: {name}")
            source.write_bytes(data)
        if hashlib.sha256(source.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {name}")
        with source.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                onset = milliseconds(row["start_timestamp"])
                duration = milliseconds(row["stop_timestamp"]) - onset
                fields = (row["participant_id"], row["video_id"], row["verb_class"], row["noun_class"])
                if duration <= 0 or not all(fields):
                    excluded += 1
                    continue
                key = row["narration_id"]
                assert key and key not in segments, "Duplicate or absent segment ID"
                segments[key] = (*fields, duration, onset)
    return segments, excluded


def estimate_by_group(groups, training, label, prior):
    size = int(groups.max()) + 1
    counts = np.bincount(groups[training], minlength=size)
    positives = np.bincount(groups[training], weights=label[training], minlength=size)
    return (positives[groups] + 32 * prior) / (counts[groups] + 32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    segments, excluded = read_segments(args.cache, args.download)
    people, videos, verbs, nouns, lengths, _ = zip(*segments.values())
    subjects, person = np.unique(people, return_inverse=True)
    verb = np.unique(verbs, return_inverse=True)[1]
    pair = np.unique([f"{v}/{n}" for v, n in zip(verbs, nouns)], return_inverse=True)[1]
    duration = np.asarray(lengths, dtype=int)
    ordered = sorted(subjects, key=lambda s: hashlib.sha256(f"interval-2027|{s}".encode()).hexdigest())
    fold_by_person = {p: i % 5 for i, p in enumerate(ordered)}
    fold = np.array([fold_by_person[p] for p in people])
    labels = duration[:, None] > DELAYS[None, :]
    scores = np.full((len(duration), len(DELAYS), 3), np.nan)
    for held in range(5):
        train = fold != held
        for j in range(len(DELAYS)):
            actual = labels[:, j]
            global_prob = actual[train].mean()
            by_verb = estimate_by_group(verb, train, actual, global_prob)
            by_pair = estimate_by_group(pair, train, actual, by_verb)
            scores[~train, j, :] = np.column_stack((np.full(len(duration), global_prob), by_verb, by_pair))[~train]
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    rng = np.random.default_rng(20261202)
    n_people = len(subjects)
    boot = rng.multinomial(n_people, np.full(n_people, 1 / n_people), size=10000)
    counts = np.bincount(person)
    cluster_counts = boot @ counts

    def aggregate(per_action):
        totals = np.bincount(person, weights=per_action)
        lo, hi = np.quantile((boot @ totals) / cluster_counts, [.025, .975])
        return {"mean": float(per_action.mean()), "lo": float(lo), "hi": float(hi)}

    survival = []
    for delay in PROBES:
        active = duration > delay
        survival.append({"delay_ms": delay, "active": int(active.sum()), **aggregate(active)})

    losses = ((scores - labels[:, :, None]) ** 2).mean(axis=1)
    models = {}
    for k, name in enumerate(METHODS):
        sent = scores[:, :, k] >= .8
        models[name] = {
            "brier": aggregate(losses[:, k]),
            "paired_brier_vs_clock": aggregate(losses[:, k] - losses[:, 0]),
            "coverage": aggregate(sent.mean(axis=1)),
            "active_sent": aggregate((sent & labels).mean(axis=1)),
            "expired_sent": aggregate((sent & ~labels).mean(axis=1)),
        }
    summary = {
        "source_sha256": FILES, "segments": len(segments), "videos": len(set(videos)),
        "participants": n_people, "excluded": excluded, "fold_assignment": fold_by_person,
        "probe_survival": survival, "models": models,
        "paired_brier_pair_minus_verb": aggregate(losses[:, 2] - losses[:, 1]),
    }
    (args.out / "results.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    with (args.out / "survival.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(survival[0]))
        writer.writeheader()
        writer.writerows(survival)
    print(f"{len(segments)} segments / {len(set(videos))} videos / {n_people} people")
    for key, value in models.items():
        print(key, value["brier"], value["coverage"]["mean"])


if __name__ == "__main__":
    main()
