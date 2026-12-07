"""Finite-buffer, participant-disjoint EPIC action-onset replay."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import read_segments


POLICIES = ("fifo_slot", "latest", "clock", "verb_noun_clock", "oracle")
SERVICES = (360, 1000, 2000, 4270)


class Survival:
    def __init__(self, sources):
        self.all = []
        self.verbs = defaultdict(list)
        self.pairs = defaultdict(list)
        for _, _, verb, noun, duration, _ in sources:
            self.all.append(duration)
            self.verbs[verb].append(duration)
            self.pairs[verb, noun].append(duration)
        for population in [self.all, *self.verbs.values(), *self.pairs.values()]:
            population.sort()

    def probability(self, job, finish, with_identity):
        onset, _, verb, noun, _ = job
        age = finish - onset
        prob = (len(self.all) - bisect_right(self.all, age)) / len(self.all)
        if with_identity:
            for population in (self.verbs.get(verb, ()), self.pairs.get((verb, noun), ())):
                surviving = len(population) - bisect_right(population, age)
                prob = (surviving + 32 * prob) / (len(population) + 32)
        return prob


def replay(jobs, service, policy, prior):
    running = waiting = None
    finish = None
    complete = active = 0
    times = []
    for job in [*jobs, None]:
        arrival = job[0] if job else float("inf")
        while running is not None and finish <= arrival:
            complete += 1
            active += int(finish < running[4])
            times.append(finish)
            running, waiting = waiting, None
            if running is not None:
                finish += service
        if job is None:
            break
        if running is None:
            running = job
            finish = arrival + service
        elif waiting is None:
            waiting = job
        else:
            target_finish = finish + service
            if policy == "latest":
                waiting = job
            elif policy == "oracle":
                if int(job[4] > target_finish) >= int(waiting[4] > target_finish):
                    waiting = job
            elif policy in ("clock", "verb_noun_clock"):
                use_identity = policy == "verb_noun_clock"
                if prior.probability(job, target_finish, use_identity) >= prior.probability(waiting, target_finish, use_identity):
                    waiting = job
    return complete, active, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    segments, _ = read_segments(args.cache, args.download)
    subjects = sorted({r[0] for r in segments.values()})
    order = sorted(subjects, key=lambda p: hashlib.sha256(f"interval-2027|{p}".encode()).hexdigest())
    fold = {p: i % 5 for i, p in enumerate(order)}
    priors = [Survival(r for r in segments.values() if fold[r[0]] != f) for f in range(5)]
    videos = defaultdict(list)
    for segment_id, (person, video, verb, noun, duration, onset) in segments.items():
        videos[person, video].append((onset, segment_id, verb, noun, onset + duration))
    by_person = defaultdict(Counter)
    for (person, _), jobs in videos.items():
        jobs.sort()
        for service in SERVICES:
            common_times = None
            for policy in POLICIES:
                done, active, times = replay(jobs, service, policy, priors[fold[person]])
                if common_times is None:
                    common_times = times
                assert common_times == times, "Unequal service schedule"
                counts = by_person[person, service, policy]
                counts.update({"arrivals": len(jobs), "complete": done, "active": active})
    rng = np.random.default_rng(20261202)
    boot = rng.multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), size=10000)
    rows = []
    for service in SERVICES:
        for policy in POLICIES:
            records = [by_person[p, service, policy] for p in subjects]
            totals = {k: sum(c[k] for c in records) for k in ("arrivals", "complete", "active")}
            denominators = np.array([r["arrivals"] for r in records])
            active_counts = np.array([r["active"] for r in records])
            reference = np.array([by_person[p, service, "latest"]["active"] for p in subjects])
            delta = active_counts - reference
            lo, hi = np.quantile(100 * (boot @ delta) / (boot @ denominators), [.025, .975])
            rows.append({"service_ms": service, "policy": policy, **totals,
                         "discarded": totals["arrivals"] - totals["complete"],
                         "expired_at_completion": totals["complete"] - totals["active"],
                         "yield_per100": 100 * totals["active"] / totals["arrivals"],
                         "gain_vs_latest_pp": 100 * delta.sum() / denominators.sum(),
                         "gain_lo": lo, "gain_hi": hi})
    with (args.out / "queue.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "queue_plot.csv").open("w", newline="") as stream:
        plot = csv.writer(stream)
        plot.writerow(("seconds", "latest", "oracle"))
        for service in SERVICES:
            gains = {r["policy"]: r["gain_vs_latest_pp"] for r in rows if r["service_ms"] == service}
            plot.writerow((service / 1000, -gains["fifo_slot"], gains["oracle"]))
    receipt = {"videos": len(videos), "participants": len(subjects), "equal_commit_times_all_policies": True}
    (args.out / "queue_checks.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for r in rows:
        if r["service_ms"] == 4270:
            print(r["policy"], r["active"], round(r["yield_per100"], 3), round(r["gain_lo"], 3), round(r["gain_hi"], 3))


if __name__ == "__main__":
    main()
