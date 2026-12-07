"""Merge the actually inspected review records, with duplicate and coverage checks."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def merged_votes(folder):
    votes = {}
    for path in sorted(folder.glob("*.json")):
        rows = read(path)
        if not isinstance(rows, list):
            raise ValueError(f"Invalid review shard: {path}")
        for row in rows:
            key = row["id"]
            if key in votes or row["label"] not in ("VALID","INVALID","UNKNOWN") or not row["evidence"].strip():
                raise ValueError(f"Invalid or duplicate review: {key}")
            votes[key] = row
    return votes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Directory containing a/ and b/ review shards.")
    parser.add_argument("--packet-base", type=Path)
    args = parser.parse_args()
    for who in ("a","b"):
        votes = merged_votes(args.base / who)
        if args.packet_base:
            expected = {r["id"] for p in (args.packet_base / who).glob("*/index.json") for r in read(p)}
            if set(votes) != expected:
                raise ValueError(f"{who}: equals={len(set(votes)&expected)}, missing={len(expected-set(votes))}, extra={len(set(votes)-expected)}")
        (args.base / f"{who}.json").write_text(json.dumps(list(votes.values()),ensure_ascii=False,indent=2)+"\n")
        print(who,len(votes))
