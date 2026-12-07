"""Recompute the benchmark's numerical results on CPU, including optional EPIC queue replay."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def execute(script, *args):
    path = ROOT / script
    command = [sys.executable, path.name, *map(str, args)]
    proc = subprocess.run(command, cwd=path.parent, capture_output=True, text=True)
    if proc.returncode:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(proc.returncode)
    print("OK", script, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epic-cache", type=Path, help="Directory for the two original EPIC CSVs")
    parser.add_argument("--download", action="store_true", help="Fetch the two hash-pinned EPIC annotation files")
    args = parser.parse_args()
    if args.download and not args.epic_cache:
        parser.error("--download requires --epic-cache")
    execute("holo/analyze.py")
    execute("holo/bootstrap_matched_volume.py")
    execute("clocks/analyze.py")
    execute("defer/analyze.py")
    execute("judgments/merge.py", ROOT / "judgments")
    execute("judgments/diagnostics.py")
    execute("judgments/adjudicate.py", "analyze")
    execute("judgments/chronological.py", "analyze")
    execute("prospective/smoke_scoring.py")
    execute("expansion/export_cohort.py")
    execute("expansion/verify_measurements.py")
    execute("expansion/benchmark.py", "build")
    execute("expansion/audit_reference.py", "analyze")
    execute("expansion/matched_gates.py")
    execute("expansion/text_control.py")
    execute("expansion/within_reminder.py")
    execute("expansion/runtime_summary.py")
    execute("expansion/render_results.py")
    execute("expansion/verify_scorer.py")
    if args.epic_cache:
        cache = args.epic_cache.resolve()
        execute("intervals/analyze.py", "--cache", cache, *(["--download"] if args.download else []))
        execute("intervals/queue_replay.py", "--cache", cache)
    else:
        print("EPIC outputs are included. Supply --epic-cache to refit and replay the queue.")
