"""Exercise evidence availability, deadline handling and the published scoring entry point."""
import argparse
import json
from pathlib import Path
import tempfile

from benchmark import BASELINE_EVIDENCE, HERE, checked_action, csv_read, csv_write, score_file


def expect_invalid(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError(f"Expected rejection from {function.__name__}")


def verify_clocks():
    opportunity = {"trigger_s": 10.0, "ready_s": 11.25, "check_start_s": 12.0, "deadline_s": 14.0}
    ready = {"opportunity_id": "example", "decision": "send", "evidence_mode": "none",
             "start_s": 11.25, "finish_s": 11.25}
    for mode in ("none", "trigger"):
        row = {**ready, "evidence_mode": mode}
        assert checked_action(row, opportunity) == "send"
        expect_invalid(checked_action, {**row, "start_s": 11.24}, opportunity)

    latest = {**ready, "evidence_mode": "latest", "start_s": 12.0, "finish_s": 14.0}
    assert checked_action(latest, opportunity) == "send"
    assert checked_action({**latest, "decision": "withhold"}, opportunity) == "withhold"
    for action in ("send", "withhold", "timeout"):
        assert checked_action({**latest, "decision": action, "finish_s": 14.01}, opportunity) == "timeout"
    expect_invalid(checked_action, {**latest, "start_s": 11.99}, opportunity)

    custom = {**ready, "evidence_mode": "custom", "latest_used_s": 11.5, "start_s": 11.5, "finish_s": 11.75}
    assert checked_action(custom, opportunity) == "send"
    assert checked_action({**custom, "latest_used_s": 9.0}, opportunity) == "send"
    for value in (None, "", "nan", "inf", -1.0, 11.51):
        expect_invalid(checked_action, {**custom, "latest_used_s": value}, opportunity)
    for field, value in (("start_s", None), ("start_s", "inf"), ("finish_s", "nan"),
                         ("finish_s", 11.49), ("evidence_mode", "other"), ("decision", "other")):
        expect_invalid(checked_action, {**custom, field: value}, opportunity)
    expect_invalid(checked_action, {**latest, "latest_used_s": 11.0}, opportunity)
    expect_invalid(checked_action, {"opportunity_id": "example", "decision": "send", "finish_s": 14.0}, opportunity)


def verify_release():
    recorded = csv_read(HERE / "baseline_predictions.csv")
    reference = json.loads((HERE / "results.json").read_text())
    with tempfile.TemporaryDirectory() as directory:
        pred = Path(directory) / "prediction.csv"
        out = Path(directory) / "scores.json"
        for policy, mode in BASELINE_EVIDENCE.items():
            rows = [r for r in recorded if r["policy"] == policy]
            assert rows and all(r["evidence_mode"] == mode for r in rows), policy
            csv_write(pred, rows)
            score_file(pred, out)
            replay = json.loads(out.read_text())
            for scope, result in reference.items():
                assert replay[scope]["policies"]["submitted"] == result["policies"][policy], (policy, scope)
                for delay, expected in result["by_delay"].items():
                    assert replay[scope]["by_delay"][delay]["policies"]["submitted"] == expected["policies"][policy]

        base = [r for r in recorded if r["policy"] == "latest_direct"]
        for bad_rows in (base[:-1], base + [base[0]], [{**base[0], "opportunity_id": "bad-id"}] + base[1:],
                         [{**base[0], "finish_s": "nan"}] + base[1:],
                         [{**base[0], "decision": "arbitrary"}] + base[1:]):
            csv_write(pred, bad_rows)
            expect_invalid(score_file, pred, out)
        csv_write(pred, [{**r, "decision": "send", "finish_s": 1e8} for r in base])
        score_file(pred, out)
        assert json.loads(out.read_text())["all"]["policies"]["submitted"]["counts"] == {"timeout": len(base)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clocks-only", action="store_true", help="Run timing contract checks without release tables.")
    args = parser.parse_args()
    verify_clocks()
    print("Evidence modes, readiness, finite service times, early trigger access and deadline boundaries passed.")
    if not args.clocks_only:
        verify_release()
        print("All six exported baselines reproduced. Missing, duplicate, invalid and late records checked.")
