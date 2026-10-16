"""Run the fully local verifier and fixed-evaluation demonstration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment import evaluate_predictions, group_advantages, split_records, synthetic_records
from reward_function import lambda_handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo")
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--output", type=Path, default=Path("generated/data"))
    score = subparsers.add_parser("score")
    score.add_argument("batch", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        response = lambda_handler(json.loads(args.batch.read_text()), None)
        print(json.dumps(response, indent=2))
        raise SystemExit(0 if response["statusCode"] == 200 else 1)
    splits = split_records(synthetic_records())
    if args.command == "prepare":
        args.output.mkdir(parents=True, exist_ok=True)
        for name, records in splits.items():
            (args.output / f"{name}.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        print(json.dumps({name: len(records) for name, records in splits.items()}, indent=2))
        return
    heldout = splits["test"]
    # These fabricated outputs test the evaluator; no training or model inference occurs.
    baseline, candidate = {}, {}
    for index, record in enumerate(heldout):
        answer = record["reference_answer"]
        baseline[record["id"]] = f"#### {answer if index % 3 == 0 else int(answer) + 1}"
        candidate[record["id"]] = f"We count all red blocks and blue blocks together. #### {answer if index % 3 else int(answer) + 1}"
    report = {
        "mode": "SYNTHETIC ROLLOUT FIXTURES: no model loaded, trained, or evaluated",
        "split_counts": {name: len(records) for name, records in splits.items()},
        "evaluation_ids": [record["id"] for record in heldout],
        "baseline_fixture": evaluate_predictions(heldout, baseline),
        "candidate_fixture": evaluate_predictions(heldout, candidate),
        "relative_advantage_example": group_advantages([0.1, 0.4, 1.0, 0.4]),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
