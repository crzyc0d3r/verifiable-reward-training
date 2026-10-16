"""Synthetic records, leakage checks, fixed evaluation, and group advantages."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import random

from reward_function import reward_function


def synthetic_records(count: int = 180) -> list[dict]:
    if isinstance(count, bool) or not isinstance(count, int) or not 10 <= count <= 10_000:
        raise ValueError("count must be an integer from 10 through 10000")
    records = []
    for index in range(count):
        a, b = 11 + index, 3 + (index % 17)
        question = f"A box holds {a} red blocks and {b} blue blocks. How many blocks are there?"
        identifier = sha256(question.encode()).hexdigest()[:16]
        answer = str(a + b)
        records.append({
            "id": f"synthetic-{identifier}",
            "data_source": "synthetic-arithmetic",
            "prompt": [{"role": "user", "content": question + ' Put the final answer after "####".'}],
            "ability": "math", "reward_model": {"ground_truth": answer, "style": "custom"},
            "reference_answer": answer,
        })
    return records


def split_records(records: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    identifiers = [record["id"] for record in records]
    prompts = [json.dumps(record["prompt"], sort_keys=True) for record in records]
    if len(set(identifiers)) != len(records) or len(set(prompts)) != len(records):
        raise ValueError("duplicate id or prompt would contaminate the split")
    if len(records) < 10:
        raise ValueError("at least ten records are required")
    rows = list(records)
    random.Random(seed).shuffle(rows)
    validation_count = math.ceil(len(rows) * 0.2)
    validation, remaining = rows[:validation_count], rows[validation_count:]
    random.Random(seed).shuffle(remaining)
    test_count = math.ceil(len(remaining) * 0.1)
    return {"train": remaining[test_count:], "validation": validation, "test": remaining[:test_count]}


def evaluate_predictions(records: list[dict], predictions: dict[str, str]) -> dict:
    identifiers = [record["id"] for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("evaluation record ids must be unique")
    if not records or set(predictions) != set(identifiers):
        raise ValueError("predictions must cover exactly the fixed evaluation record ids")
    results = [reward_function({**record, "response": predictions[record["id"]]}) for record in records]
    columns = [{item["name"]: item["value"] for item in result["metrics_list"]} for result in results]
    count = len(records)
    return {
        "count": count,
        "exact_match": sum(row["numeric_correctness"] for row in columns) / count,
        "parseability": sum(row["answer_parseable"] for row in columns) / count,
        "mean_reward": sum(result["aggregate_reward_score"] for result in results) / count,
        "mean_words": sum(len(value.split()) for value in predictions.values()) / count,
    }


def group_advantages(rewards: list[float]) -> list[float]:
    """Population-normalized relative rewards, not a policy-gradient update."""
    if len(rewards) < 2 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                               or not math.isfinite(x) for x in rewards):
        raise ValueError("a group needs at least two finite numeric rewards")
    mean = sum(rewards) / len(rewards)
    deviation = math.sqrt(sum((value - mean) ** 2 for value in rewards) / len(rewards))
    return [(value - mean) / deviation for value in rewards] if deviation else [0.0] * len(rewards)
