"""Numeric rewards with the public SageMaker evaluator response contract."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import re

NUMERIC = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER_TOKEN = re.compile(rf"(?<![\w.,])({NUMERIC})(?![\w.,])")
EXACT_NUMBER = re.compile(rf"{NUMERIC}")


def decimal_answer(value: object) -> Decimal | None:
    """Read one whole finite decimal; reject fragments and malformed grouping."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    text = str(value).strip()
    if not EXACT_NUMBER.fullmatch(text):
        return None
    try:
        result = Decimal(text.replace(",", ""))
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def final_answer(response: str) -> tuple[Decimal | None, bool]:
    """Prefer a unique final marker; otherwise use the last complete number."""
    marker_count = response.count("####")
    if marker_count:
        if marker_count != 1:
            return None, False
        result = decimal_answer(response.split("####", 1)[1])
        return result, result is not None
    matches = list(NUMBER_TOKEN.finditer(response))
    return (decimal_answer(matches[-1].group(1)), False) if matches else (None, False)


def response_text(record: dict) -> str:
    if "response" in record:
        if not isinstance(record["response"], str):
            raise ValueError("response must be a string")
        return record["response"]
    messages = record.get("messages", [])
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    response = ""
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("message must be an object")
        if message.get("role") == "assistant":
            if not isinstance(message.get("content"), str):
                raise ValueError("assistant content must be a string")
            response = message["content"]
    return response


def reward_function(record: dict, index: int = 0) -> dict:
    """Score a rollout; shaping is observable separately from correctness."""
    if not isinstance(record, dict):
        raise ValueError("each record must be an object")
    identifier = record.get("id")
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("each record needs a nonempty string id")
    expected = decimal_answer(record.get("reference_answer"))
    if expected is None:
        raise ValueError("reference_answer must be a complete finite decimal")
    response = response_text(record)
    predicted, formatted = final_answer(response)
    correctness = float(predicted is not None and predicted == expected)
    parseability = float(predicted is not None)
    reasoning = float(len(response.split("####", 1)[0].strip().split()) >= 8)
    values = {
        "numeric_correctness": correctness,
        "answer_parseable": parseability,
        "reference_available": 1.0,
        "final_answer_format": float(formatted),
        "reasoning_present": reasoning,
    }
    reward = round(0.6 * correctness + 0.2 * parseability + 0.1 * formatted + 0.1 * reasoning, 4)
    return {
        "id": identifier,
        "aggregate_reward_score": reward,
        "metrics_list": [
            {"name": name, "value": value,
             "type": "Reward" if name in {"numeric_correctness", "answer_parseable"} else "Metric"}
            for name, value in values.items()
        ],
    }


def lambda_handler(event: object, context: object) -> dict:
    """Return an API Gateway-style response containing one result per id."""
    try:
        records = event
        if isinstance(event, dict):
            records = event.get("body", [event])
            if isinstance(records, str):
                records = json.loads(records)
        if not isinstance(records, list) or not records:
            raise ValueError("event must contain a nonempty record list")
        results = [reward_function(record, index) for index, record in enumerate(records)]
        identifiers = [result["id"] for result in results]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("duplicate rollout ids")
        return {"statusCode": 200, "headers": {"Content-Type": "application/json"},
                "body": json.dumps(results, allow_nan=False)}
    except (ValueError, TypeError, KeyError):
        return {"statusCode": 400, "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"error": "Invalid batch, rollout, or reference answer"})}
