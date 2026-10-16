from copy import deepcopy
from decimal import Decimal
import json
import unittest

from cloud_config import MODEL_ID, build_trainer
from experiment import evaluate_predictions, group_advantages, split_records, synthetic_records
from reward_function import decimal_answer, final_answer, lambda_handler, reward_function


class VerifierTests(unittest.TestCase):
    def record(self, response="Six groups of seven items gives forty two total items. #### 42", reference="42"):
        return {"id": "rollout-1", "reference_answer": reference,
                "messages": [{"role": "assistant", "content": response}]}

    def test_correct_answer_and_response_contract(self):
        output = lambda_handler([self.record()], None)
        self.assertEqual(output["statusCode"], 200)
        results = json.loads(output["body"])
        self.assertEqual(results[0]["aggregate_reward_score"], 1.0)
        self.assertEqual(set(results[0]), {"id", "aggregate_reward_score", "metrics_list"})
        self.assertEqual(results[0]["id"], "rollout-1")

    def test_wrong_answer_can_earn_shaping_but_not_correctness(self):
        result = reward_function(self.record("Here are enough words to satisfy the weak proxy. #### 99"))
        self.assertEqual(result["aggregate_reward_score"], 0.4)
        metrics = {item["name"]: item["value"] for item in result["metrics_list"]}
        self.assertEqual(metrics["numeric_correctness"], 0)
        self.assertEqual(metrics["answer_parseable"], 1)

    def test_exact_decimal_and_grouping(self):
        self.assertEqual(decimal_answer("1,200.00"), Decimal("1200"))
        self.assertEqual(reward_function(self.record("#### -2.50", "-2.5"))["aggregate_reward_score"], 0.9)
        for value in ("1,00", "42junk", "NaN", "Infinity", True, None, "4e2"):
            with self.subTest(value=value):
                self.assertIsNone(decimal_answer(value))

    def test_unique_marker_and_missing_marker_fallback(self):
        self.assertEqual(final_answer("The result is 42"), (Decimal("42"), False))
        self.assertEqual(final_answer("#### 42 #### 99"), (None, False))
        self.assertEqual(final_answer("#### 42 extra numbers 99"), (None, False))
        self.assertEqual(final_answer("Value 1,00"), (None, False))
        result = reward_function(self.record("The result is 42"))
        self.assertEqual(result["aggregate_reward_score"], 0.8)

    def test_bad_batches_fail_atomically(self):
        for event in (None, [], [None], [self.record(), {}],
                      [self.record(), self.record()], {"body": "not-json"},
                      [self.record(reference="")], [self.record(reference=True)]):
            with self.subTest(event=event):
                output = lambda_handler(event, None)
                self.assertEqual(output["statusCode"], 400)
                self.assertNotIsInstance(json.loads(output["body"]), list)

    def test_api_gateway_body_is_supported(self):
        output = lambda_handler({"body": json.dumps([self.record()])}, None)
        self.assertEqual(output["statusCode"], 200)

    def test_fixed_disjoint_split_and_no_input_mutation(self):
        records = synthetic_records()
        original = deepcopy(records)
        splits = split_records(records)
        self.assertEqual({name: len(rows) for name, rows in splits.items()},
                         {"train": 129, "validation": 36, "test": 15})
        self.assertEqual(splits, split_records(records))
        self.assertEqual(records, original)
        identifiers = [{record["id"] for record in rows} for rows in splits.values()]
        self.assertFalse(identifiers[0] & identifiers[1] or identifiers[0] & identifiers[2] or identifiers[1] & identifiers[2])
        with self.assertRaises(ValueError):
            split_records(records + [records[0]])

    def test_evaluation_rejects_missing_or_extra_predictions(self):
        records = split_records(synthetic_records())["test"]
        predictions = {record["id"]: "#### " + record["reference_answer"] for record in records}
        self.assertEqual(evaluate_predictions(records, predictions)["exact_match"], 1)
        predictions["training-leak"] = "#### 0"
        with self.assertRaises(ValueError):
            evaluate_predictions(records, predictions)

    def test_group_normalization_and_constant_group(self):
        self.assertEqual(group_advantages([0.5, 0.5]), [0, 0])
        values = group_advantages([0, 1])
        self.assertEqual(values, [-1, 1])
        for bad in ([1], [0, float("nan")], [True, 1]):
            with self.assertRaises(ValueError):
                group_advantages(bad)

    def test_duplicate_evaluation_records_cannot_inflate_metrics(self):
        record = synthetic_records()[0]
        with self.assertRaisesRegex(ValueError, "ids must be unique"):
            evaluate_predictions([record, record], {record["id"]: "#### " + record["reference_answer"]})

    def test_cloud_adapter_constructs_but_never_launches_trainer(self):
        calls = []
        class FakeTrainer:
            def __init__(self, **kwargs):
                calls.append(kwargs)
            def train(self, **kwargs):
                raise AssertionError("No training job may be launched by construction")
        resources = dict(
            training_dataset=object(), validation_dataset=object(), custom_reward_function=object(),
            model_package_group=object(), mlflow_resource_arn="arn:aws:sagemaker:us-west-2:123456789012:mlflow-app/demo",
            s3_output_path="s3://example-bucket/model-output", role="arn:aws:iam::123456789012:role/ExampleRole",
            session=object(),
        )
        build_trainer(FakeTrainer, **resources)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], MODEL_ID)
        self.assertIs(calls[0]["custom_reward_function"], resources["custom_reward_function"])
        self.assertFalse(calls[0]["accept_eula"])
        self.assertNotIn("instance_type", calls[0])
        with self.assertRaises(ValueError):
            build_trainer(FakeTrainer, **{**resources, "s3_output_path": "https://invalid"})


if __name__ == "__main__":
    unittest.main()
