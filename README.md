# Verifiable Reward Training

Build and test the executable reward at the center of an arithmetic reinforcement-learning workflow. The project prepares prompt/reference records, scores generated answers through a SageMaker-compatible evaluator boundary, checks a fixed held-out split, and constructs the documented serverless RLVR trainer configuration.

The complete default workflow runs locally with Python 3.10+ and no dependencies, credentials, model downloads, GPU, or cloud resources. Its fabricated rollout comparisons demonstrate evaluation plumbing. **No language model is loaded, trained, or evaluated by the offline demonstration.** Reported fixture accuracy is not evidence of a training improvement. The group-relative advantage example normalizes rewards; it does not implement GRPO optimization.

## Run locally

```bash
python -m pip install -r requirements.txt
python app.py demo
python app.py score examples/rollouts.json
python app.py prepare --output generated/data
python -m unittest discover -s tests -v
```

`prepare` generates 180 synthetic arithmetic records and a deterministic, disjoint 129/36/15 train/validation/test partition. It matches the reference workflow's split proportions and counts, using an independent standard-library shuffle rather than reproducing scikit-learn's exact membership. The records are synthetic, not GSM8K samples. Each contains an id, user prompt, numeric `reference_answer`, reward-model metadata, and ability label. The reference answer stays outside the prompt.

`score` reads a batch of rollouts and prints the evaluator response. It accepts a direct list, a single record, or an API Gateway-style object whose `body` contains the JSON list. Each valid rollout returns `id`, `aggregate_reward_score`, and `metrics_list` in a JSON list inside a response with `statusCode: 200`. Malformed input, missing references, duplicate rollout ids, and invalid record shapes reject the entire batch with status 400 and no partial scores.

## Reward and verification

| Component | Weight | Meaning |
| --- | --- | --- |
| Numeric correctness | 0.6 | The extracted answer equals the reference using exact decimal arithmetic. |
| Parseability | 0.2 | A complete numeric answer can be extracted. |
| Final-answer format | 0.1 | A single `####` marker is followed only by a valid numeric answer. |
| Reasoning proxy | 0.1 | At least eight whitespace-separated words precede the marker. |

The last component measures length, not reasoning quality. A wrong answer can earn 0.4 from shaping alone. The demo and tests expose correctness, parseability, response length, and aggregate reward separately so that improving proxy metrics cannot silently become an accuracy claim.

The verifier supports signed numbers, correctly comma-grouped integers, and decimals such as `1,200.00`. Without a final marker, it falls back to the final complete numeric token, matching the reference workflow's fallback policy. With a marker, this implementation deliberately tightens parsing: repeated markers, trailing content, malformed comma grouping, exponent notation, NaN, infinity, and partial number matches are rejected. It also requires a valid reference for every rollout instead of allowing shaping rewards without ground truth. These are explicit hardening differences from the public workshop scorer; this is an independent implementation of its contract, not a byte-for-byte copy.

Evaluation requires exactly one prediction for every fixed held-out id. The same reward parser evaluates both sets of fabricated outputs. Preserve the actual model revision, dataset membership, seed, temperature, token limit, reward code, and raw generations before making a real before/after claim. A separate MATH benchmark does not substitute for evaluating the untouched base and customized model on the same held-out experiment.

```mermaid
flowchart TD
    D["Prompt and numeric reference"] --> S["Fixed disjoint dataset split"]
    S --> R["Generated rollout records"]
    R --> V["Numeric verifier and reward components"]
    V --> E["Fixed held-out evaluation"]
    V --> A["Relative reward example"]
    V --> C["Optional registered cloud evaluator"]
    C --> T["SageMaker RLVR trainer configuration"]
```

## Optional real SageMaker workflow

The public reference is [AWS serverless model customization, custom-reward RLVR lab](https://github.com/aws-samples/generative-ai-on-amazon-sagemaker/tree/main/workshops/serverless-model-customization-with-sagemaker-ai/lab-3b-custom-reward-function-rlvr). The implementation was checked against commit `c05475ac769a422acad50b5ca3905ff5afd81b38`. Its verified model identifier is `huggingface-reasoning-qwen3-06b`.

Run the reference notebooks in an appropriately configured SageMaker Studio environment to perform actual model customization. They cover preparation, evaluator registration, RLVR training, managed evaluation, endpoint deployment, and cleanup. The current checked-in workshop versions include `sagemaker==3.21.0` and `datasets==5.0.0`; `requirements-cloud.txt` records those optional versions. Use the rest of the upstream lab's requirements for its complete managed environment.

The verified registration and training calls are:

```python
from sagemaker.ai_registry.air_constants import REWARD_FUNCTION
from sagemaker.ai_registry.dataset import CustomizationTechnique, DataSet
from sagemaker.ai_registry.evaluator import Evaluator
from sagemaker.train.rlvr_trainer import RLVRTrainer
from cloud_config import build_trainer

# sess, role, dataset S3 paths, MLflow ARN, and model package group must
# already exist in your AWS account, as configured by the reference workshop.
training = DataSet.create(
    name="arithmetic-train", source=train_s3_path,
    customization_technique=CustomizationTechnique.RLVR, wait=True,
)
validation = DataSet.create(
    name="arithmetic-validation", source=validation_s3_path,
    customization_technique=CustomizationTechnique.RLVR, wait=True,
)
reward = Evaluator.create(
    name="arithmetic-rf", type=REWARD_FUNCTION, source="reward_function.py",
    role=role, sagemaker_session=sess, wait=True,
)
trainer = build_trainer(
    RLVRTrainer, training_dataset=training, validation_dataset=validation,
    custom_reward_function=reward, mlflow_resource_arn=mlflow_app_arn,
    model_package_group=model_package_group, s3_output_path=output_path,
    role=role, session=sess, accept_eula=True,
)
# Start only when you intend to create a real, billable customization job.
job = trainer.train(wait=False)
```

That snippet is an integration example, not a standalone cloud provisioning script: its resources and role come from the upstream setup notebooks. `accept_eula=True` should reflect your acceptance of the model's applicable terms. `build_trainer` constructs a trainer only; it never calls `train`, creates datasets, provisions an endpoint, or makes AWS requests by itself. The tests inject a fake trainer and do not import or contact AWS.

For the full run, use the upstream 180-record GSM8K preparation or a reviewed dataset of your own; never treat synthetic smoke data as representative evaluation. Register the tested scorer as an evaluator and provide that resource through `custom_reward_function`. Keep baseline and customized inference prompts and decoding settings identical. After saving real evaluation artifacts, follow the lab's deployment and reverse-order cleanup steps if endpoint testing is required. No cloud training, inference, deployment, or performance claims were validated in this local run.

## CODE MAP

| File | Responsibility and connection |
| --- | --- |
| `app.py` | CLI for the local demonstration, synthetic JSONL preparation, and evaluator-batch scoring. |
| `reward_function.py` | Exact decimal parsing, individual rollout rewards, component metrics, and the SageMaker-compatible Lambda boundary. |
| `experiment.py` | Synthetic prompt/reference generation, contamination checks, deterministic partitioning, fixed-id evaluation, and relative reward normalization. |
| `cloud_config.py` | Dependency-injected construction of the verified SageMaker RLVRTrainer configuration without starting a job. |
| `examples/rollouts.json` | Small canonical rollout batch with correct, wrong-but-shaped, decimal, and missing-marker examples. |
| `tests/test_verifier.py` | Verifies parser edge cases, shaping failures, batch atomicity, disjoint splits, evaluation coverage, and mocked cloud configuration. |
| `requirements.txt` | Documents that the offline path uses only the standard library. |
| `requirements-cloud.txt` | Optional SDK versions checked in the reference lab. |
| `.gitignore` | Excludes bytecode, environments, generated datasets, checkpoints, and downloaded model weights. |
