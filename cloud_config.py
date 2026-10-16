"""Dependency-injected construction of the documented SageMaker trainer."""
from __future__ import annotations

MODEL_ID = "huggingface-reasoning-qwen3-06b"


def build_trainer(trainer_class, *, training_dataset, validation_dataset,
                  custom_reward_function, mlflow_resource_arn: str,
                  model_package_group, s3_output_path: str, role: str,
                  session, accept_eula: bool = False):
    """Build, but never start, an RLVRTrainer with previously registered resources."""
    if not mlflow_resource_arn.startswith("arn:aws:sagemaker:"):
        raise ValueError("provide the registered SageMaker MLflow resource ARN")
    if not role.startswith("arn:aws:iam::") or ":role/" not in role:
        raise ValueError("provide a SageMaker execution-role ARN")
    if not s3_output_path.startswith("s3://") or len(s3_output_path.removeprefix("s3://").split("/", 1)[0]) < 3:
        raise ValueError("provide an S3 output path")
    if training_dataset is None or validation_dataset is None or custom_reward_function is None:
        raise ValueError("registered datasets and reward evaluator are required")
    return trainer_class(
        model=MODEL_ID,
        mlflow_resource_arn=mlflow_resource_arn,
        model_package_group=model_package_group,
        custom_reward_function=custom_reward_function,
        training_dataset=training_dataset,
        validation_dataset=validation_dataset,
        s3_output_path=s3_output_path,
        mlflow_experiment_name="qwen3-06b-custom-reward-rlvr",
        base_job_name="custom-reward-rlvr-qwen3-06b",
        sagemaker_session=session,
        accept_eula=accept_eula,
        role=role,
    )
