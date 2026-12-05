"""AWS settings: ``configs/aws.yaml`` merged with the git-ignored ``configs/aws.local.yaml``.

The local file holds the CloudFormation stack outputs written by ``sync_outputs``. Inside SageMaker
jobs ``AwsSettings.from_env`` is used instead, and it sets ``profile=None`` so the execution role applies.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import yaml

DEFAULT_CONFIG = Path("configs/aws.yaml")
LOCAL_CONFIG_NAME = "aws.local.yaml"
DEFAULT_PROFILE = "qshield"
_REQUIRED_OUTPUTS = ("bucket", "role_arn", "ecr_cpu", "ecr_gpu")
_OUTPUT_FIELDS = {
    "BucketName": "bucket",
    "RoleArn": "role_arn",
    "EcrCpuUri": "ecr_cpu",
    "EcrGpuUri": "ecr_gpu",
    "MlflowArn": "mlflow_arn",
}
_SYNC_HINT = "run: qshield aws sync-outputs"


class SettingsError(RuntimeError):
    """Raised when AWS settings are missing, incomplete or malformed."""


def _env_profile() -> str | None:
    """``AWS_PROFILE`` if set to a non-empty value, else None (an empty value counts as unset)."""
    return os.environ.get("AWS_PROFILE") or None


@dataclass(frozen=True)
class AwsSettings:
    region: str
    stack_name: str = "QShieldStack"
    bucket: str | None = None
    role_arn: str | None = None
    ecr_cpu: str | None = None
    ecr_gpu: str | None = None
    mlflow_arn: str | None = None
    hf_secret_id: str = "qshield/hf-token"
    dataset_prefix: str = "datasets/qshield-ner"
    raw_prefix: str = "raw"
    cache_prefix: str = "cache/llm"
    profile: str | None = None

    def session(self) -> boto3.Session:
        """The boto3 session every AWS client in this project is created from."""
        return boto3.Session(profile_name=self.profile, region_name=self.region)

    @classmethod
    def load(cls, path: Path | None = None, *, require_outputs: bool = True) -> AwsSettings:
        """Merge ``path`` (default ``configs/aws.yaml``) with the ``aws.local.yaml`` beside it.

        The local file wins. A non-empty ``AWS_PROFILE`` overrides the profile from the file.
        """
        path = Path(path) if path is not None else DEFAULT_CONFIG
        if not path.is_file():
            raise SettingsError(f"missing settings file {path}")
        merged: dict[str, Any] = _read_yaml(path)
        merged.update(_read_yaml(path.parent / LOCAL_CONFIG_NAME))
        if _env_profile() is not None:
            merged["profile"] = _env_profile()
        if require_outputs:
            missing = [key for key in _REQUIRED_OUTPUTS if not merged.get(key)]
            if missing:
                raise SettingsError(f"missing stack outputs {missing}: {_SYNC_HINT}")
        return _from_mapping(merged, f"{path} and {path.parent / LOCAL_CONFIG_NAME}")

    @classmethod
    def from_env(cls) -> AwsSettings:
        """Settings for code running inside a SageMaker job. No profile: the execution role applies."""
        bucket = os.environ.get("QSHIELD_BUCKET")
        if not bucket:
            raise SettingsError("QSHIELD_BUCKET is not set")
        try:
            region = os.environ["AWS_REGION"]
        except KeyError as exc:
            raise SettingsError("AWS_REGION is not set") from exc
        return cls(
            region=region,
            bucket=bucket,
            mlflow_arn=os.environ.get("QSHIELD_MLFLOW_ARN") or None,
            hf_secret_id=os.environ.get("QSHIELD_HF_SECRET_ID", "qshield/hf-token"),
            profile=None,
        )


def sync_outputs(
    stack_name: str,
    region: str,
    path: Path,
    cfn: Any = None,
    profile: str | None = None,
) -> AwsSettings:
    """Write the outputs of CloudFormation stack ``stack_name`` to ``path`` (``aws.local.yaml``).

    Without ``cfn`` the client comes from ``boto3.Session(profile_name=profile, region_name=region)``.
    ``profile`` defaults to ``AWS_PROFILE`` (if non-empty) or ``qshield``.
    """
    profile = profile or _env_profile() or DEFAULT_PROFILE
    cfn = cfn or boto3.Session(profile_name=profile, region_name=region).client("cloudformation")
    stacks = cfn.describe_stacks(StackName=stack_name)["Stacks"]
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stacks[0].get("Outputs", [])}

    values: dict[str, str] = {}
    for output_key, field_name in _OUTPUT_FIELDS.items():
        if output_key in outputs:
            values[field_name] = outputs[output_key]
        elif field_name in _REQUIRED_OUTPUTS:
            raise SettingsError(f"stack {stack_name} has no output {output_key}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(values, sort_keys=True), encoding="utf-8")

    defaults = _read_yaml(path.parent / "aws.yaml")
    defaults.update(values)
    defaults.update(region=region, stack_name=stack_name, profile=profile)
    return _from_mapping(defaults, str(path))


def _from_mapping(merged: dict[str, Any], source: str) -> AwsSettings:
    """Build settings from a YAML mapping, naming any unknown or missing key in the error."""
    known = {field.name for field in dataclasses.fields(AwsSettings)}
    unknown = sorted(set(merged) - known)
    if unknown:
        raise SettingsError(f"unknown key(s) {unknown} in {source}")
    if not merged.get("region"):
        raise SettingsError(f"missing key 'region' in {source}")
    return AwsSettings(**merged)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must contain a mapping")
    return data
