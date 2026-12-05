import boto3
import pytest
import yaml
from moto import mock_aws

from qshield.aws import settings as settings_mod
from qshield.aws.settings import AwsSettings, SettingsError, sync_outputs

BASE = {
    "region": "eu-central-1",
    "stack_name": "QShieldStack",
    "profile": "qshield",
    "hf_secret_id": "qshield/hf-token",
    "dataset_prefix": "datasets/qshield-ner",
    "raw_prefix": "raw",
    "cache_prefix": "cache/llm",
}
OUTPUTS = {
    "bucket": "qshield-test-bucket",
    "role_arn": "arn:aws:iam::123456789012:role/QShieldJobRole",
    "ecr_cpu": "123456789012.dkr.ecr.eu-central-1.amazonaws.com/qshield-cpu",
    "ecr_gpu": "123456789012.dkr.ecr.eu-central-1.amazonaws.com/qshield-gpu",
    "mlflow_arn": "arn:aws:sagemaker:eu-central-1:123456789012:mlflow-tracking-server/qshield",
}
_RESOURCE = {"Placeholder": {"Type": "AWS::SNS::Topic"}}
TEMPLATE_OUTPUTS = {
    "BucketName": OUTPUTS["bucket"],
    "RoleArn": OUTPUTS["role_arn"],
    "EcrCpuUri": OUTPUTS["ecr_cpu"],
    "EcrGpuUri": OUTPUTS["ecr_gpu"],
    "MlflowArn": OUTPUTS["mlflow_arn"],
}


def _write(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def _stack_template(outputs):
    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Resources": _RESOURCE,
        "Outputs": {key: {"Value": value} for key, value in outputs.items()},
    }


def test_load_unknown_key_raises(tmp_path):
    _write(tmp_path / "aws.yaml", {**BASE, "bukcet": "typo-bucket"})
    _write(tmp_path / "aws.local.yaml", OUTPUTS)

    with pytest.raises(SettingsError, match="bukcet"):
        AwsSettings.load(tmp_path / "aws.yaml")


def test_load_missing_region_raises(tmp_path):
    _write(tmp_path / "aws.yaml", {k: v for k, v in BASE.items() if k != "region"})
    _write(tmp_path / "aws.local.yaml", OUTPUTS)

    with pytest.raises(SettingsError, match="region"):
        AwsSettings.load(tmp_path / "aws.yaml")


def test_empty_aws_profile_is_unset(tmp_path, monkeypatch):
    _write(tmp_path / "aws.yaml", BASE)
    _write(tmp_path / "aws.local.yaml", OUTPUTS)
    monkeypatch.setenv("AWS_PROFILE", "")

    assert AwsSettings.load(tmp_path / "aws.yaml").profile == "qshield"


@pytest.mark.parametrize(("env_profile", "expected"), [("", "qshield"), ("other", "other")])
def test_sync_outputs_default_client_uses_profile_session(tmp_path, monkeypatch, env_profile, expected):
    calls = []

    class FakeCfn:
        def describe_stacks(self, StackName):
            outputs = [{"OutputKey": k, "OutputValue": v} for k, v in TEMPLATE_OUTPUTS.items()]
            return {"Stacks": [{"StackName": StackName, "Outputs": outputs}]}

    class RecordingSession:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def client(self, service_name):
            assert service_name == "cloudformation"
            return FakeCfn()

    monkeypatch.setattr(settings_mod.boto3, "Session", RecordingSession)
    monkeypatch.setenv("AWS_PROFILE", env_profile)

    settings = sync_outputs("QShieldStack", "eu-central-1", tmp_path / "aws.local.yaml")

    assert calls == [{"profile_name": expected, "region_name": "eu-central-1"}]
    assert settings.profile == expected


def test_load_merges_local_over_defaults(tmp_path):
    _write(tmp_path / "aws.yaml", {**BASE, "bucket": "base-bucket"})
    _write(tmp_path / "aws.local.yaml", {**OUTPUTS, "bucket": "local-bucket"})

    settings = AwsSettings.load(tmp_path / "aws.yaml")

    assert settings.bucket == "local-bucket"
    assert settings.region == "eu-central-1"
    assert settings.role_arn == OUTPUTS["role_arn"]


def test_load_missing_outputs_raises(tmp_path):
    _write(tmp_path / "aws.yaml", BASE)
    with pytest.raises(SettingsError, match="qshield aws sync-outputs"):
        AwsSettings.load(tmp_path / "aws.yaml")


def test_load_profile_comes_from_yaml_and_aws_profile_overrides(tmp_path, monkeypatch):
    _write(tmp_path / "aws.yaml", BASE)
    _write(tmp_path / "aws.local.yaml", OUTPUTS)
    assert AwsSettings.load(tmp_path / "aws.yaml").profile == "qshield"

    monkeypatch.setenv("AWS_PROFILE", "other")
    assert AwsSettings.load(tmp_path / "aws.yaml").profile == "other"


@mock_aws
def test_sync_outputs_writes_local_file(tmp_path):
    cfn = boto3.client("cloudformation", region_name="eu-central-1")
    cfn.create_stack(StackName="QShieldStack", TemplateBody=yaml.safe_dump(_stack_template(TEMPLATE_OUTPUTS)))
    path = tmp_path / "aws.local.yaml"

    settings = sync_outputs("QShieldStack", "eu-central-1", path, cfn=cfn)

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == OUTPUTS
    assert settings.bucket == OUTPUTS["bucket"]
    assert settings.mlflow_arn == OUTPUTS["mlflow_arn"]


@mock_aws
def test_sync_outputs_mlflow_is_optional(tmp_path):
    outputs = {k: v for k, v in TEMPLATE_OUTPUTS.items() if k != "MlflowArn"}
    cfn = boto3.client("cloudformation", region_name="eu-central-1")
    cfn.create_stack(StackName="QShieldStack", TemplateBody=yaml.safe_dump(_stack_template(outputs)))
    path = tmp_path / "aws.local.yaml"

    settings = sync_outputs("QShieldStack", "eu-central-1", path, cfn=cfn)

    assert settings.mlflow_arn is None
    assert "mlflow_arn" not in yaml.safe_load(path.read_text(encoding="utf-8"))


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("QSHIELD_BUCKET", "env-bucket")
    monkeypatch.setenv("QSHIELD_MLFLOW_ARN", OUTPUTS["mlflow_arn"])
    monkeypatch.setenv("QSHIELD_HF_SECRET_ID", "env/hf-secret")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_PROFILE", "other")

    settings = AwsSettings.from_env()

    assert settings.profile is None
    assert settings.bucket == "env-bucket"
    assert settings.mlflow_arn == OUTPUTS["mlflow_arn"]
    assert settings.hf_secret_id == "env/hf-secret"
    assert settings.region == "eu-west-1"


def test_settings_from_env_defaults_secret_id(monkeypatch):
    monkeypatch.setenv("QSHIELD_BUCKET", "env-bucket")
    monkeypatch.setenv("AWS_REGION", "eu-central-1")
    monkeypatch.delenv("QSHIELD_HF_SECRET_ID", raising=False)

    assert AwsSettings.from_env().hf_secret_id == "qshield/hf-token"


def test_session_uses_profile_and_region(tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.write_text("[profile qshield]\nregion = eu-central-1\n", encoding="utf-8")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))

    session = AwsSettings(region="eu-central-1", profile="qshield").session()

    assert session.profile_name == "qshield"
    assert session.region_name == "eu-central-1"
