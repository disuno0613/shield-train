"""The committed SageMaker job definitions under configs/jobs. Nothing here reaches AWS."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
import yaml

from qshield.aws.jobs import JobSpec, JobSpecError, build_request, resolve_command
from qshield.aws.settings import AwsSettings
from qshield.data.build import load_build_config

JOBS = Path("configs/jobs")
NOW = datetime(2026, 12, 5, 9, 30, 15)
IMAGE = "000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-cpu:0123456789ab"


@pytest.fixture
def s() -> AwsSettings:
    return AwsSettings(
        region="eu-central-1",
        bucket="qs-test-bucket",
        role_arn="arn:aws:iam::000000000000:role/qshield-test",
        ecr_cpu="000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-cpu",
        ecr_gpu="000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-gpu",
    )


def test_all_job_configs_load():
    paths = sorted(JOBS.glob("*.yaml"))
    assert {p.name for p in paths} == {
        "build-dataset.yaml",
        "build-dataset-smoke.yaml",
        "build-dataset-llm-smoke.yaml",
        "build-unlabeled.yaml",
        "fetch-raw.yaml",
    }
    for path in paths:
        JobSpec.load(path)


@pytest.mark.parametrize("path", sorted(JOBS.glob("*.yaml")), ids=lambda p: p.name)
def test_no_job_config_reuses_a_name_for_input_and_output(path):
    """SageMaker rejects a job whose input and output names collide, so every config must keep them apart."""
    spec = JobSpec.load(path)
    assert set(spec.inputs).isdisjoint(spec.outputs), f"{path.name}: {sorted(set(spec.inputs) & set(spec.outputs))}"


def test_build_dataset_request_resolves(s):
    spec = JobSpec.load(JOBS / "build-dataset.yaml")
    request = build_request(spec, s, IMAGE, NOW)

    outputs = {o["OutputName"]: o["S3Output"] for o in request["ProcessingOutputConfig"]["Outputs"]}
    assert outputs["dataset"]["S3Uri"] == "s3://qs-test-bucket/datasets/qshield-ner/"
    assert outputs["dataset"]["S3UploadMode"] == "EndOfJob"
    assert outputs["cache"]["S3UploadMode"] == "Continuous"
    assert request["AppSpecification"]["ContainerEntrypoint"][:2] == ["qshield", "build-dataset"]
    assert request["ProcessingResources"]["ClusterConfig"]["InstanceType"] == "ml.m5.xlarge"
    assert request["ProcessingResources"]["ClusterConfig"]["VolumeSizeInGB"] == 50
    assert request["StoppingCondition"]["MaxRuntimeInSeconds"] == 86400


def test_build_dataset_smoke_has_no_inputs_or_cache(s):
    spec = JobSpec.load(JOBS / "build-dataset-smoke.yaml")
    assert spec.inputs == {}
    assert set(spec.outputs) == {"dataset"}
    assert spec.dataset_version == "smoke-1"
    assert "--no-llm" in spec.command
    assert spec.max_runtime_s == 1800
    request = build_request(spec, s, IMAGE, NOW)
    assert "ProcessingInputs" not in request


def test_build_dataset_llm_smoke_round_trips_the_cache(s):
    spec = JobSpec.load(JOBS / "build-dataset-llm-smoke.yaml")
    assert spec.inputs == {"cache-seed": "cache"}
    assert set(spec.outputs) == {"dataset", "cache"}
    assert spec.continuous_outputs == ["cache"]
    assert spec.dataset_version == "smoke-llm-1"
    assert spec.max_runtime_s == 3600
    assert spec.instance_type == "ml.m5.xlarge"

    command = resolve_command(spec, s)
    assert command[command.index("--version") + 1] == "smoke-llm-1"
    assert command[command.index("--llm-cache") + 1] == "/opt/ml/processing/output/cache"
    assert command[command.index("--llm-cache-seed") + 1] == "/opt/ml/processing/input/cache-seed"

    request = build_request(spec, s, IMAGE, NOW)
    outputs = {o["OutputName"]: o["S3Output"] for o in request["ProcessingOutputConfig"]["Outputs"]}
    assert outputs["cache"]["S3UploadMode"] == "Continuous"
    assert outputs["dataset"]["S3UploadMode"] == "EndOfJob"
    assert outputs["dataset"]["S3Uri"] == "s3://qs-test-bucket/datasets/qshield-ner/"
    assert request["ProcessingInputs"][0]["InputName"] == "cache-seed"
    assert request["ProcessingInputs"][0]["S3Input"]["S3Uri"] == "s3://qs-test-bucket/cache/llm/"


def test_llm_smoke_config_is_small_and_uses_the_configured_model():
    cfg = load_build_config(Path("configs/dataset/smoke-llm.yaml"))
    assert cfg.llm.enabled is True
    assert cfg.llm.model_id == "global.amazon.ergo-1.0"
    assert cfg.llm.max_tokens == 4096
    assert 10 <= cfg.llm.n_train + cfg.llm.n_test <= 20


def test_build_unlabeled_reads_dataset_and_writes_unlabeled_version(s):
    spec = JobSpec.load(JOBS / "build-unlabeled.yaml")
    assert spec.kind == "processing"
    assert spec.inputs == {"source-dataset": "dataset:v1"}
    assert spec.outputs == {"dataset": "dataset"}
    assert spec.dataset_version == "v1-unlabeled"
    assert "--dataset-dir" in spec.command
    assert resolve_command(spec, s)[-1] == "v1-unlabeled"
    assert resolve_command(spec, s)[resolve_command(spec, s).index("--dataset-dir") + 1] == (
        "/opt/ml/processing/input/source-dataset"
    )
    request = build_request(spec, s, IMAGE, NOW)
    assert request["ProcessingInputs"][0]["InputName"] == "source-dataset"
    assert request["ProcessingInputs"][0]["S3Input"]["S3Uri"] == "s3://qs-test-bucket/datasets/qshield-ner/v1/"
    assert request["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3Uri"] == (
        "s3://qs-test-bucket/datasets/qshield-ner/"
    )


def test_version_mismatch_rejected(tmp_path):
    data = yaml.safe_load((JOBS / "build-dataset.yaml").read_text(encoding="utf-8"))
    data["command"][data["command"].index("--version") + 1] = "v2"
    bad = tmp_path / "build-dataset-v2.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(JobSpecError, match="does not match dataset_version v1"):
        JobSpec.load(bad)


def test_fetch_raw_request_writes_raw_prefix(s):
    spec = JobSpec.load(JOBS / "fetch-raw.yaml")
    assert spec.kind == "processing"
    assert spec.image == "cpu"
    assert spec.inputs == {}
    assert spec.outputs == {"raw": "raw"}
    assert spec.max_runtime_s == 7200
    assert spec.volume_gb == 50

    command = resolve_command(spec, s)
    assert command[:2] == ["fetch", "collection3"]
    assert command[command.index("--raw-root") + 1] == "/opt/ml/processing/output/raw"

    request = build_request(spec, s, IMAGE, NOW)
    assert "ProcessingInputs" not in request
    assert request["AppSpecification"]["ContainerEntrypoint"][:2] == ["qshield", "fetch"]
    (output,) = request["ProcessingOutputConfig"]["Outputs"]
    assert output["S3Output"]["S3Uri"] == "s3://qs-test-bucket/raw/"
    assert output["S3Output"]["S3UploadMode"] == "EndOfJob"
    assert request["ProcessingResources"]["ClusterConfig"]["InstanceType"] == "ml.m5.xlarge"
    assert request["ProcessingResources"]["ClusterConfig"]["VolumeSizeInGB"] == 50
    assert request["StoppingCondition"]["MaxRuntimeInSeconds"] == 7200
    assert "HF_TOKEN" not in request["Environment"]
