"""Job specs, placeholders, the request builder, the preflight checks and the launcher.

Nothing here reaches real AWS: SageMaker, service-quotas and ECR are stubbed with botocore ``Stubber``, S3 with moto.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path

import boto3
import pytest
import yaml
from botocore.stub import Stubber
from moto import mock_aws
from typer.testing import CliRunner

from qshield import cli
from qshield.aws.jobs import (
    JobSpec,
    JobSpecError,
    JobState,
    LaunchError,
    PreflightError,
    TokenInSpecError,
    build_request,
    describe_job,
    job_name,
    launch,
    preflight,
    resolve_command,
)
from qshield.aws.settings import AwsSettings

REGION = "eu-central-1"
BUCKET = "qs-test-bucket"
NOW = datetime(2026, 12, 5, 9, 30, 15)
TAG = "0123456789ab"
ECR_CPU = "000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-cpu"
ECR_GPU = "000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-gpu"
ROLE = "arn:aws:iam::000000000000:role/qshield-test"
INSTANCE = "ml.m5.xlarge"
PROC_QUOTA = "ml.m5.xlarge for processing job usage"
SPOT_QUOTA = "ml.g5.xlarge for spot training job usage"

BUILD_COMMAND = [
    "build-dataset",
    "configs/dataset/default.yaml",
    "--raw-root",
    "{input:raw}",
    "--out-root",
    "{output:dataset}",
    "--version",
    "v1",
    "--llm-cache",
    "{input:cache}",
]


INPUT_PREFIX_OBJECTS = ("raw/corpus.jsonl", "cache/llm/.keep", "datasets/qshield-ner/v1/train.jsonl")


@pytest.fixture(autouse=True)
def s3_bucket():
    """Every test runs against a moto S3 bucket, so no preflight call can reach real AWS.

    The bucket holds one object under each input prefix the specs use, as a configured account would. Tests
    that check the empty-input problem delete them.
    """
    with mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
        for key in INPUT_PREFIX_OBJECTS:
            client.put_object(Bucket=BUCKET, Key=key, Body=b"x")
        yield client


@pytest.fixture
def s() -> AwsSettings:
    return AwsSettings(
        region=REGION,
        bucket=BUCKET,
        role_arn=ROLE,
        ecr_cpu=ECR_CPU,
        ecr_gpu=ECR_GPU,
        mlflow_arn="arn:aws:sagemaker:eu-central-1:000000000000:mlflow-tracking-server/qs",
        profile=None,
    )


def make_spec(**overrides) -> JobSpec:
    data = {
        "name": "build-dataset",
        "kind": "processing",
        "image": "cpu",
        "instance_type": INSTANCE,
        "max_runtime_s": 7200,
        "command": list(BUILD_COMMAND),
        "inputs": {"raw": "raw", "cache": "cache"},
        "outputs": {"dataset": "dataset"},
        "dataset_version": "v1",
    }
    data.update(overrides)
    return JobSpec.from_mapping(data)


def make_training_spec(**overrides) -> JobSpec:
    data = {
        "name": "train-ner",
        "kind": "training",
        "image": "cpu",
        "instance_type": "ml.g5.xlarge",
        "max_runtime_s": 3600,
        "spot": True,
        "command": [
            "train",
            "--data",
            "{input:train}",
            "--model",
            "{model}",
            "--ckpt",
            "{checkpoints}",
        ],
        "inputs": {"train": "dataset:v1"},
    }
    data.update(overrides)
    return JobSpec.from_mapping(data)


def make_sm():
    """A SageMaker client with no stubbed responses: any API call from the code under test fails loudly."""
    client = boto3.client("sagemaker", region_name=REGION)
    stub = Stubber(client)
    stub.activate()
    return client, stub


def make_quotas(*pages: list[dict]):
    """A service-quotas client whose ``list_service_quotas`` returns ``pages`` in order, each linked by NextToken."""
    client = boto3.client("service-quotas", region_name=REGION)
    stub = Stubber(client)
    for index, quotas in enumerate(pages):
        params = {"ServiceCode": "sagemaker"}
        if index:
            params["NextToken"] = f"page{index}"
        response: dict = {"Quotas": quotas}
        if index < len(pages) - 1:
            response["NextToken"] = f"page{index + 1}"
        stub.add_response("list_service_quotas", response, params)
    stub.activate()
    return client, stub


def quota(name: str, value: float) -> dict:
    return {
        "ServiceCode": "sagemaker",
        "QuotaName": name,
        "QuotaCode": "L-00000000",
        "QuotaArn": f"arn:aws:servicequotas:{REGION}:000000000000:sagemaker/L-00000000",
        "Value": value,
    }


def make_ecr(*, present: bool, repo: str = "qshield-cpu"):
    client = boto3.client("ecr", region_name=REGION)
    stub = Stubber(client)
    params = {"repositoryName": repo, "imageIds": [{"imageTag": TAG}]}
    if present:
        stub.add_response(
            "describe_images",
            {
                "imageDetails": [
                    {
                        "repositoryName": repo,
                        "imageDigest": "sha256:" + "0" * 64,
                    }
                ]
            },
            params,
        )
    else:
        stub.add_client_error(
            "describe_images",
            service_error_code="ImageNotFoundException",
            service_message="The image requested does not exist.",
            expected_params=params,
        )
    stub.activate()
    return client, stub


def describe_processing(name: str, status: str, reason: str | None = None) -> dict:
    response = {
        "ProcessingJobName": name,
        "ProcessingJobArn": f"arn:aws:sagemaker:{REGION}:000000000000:processing-job/{name}",
        "ProcessingJobStatus": status,
        "AppSpecification": {"ImageUri": f"{ECR_CPU}:{TAG}"},
        "ProcessingResources": {
            "ClusterConfig": {
                "InstanceCount": 1,
                "InstanceType": INSTANCE,
                "VolumeSizeInGB": 50,
            }
        },
        "RoleArn": ROLE,
        "CreationTime": NOW,
    }
    if reason:
        response["FailureReason"] = reason
    return response


# Placeholders and aliases


def test_placeholders_processing():
    spec = make_spec(command=["x", "{input:raw}", "--version", "v1", "{output:dataset}"])

    assert resolve_command(spec, make_settings()) == [
        "x",
        "/opt/ml/processing/input/raw",
        "--version",
        "v1",
        "/opt/ml/processing/output/dataset",
    ]


def make_settings() -> AwsSettings:
    return AwsSettings(region=REGION, bucket=BUCKET, role_arn=ROLE, ecr_cpu=ECR_CPU, ecr_gpu=ECR_GPU)


def test_placeholders_local():
    spec = make_spec()

    assert resolve_command(spec, local=True) == [
        "build-dataset",
        "configs/dataset/default.yaml",
        "--raw-root",
        "data/raw",
        "--out-root",
        "data/",
        "--version",
        "v1",
        "--llm-cache",
        "data/cache/llm",
    ]


def test_placeholders_dataset_version_input_local():
    spec = make_training_spec(command=["train", "{input:train}"])

    assert resolve_command(spec, local=True) == ["train", "data/v1"]


def test_placeholders_training_paths(s):
    spec = make_training_spec()

    assert resolve_command(spec, s) == [
        "train",
        "--data",
        "/opt/ml/input/data/train",
        "--model",
        "/opt/ml/model",
        "--ckpt",
        "/opt/ml/checkpoints",
    ]


def test_input_alias_resolution(s):
    spec = make_spec(
        command=["x", "--version", "v1", "{output:dataset}", "{input:raw}", "{input:cache}", "{input:pass}"],
        inputs={"raw": "raw", "cache": "cache", "pass": "s3://other-bucket/x/"},
    )

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)
    uris = {i["InputName"]: i["S3Input"]["S3Uri"] for i in request["ProcessingInputs"]}

    assert uris == {
        "raw": f"s3://{BUCKET}/raw/",
        "cache": f"s3://{BUCKET}/cache/llm/",
        "pass": "s3://other-bucket/x/",
    }


# Request builder


def test_request_processing_shape(s):
    spec = make_spec()
    uri = f"{ECR_CPU}:{TAG}"

    request = build_request(spec, s, uri, NOW)

    assert request["ProcessingJobName"] == "qs-build-dataset-20261205-093015"
    assert request["RoleArn"] == ROLE
    assert request["AppSpecification"]["ImageUri"] == uri
    assert request["AppSpecification"]["ContainerEntrypoint"] == [
        "qshield",
        *resolve_command(spec, s),
    ]
    inputs = {i["InputName"]: i["S3Input"] for i in request["ProcessingInputs"]}
    assert inputs["raw"]["S3Uri"] == f"s3://{BUCKET}/raw/"
    assert inputs["raw"]["LocalPath"] == "/opt/ml/processing/input/raw"
    outputs = {o["OutputName"]: o["S3Output"] for o in request["ProcessingOutputConfig"]["Outputs"]}
    assert outputs["dataset"]["S3Uri"] == f"s3://{BUCKET}/datasets/qshield-ner/"
    assert outputs["dataset"]["S3UploadMode"] == "EndOfJob"
    assert request["ProcessingResources"]["ClusterConfig"] == {
        "InstanceCount": 1,
        "InstanceType": INSTANCE,
        "VolumeSizeInGB": 50,
    }
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 7200}
    tags = {t["Key"]: t["Value"] for t in request["Tags"]}
    assert tags == {"project": "qshield", "git_sha": TAG, "dataset_version": "v1"}
    env = request["Environment"]
    assert env["QSHIELD_BUCKET"] == BUCKET
    assert env["QSHIELD_JOB_NAME"] == request["ProcessingJobName"]
    assert env["AWS_REGION"] == REGION
    assert env["QSHIELD_HF_SECRET_ID"] == "qshield/hf-token"
    assert "TrainingJobName" not in request


RAW_FETCH_COMMAND = ["fetch", "conll2003", "--raw-root", "{output:raw}"]


def test_output_alias_raw_is_accepted():
    spec = make_spec(inputs={}, outputs={"raw": "raw"}, dataset_version=None, command=list(RAW_FETCH_COMMAND))

    assert spec.outputs == {"raw": "raw"}


def test_placeholder_raw_output_resolves(s):
    spec = make_spec(inputs={}, outputs={"raw": "raw"}, dataset_version=None, command=list(RAW_FETCH_COMMAND))

    assert resolve_command(spec, s)[-1] == "/opt/ml/processing/output/raw"
    assert resolve_command(spec, local=True)[-1] == "data/raw"


def test_request_raw_output_uploads_to_raw_prefix(s):
    spec = make_spec(inputs={}, outputs={"raw": "raw"}, dataset_version=None, command=list(RAW_FETCH_COMMAND))

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)

    (output,) = request["ProcessingOutputConfig"]["Outputs"]
    assert output["OutputName"] == "raw"
    assert output["S3Output"]["S3Uri"] == f"s3://{BUCKET}/raw/"
    assert output["S3Output"]["LocalPath"] == "/opt/ml/processing/output/raw"
    assert output["S3Output"]["S3UploadMode"] == "EndOfJob"
    assert "ProcessingInputs" not in request


def test_raw_output_is_not_a_dataset_output_so_no_version_needed(s):
    spec = make_spec(inputs={}, outputs={"raw": "raw"}, dataset_version=None, command=list(RAW_FETCH_COMMAND))

    assert spec.dataset_version is None
    assert build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)


def test_request_processing_continuous_output(s):
    spec = make_spec(continuous_outputs=["dataset"])

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)

    assert request["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3UploadMode"] == "Continuous"


def test_request_training_spot_checkpoints(s):
    spec = make_training_spec()

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)
    name = request["TrainingJobName"]

    assert name == "qs-train-ner-20261205-093015"
    assert request["EnableManagedSpotTraining"] is True
    assert request["StoppingCondition"] == {
        "MaxRuntimeInSeconds": 3600,
        "MaxWaitTimeInSeconds": 7200,
    }
    assert request["CheckpointConfig"]["S3Uri"] == f"s3://{BUCKET}/runs/{name}/checkpoints/"
    assert request["CheckpointConfig"]["LocalPath"] == "/opt/ml/checkpoints"
    assert request["AlgorithmSpecification"]["TrainingImage"] == f"{ECR_CPU}:{TAG}"
    assert request["AlgorithmSpecification"]["ContainerEntrypoint"][0] == "qshield"
    channel = request["InputDataConfig"][0]
    assert channel["ChannelName"] == "train"
    assert channel["DataSource"]["S3DataSource"]["S3Uri"] == f"s3://{BUCKET}/datasets/qshield-ner/v1/"
    assert "ProcessingJobName" not in request


def test_request_training_on_demand_has_no_max_wait(s):
    spec = make_training_spec(spot=False)

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)

    assert request["EnableManagedSpotTraining"] is False
    assert "MaxWaitTimeInSeconds" not in request["StoppingCondition"]


def test_request_has_no_token(s):
    spec = make_spec(env={"RUN_LABEL": "smoke"})

    text = json.dumps(build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW))

    assert "hf_" not in text


def test_job_name_length():
    spec = make_spec(name="a" * 30)

    name = job_name(spec, NOW)

    assert len(name) <= 63
    assert name == "qs-" + "a" * 30 + "-20261205-093015"


# Preflight


def test_preflight_ok(s):
    sm, _ = make_sm()
    quotas, quota_stub = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, ecr_stub = make_ecr(present=True)

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert problems == []
    quota_stub.assert_no_pending_responses()
    ecr_stub.assert_no_pending_responses()


def test_preflight_zero_quota(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 0.0)])
    ecr, _ = make_ecr(present=True)

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert PROC_QUOTA in problems[0]
    assert "0" in problems[0]
    assert REGION in problems[0]


def test_preflight_missing_quota_means_unavailable(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota("ml.c7i.2xlarge for processing job usage", 2.0)])
    ecr, _ = make_ecr(present=True)

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert PROC_QUOTA in problems[0]
    assert REGION in problems[0]
    assert "not offered" in problems[0]


def test_preflight_quota_lookup_paginates(s):
    sm, _ = make_sm()
    quotas, quota_stub = make_quotas([quota("other quota", 1.0)], [quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert problems == []
    quota_stub.assert_no_pending_responses()


def test_preflight_spot_training_uses_spot_quota(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(SPOT_QUOTA, 0.0)])
    ecr, _ = make_ecr(present=True)

    problems = preflight(make_training_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert SPOT_QUOTA in problems[0]


def test_preflight_unknown_instance_type_skips_quota(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas()  # any quota call would fail
    ecr, _ = make_ecr(present=True)

    problems = preflight(
        make_spec(instance_type="ml.nope.xlarge"),
        s,
        tag=TAG,
        sm=sm,
        quotas=quotas,
        ecr=ecr,
    )

    assert len(problems) == 1
    assert "ml.nope.xlarge" in problems[0]


def test_preflight_existing_dataset_version(s, s3_bucket):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    s3_bucket.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/stats.json", Body=b"{}")

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr, s3=s3_bucket)

    assert len(problems) == 1
    assert "v1" in problems[0]
    assert "immutable" in problems[0]


def test_preflight_flags_empty_raw_and_cache_prefixes(s, s3_bucket):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    s3_bucket.delete_object(Bucket=BUCKET, Key="raw/corpus.jsonl")
    s3_bucket.delete_object(Bucket=BUCKET, Key="cache/llm/.keep")

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr, s3=s3_bucket)

    assert len(problems) == 2
    raw = next(p for p in problems if "input raw" in p)
    cache = next(p for p in problems if "input cache" in p)
    assert "s3://qs-test-bucket/raw/" in raw
    assert "qshield launch configs/jobs/fetch-raw.yaml" in raw
    assert "s3://qs-test-bucket/cache/llm/" in cache
    assert "qshield aws init-cache" in cache


def test_preflight_flags_unpublished_dataset_input(s, s3_bucket):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(SPOT_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    s3_bucket.delete_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/train.jsonl")

    problems = preflight(make_training_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr, s3=s3_bucket)

    assert len(problems) == 1
    assert "input train (dataset:v1)" in problems[0]
    assert "publish dataset v1 first" in problems[0]


def test_preflight_dataset_output_needs_version(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    spec = dataclasses.replace(make_spec(), dataset_version=None)  # bypasses load-time validation on purpose

    problems = preflight(spec, s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert "dataset_version" in problems[0]


def test_preflight_missing_image(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=False)

    problems = preflight(make_spec(), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert TAG in problems[0]
    assert "qshield image" in problems[0]


def test_preflight_gpu_image_looked_up_in_gpu_repo(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, ecr_stub = make_ecr(present=True, repo="qshield-gpu")

    problems = preflight(make_spec(image="gpu"), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert problems == []
    ecr_stub.assert_no_pending_responses()


def test_preflight_gpu_image_missing_names_gpu_repo(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=False, repo="qshield-gpu")

    problems = preflight(make_spec(image="gpu"), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert f"{ECR_GPU}:{TAG}" in problems[0]
    assert "qshield image build gpu" in problems[0]


def test_preflight_hf_token_in_env_is_refused_without_echoing_it(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    token = "hf_" + "a" * 12

    problems = preflight(make_spec(env={"LEAKED": token}), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert "LEAKED" in problems[0]
    assert token not in problems[0]


# Launcher


def test_launch_raises_before_submit_on_problems(s):
    sm, _ = make_sm()  # no create_* response is queued: a submit would raise instead of PreflightError
    quotas, _ = make_quotas([quota(PROC_QUOTA, 0.0)])
    ecr, _ = make_ecr(present=True)

    with pytest.raises(PreflightError) as excinfo:
        launch(make_spec(), s, sm=sm, quotas=quotas, ecr=ecr, tag=TAG, now=NOW)

    assert PROC_QUOTA in str(excinfo.value)
    assert excinfo.value.problems


def test_launch_submits_processing_job(s):
    sm, sm_stub = make_sm()
    spec = make_spec()
    expected = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)
    sm_stub.add_response("create_processing_job", {"ProcessingJobArn": "arn:x"}, expected)
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)

    name = launch(spec, s, sm=sm, quotas=quotas, ecr=ecr, tag=TAG, now=NOW)

    assert name == "qs-build-dataset-20261205-093015"
    sm_stub.assert_no_pending_responses()


def test_launch_wait_polls_until_completed(s):
    sm, sm_stub = make_sm()
    spec = make_spec()
    name = job_name(spec, NOW)
    sm_stub.add_response(
        "create_processing_job",
        {"ProcessingJobArn": "arn:x"},
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW),
    )
    sm_stub.add_response(
        "describe_processing_job",
        describe_processing(name, "InProgress"),
        {"ProcessingJobName": name},
    )
    sm_stub.add_response(
        "describe_processing_job",
        describe_processing(name, "InProgress"),
        {"ProcessingJobName": name},
    )
    sm_stub.add_response(
        "describe_processing_job",
        describe_processing(name, "Completed"),
        {"ProcessingJobName": name},
    )
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    sleeps: list[float] = []
    messages: list[str] = []

    result = launch(
        spec,
        s,
        wait=True,
        sm=sm,
        quotas=quotas,
        ecr=ecr,
        tag=TAG,
        now=NOW,
        sleep=sleeps.append,
        echo=messages.append,
    )

    assert result == name
    assert sleeps == [30, 30]
    assert messages == [f"{name}: InProgress", f"{name}: Completed"]
    sm_stub.assert_no_pending_responses()


def test_launch_wait_reports_failed_job(s):
    sm, sm_stub = make_sm()
    spec = make_spec()
    name = job_name(spec, NOW)
    sm_stub.add_response(
        "create_processing_job",
        {"ProcessingJobArn": "arn:x"},
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW),
    )
    sm_stub.add_response(
        "describe_processing_job",
        describe_processing(name, "Failed", reason="OOM"),
        {"ProcessingJobName": name},
    )
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)

    with pytest.raises(LaunchError) as excinfo:
        launch(
            spec,
            s,
            wait=True,
            sm=sm,
            quotas=quotas,
            ecr=ecr,
            tag=TAG,
            now=NOW,
            sleep=lambda _: None,
        )

    assert "Failed" in str(excinfo.value)
    assert "OOM" in str(excinfo.value)


def test_launch_local_runs_resolved_command():
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        assert kwargs.get("check") is True

    result = launch(make_spec(), None, local=True, run=fake_run)

    assert result == "local"
    assert calls == [
        [
            "qshield",
            "build-dataset",
            "configs/dataset/default.yaml",
            "--raw-root",
            "data/raw",
            "--out-root",
            "data/",
            "--version",
            "v1",
            "--llm-cache",
            "data/cache/llm",
        ]
    ]


def test_describe_job_falls_back_to_training(s):
    sm, sm_stub = make_sm()
    name = "qs-train-ner-20261205-093015"
    sm_stub.add_client_error(
        "describe_processing_job",
        service_error_code="ValidationException",
        service_message=f"Could not find processing job {name}",
        expected_params={"ProcessingJobName": name},
    )
    sm_stub.add_response(
        "describe_training_job",
        {
            "TrainingJobName": name,
            "TrainingJobArn": f"arn:aws:sagemaker:{REGION}:000000000000:training-job/{name}",
            "TrainingJobStatus": "Completed",
            "SecondaryStatus": "Completed",
            "ModelArtifacts": {"S3ModelArtifacts": f"s3://{BUCKET}/runs/{name}/output/model.tar.gz"},
            "RoleArn": ROLE,
            "AlgorithmSpecification": {
                "TrainingImage": f"{ECR_CPU}:{TAG}",
                "TrainingInputMode": "File",
            },
            "OutputDataConfig": {"S3OutputPath": f"s3://{BUCKET}/runs/{name}/"},
            "ResourceConfig": {
                "InstanceType": "ml.g5.xlarge",
                "InstanceCount": 1,
                "VolumeSizeInGB": 50,
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": 3600},
            "CreationTime": NOW,
        },
        {"TrainingJobName": name},
    )

    state = describe_job(name, sm)

    assert state == JobState("training", "Completed", "")
    sm_stub.assert_no_pending_responses()


# Job spec loading


def write_spec(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_valid_yaml(tmp_path):
    data = {
        "name": "build-dataset",
        "kind": "processing",
        "image": "cpu",
        "instance_type": INSTANCE,
        "max_runtime_s": 7200,
        "command": ["build-dataset", "--version", "v1", "{input:raw}", "{output:dataset}"],
        "inputs": {"raw": "raw"},
        "outputs": {"dataset": "dataset"},
        "dataset_version": "v1",
    }

    spec = JobSpec.load(write_spec(tmp_path, data))

    assert spec.instance_count == 1
    assert spec.volume_gb == 50
    assert spec.spot is False
    assert spec.continuous_outputs == []
    assert spec.env == {}


def test_name_used_as_both_input_and_output_is_rejected(tmp_path):
    data = {
        "name": "build-dataset",
        "kind": "processing",
        "image": "cpu",
        "instance_type": INSTANCE,
        "max_runtime_s": 7200,
        "command": ["build-dataset", "--seed", "{input:cache}", "--cache", "{output:cache}"],
        "inputs": {"cache": "cache"},
        "outputs": {"cache": "cache"},
    }

    with pytest.raises(JobSpecError, match="globally unique.*'cache'") as info:
        JobSpec.load(write_spec(tmp_path, data))
    assert "ValidationException" in str(info.value)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"bogus": 1}, "unknown key"),
        ({"name": "Bad_Name"}, "name"),
        ({"kind": "batch"}, "kind"),
        ({"image": "arm"}, "image"),
        ({"spot": True}, "spot"),
        ({"command": ["x", "{input:nope}"]}, "placeholder"),
        ({"command": ["x", "{model}"]}, "placeholder"),
        ({"env": {"N": 3}}, "string"),
        ({"env": {"AWS_REGION": "eu-west-1"}}, "set by the launcher"),
        ({"inputs": {"raw": "s3lol"}}, "alias"),
        ({"outputs": {"dataset": "nope"}}, "alias"),
        ({"dataset_version": "../evil"}, "version"),
        ({"max_runtime_s": 0}, "max_runtime_s"),
        ({"continuous_outputs": ["missing"]}, "continuous_outputs"),
    ],
)
def test_load_rejects_invalid_specs(tmp_path, overrides, message):
    data = {
        "name": "build-dataset",
        "kind": "processing",
        "image": "cpu",
        "instance_type": INSTANCE,
        "max_runtime_s": 7200,
        "command": ["build-dataset", "--version", "v1", "{input:raw}", "{output:dataset}"],
        "inputs": {"raw": "raw"},
        "outputs": {"dataset": "dataset"},
        "dataset_version": "v1",
    }
    data.update(overrides)

    with pytest.raises(JobSpecError, match=message):
        JobSpec.load(write_spec(tmp_path, data))


def test_missing_required_key_is_named(tmp_path):
    with pytest.raises(JobSpecError, match="instance_type"):
        JobSpec.load(
            write_spec(
                tmp_path,
                {
                    "name": "a",
                    "kind": "processing",
                    "image": "cpu",
                    "max_runtime_s": 1,
                    "command": ["x"],
                },
            )
        )


def test_cli_launch_bad_spec_prints_one_error_line(tmp_path):
    path = write_spec(tmp_path, {"name": "a", "kind": "processing", "bogus": True})

    result = CliRunner().invoke(cli.app, ["launch", str(path), "--local"])

    assert result.exit_code == 1
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0].startswith("error:")


# Credentials must never reach a job request (review I1)


def test_build_request_refuses_token_in_command(s):
    token = "hf_" + "b" * 12
    spec = make_spec(command=[*BUILD_COMMAND, token])

    with pytest.raises(TokenInSpecError) as excinfo:
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)  # no preflight involved

    assert token not in str(excinfo.value)


def test_build_request_refuses_token_in_alias(s):
    token = "hf_" + "c" * 12
    spec = make_spec(inputs={"raw": "raw", "cache": "cache", "extra": f"s3://{BUCKET}/{token}/"})

    with pytest.raises(TokenInSpecError):
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)


def test_build_request_refuses_token_in_env_value(s):
    token = "hf_" + "d" * 12
    spec = make_spec(env={"RUN_LABEL": token})

    with pytest.raises(TokenInSpecError) as excinfo:
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)

    assert token not in str(excinfo.value)


@pytest.mark.parametrize("key", ["HF_TOKEN", "API_KEY", "db_password", "MY_SECRET_ID"])
def test_build_request_refuses_credential_env_key(s, key):
    spec = make_spec(env={key: "not-a-secret-value"})

    with pytest.raises(TokenInSpecError, match=key):
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)


def test_preflight_reports_token_in_command_without_echoing_it(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)
    token = "hf_" + "e" * 12
    spec = make_spec(command=[*BUILD_COMMAND, token])

    problems = preflight(spec, s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert "command" in problems[0]
    assert token not in problems[0]


def test_preflight_reports_credential_env_key(s):
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)

    problems = preflight(make_spec(env={"HF_TOKEN": "x"}), s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr)

    assert len(problems) == 1
    assert "HF_TOKEN" in problems[0]


# Dataset immutability and the {dataset_version} placeholder (review I2)


def test_dataset_version_placeholder_resolves(s):
    spec = make_spec(command=["build-dataset", "--version", "{dataset_version}", "{output:dataset}"])

    assert resolve_command(spec, s) == ["build-dataset", "--version", "v1", "/opt/ml/processing/output/dataset"]
    assert resolve_command(spec, local=True) == ["build-dataset", "--version", "v1", "data/"]


def test_dataset_version_placeholder_needs_version():
    with pytest.raises(JobSpecError, match="dataset_version"):
        make_spec(dataset_version=None, outputs={}, inputs={}, command=["x", "{dataset_version}"])


def test_dataset_output_version_flag_must_match_dataset_version():
    with pytest.raises(JobSpecError, match="does not match"):
        make_spec(command=["build-dataset", "--version", "v2", "{output:dataset}"])


def test_dataset_output_version_flag_equals_form_is_checked():
    with pytest.raises(JobSpecError, match="does not match"):
        make_spec(command=["build-dataset", "--version=v2", "{output:dataset}"])


def test_dataset_output_needs_version_flag():
    with pytest.raises(JobSpecError, match="--version"):
        make_spec(command=["build-dataset", "{output:dataset}"])


def test_s3_output_into_dataset_storage_is_rejected():
    with pytest.raises(JobSpecError, match="dataset alias"):
        make_spec(outputs={"dataset": f"s3://{BUCKET}/datasets/qshield-ner/"})


def test_s3_bucket_root_output_is_rejected():
    with pytest.raises(JobSpecError, match="dataset alias"):
        make_spec(outputs={"dataset": f"s3://{BUCKET}/"}, command=["build-dataset", "--version", "v1"])


# Training requests validated by botocore (review I3)


def test_launch_submits_training_job_spot(s):
    sm, sm_stub = make_sm()
    spec = make_training_spec()
    sm_stub.add_response(
        "create_training_job",
        {"TrainingJobArn": "arn:x"},
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW),
    )
    quotas, _ = make_quotas([quota(SPOT_QUOTA, 1.0)])
    ecr, _ = make_ecr(present=True)

    name = launch(spec, s, sm=sm, quotas=quotas, ecr=ecr, tag=TAG, now=NOW)

    assert name == "qs-train-ner-20261205-093015"
    sm_stub.assert_no_pending_responses()


def test_launch_submits_training_job_on_demand(s):
    sm, sm_stub = make_sm()
    spec = make_training_spec(spot=False)
    sm_stub.add_response(
        "create_training_job",
        {"TrainingJobArn": "arn:x"},
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW),
    )
    quotas, _ = make_quotas([quota("ml.g5.xlarge for training job usage", 1.0)])
    ecr, _ = make_ecr(present=True)

    name = launch(spec, s, sm=sm, quotas=quotas, ecr=ecr, tag=TAG, now=NOW)

    assert name == "qs-train-ner-20261205-093015"
    sm_stub.assert_no_pending_responses()


# Job aliases: run:<training-job> reads a training run's output, benchmarks writes the benchmark reports


RUN_JOB = "qs-train-ner-20261205-093015"


def test_run_alias_resolves(s, s3_bucket):
    s3_bucket.put_object(Bucket=BUCKET, Key=f"runs/{RUN_JOB}/{RUN_JOB}/output/model.tar.gz", Body=b"x")
    spec = make_spec(
        command=["bench", "--models", "{input:m0}", "--data", "{input:raw}", "--out", "{output:benchmarks}"],
        inputs={"m0": f"run:{RUN_JOB}", "raw": "raw"},
        outputs={"benchmarks": "benchmarks"},
        dataset_version=None,
    )

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)
    uris = {i["InputName"]: i["S3Input"]["S3Uri"] for i in request["ProcessingInputs"]}
    outputs = {o["OutputName"]: o["S3Output"]["S3Uri"] for o in request["ProcessingOutputConfig"]["Outputs"]}

    assert uris["m0"] == f"s3://{BUCKET}/runs/{RUN_JOB}/{RUN_JOB}/output/"
    assert outputs["benchmarks"] == f"s3://{BUCKET}/benchmarks/"
    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)

    assert preflight(spec, s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr, s3=s3_bucket) == []


def test_run_alias_empty_prefix_is_a_preflight_problem(s, s3_bucket):
    spec = make_spec(
        command=["bench", "--models", "{input:m0}", "--out", "{output:benchmarks}"],
        inputs={"m0": f"run:{RUN_JOB}"},
        outputs={"benchmarks": "benchmarks"},
        dataset_version=None,
    )

    sm, _ = make_sm()
    quotas, _ = make_quotas([quota(PROC_QUOTA, 8.0)])
    ecr, _ = make_ecr(present=True)

    problems = preflight(spec, s, tag=TAG, sm=sm, quotas=quotas, ecr=ecr, s3=s3_bucket)

    assert len(problems) == 1
    assert "input m0" in problems[0]
    assert f"s3://{BUCKET}/runs/{RUN_JOB}/{RUN_JOB}/output/" in problems[0]
    assert RUN_JOB in problems[0]


@pytest.mark.parametrize("alias", ["run:", "run:bad_name", "run:has/slash", "run:-leading"])
def test_run_alias_with_bad_job_name_is_rejected(alias):
    data = {
        "name": "bench",
        "kind": "processing",
        "image": "cpu",
        "instance_type": INSTANCE,
        "max_runtime_s": 3600,
        "command": ["bench", "--models", "{input:m0}"],
        "inputs": {"m0": alias},
    }
    with pytest.raises(JobSpecError, match="unknown alias"):
        JobSpec.from_mapping(data)


def test_run_alias_has_no_local_path(s):
    spec = make_spec(
        command=["bench", "--models", "{input:m0}"],
        inputs={"m0": f"run:{RUN_JOB}"},
        outputs={},
        dataset_version=None,
    )

    with pytest.raises(JobSpecError, match="no local path"):
        resolve_command(spec, local=True)


def test_benchmarks_output_local_path():
    spec = make_spec(
        command=["bench", "--out", "{output:benchmarks}"],
        inputs={},
        outputs={"benchmarks": "benchmarks"},
        dataset_version=None,
    )

    assert resolve_command(spec, local=True) == ["bench", "--out", "data/benchmarks"]


def test_fallback_instance_types_become_instance_preferences(s):
    spec = make_training_spec(spot=False, fallback_instance_types=["ml.g6.xlarge"])

    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", datetime.fromisoformat("2026-01-02T00:00:00+00:00"))

    assert request["ResourceConfig"] == {
        "VolumeSizeInGB": 50,
        "InstancePreferences": [
            {"InstanceType": "ml.g5.xlarge", "InstanceCount": 1},
            {"InstanceType": "ml.g6.xlarge", "InstanceCount": 1},
        ],
    }


@pytest.mark.parametrize(
    "overrides",
    [{"spot": True, "fallback_instance_types": ["ml.g6.xlarge"]},
     {"spot": False, "fallback_instance_types": ["ml.g6.xlarge"] * 5}],
)
def test_fallback_instance_types_reject_spot_and_more_than_five(overrides):
    with pytest.raises(JobSpecError, match="fallback_instance_types"):
        make_training_spec(**overrides)
