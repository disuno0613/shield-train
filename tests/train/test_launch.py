"""Experiment job specs, quota-aware sweep planning, the bench launch and the launch CLI.

Nothing here reaches AWS: SageMaker, service-quotas and S3 are plain fakes, and the CLI tests make ``AwsSettings.load``
fail if it is ever reached.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path

from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from qshield import cli
from qshield.aws import jobs as jobs_mod
from qshield.aws.jobs import (
    JobSpec,
    JobSpecError,
    PreflightError,
    build_request,
    quota_name_for,
    resolve_command,
    resume_problems,
)
from qshield.aws.settings import AwsSettings
from qshield.train.config import ExperimentConfig, JobConfig, apply_overrides
from qshield.train.launch import (
    bench_spec,
    job_spec_for,
    new_rows,
    plan_sweep,
    quota_values,
    run_sweep,
    running_counts,
    sweep_record,
)

REPO = Path(__file__).resolve().parents[2]
REGION = "eu-central-1"
BUCKET = "qs-test-bucket"
ROLE = "arn:aws:iam::000000000000:role/qshield-test"
ECR_CPU = "000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-cpu"
ECR_GPU = "000000000000.dkr.ecr.eu-central-1.amazonaws.com/qshield-gpu"
TAG = "0123456789ab"
NOW = datetime(2026, 12, 6, 9, 0, 0)
GPU = ("ml.g6.xlarge", "ml.g5.xlarge", "ml.g6e.xlarge")


@pytest.fixture
def s() -> AwsSettings:
    return AwsSettings(
        region=REGION,
        bucket=BUCKET,
        role_arn=ROLE,
        ecr_cpu=ECR_CPU,
        ecr_gpu=ECR_GPU,
        profile=None,
    )


def make_cfg(
    name: str = "mdeberta-round1",
    family: str = "hf",
    types: tuple[str, ...] = GPU,
    spot: bool = True,
    version: str = "v1",
    train: dict | None = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        family=family,
        dataset_version=version,
        model={"name": "microsoft/mdeberta-v3-base"},
        train=train or {},
        job=JobConfig(instance_types=list(types), spot=spot),
        head="softmax" if family == "hf" else "crf",
    )


def gpu_quotas(value: float = 1) -> dict[str, float]:
    return {quota_name_for(t, "training", True): value for t in GPU}


def hf_spec_path() -> str:
    return "configs/experiments/round1/mdeberta.yaml"


# Job specs for experiment configs


def test_job_spec_for_hf():
    cfg = make_cfg()
    spec = job_spec_for(cfg, hf_spec_path(), "ml.g6.xlarge")

    assert spec.name == "mdeberta-round1"
    assert spec.kind == "training"
    assert spec.image == "gpu"
    assert spec.spot is True
    assert spec.instance_type == "ml.g6.xlarge"
    assert spec.inputs == {"dataset": "dataset:v1"}
    assert spec.dataset_version == "v1"
    assert spec.max_runtime_s == cfg.job.max_runtime_s
    assert spec.volume_gb == cfg.job.volume_gb
    assert resolve_command(spec, local=True) == [
        "train",
        hf_spec_path(),
        "--data",
        "data/v1",
        "--out",
        "data/model",
        "--checkpoints",
        "data/checkpoints",
    ]


def test_job_spec_for_crfsuite_uses_cpu_image():
    cfg = make_cfg(name="crf-round1", family="crfsuite", types=("ml.c7i.8xlarge",), spot=False)
    spec = job_spec_for(cfg, "configs/experiments/round1/crf.yaml", "ml.c7i.8xlarge")

    assert spec.image == "cpu"
    assert spec.spot is False


def test_job_spec_for_passes_overrides_to_the_container():
    cfg = dataclasses.replace(make_cfg(), dataset_version="smoke-llm-1")
    spec = job_spec_for(cfg, hf_spec_path(), "ml.g6.xlarge", dataset_version="smoke-llm-1", epochs=1)

    assert spec.inputs == {"dataset": "dataset:smoke-llm-1"}
    assert spec.dataset_version == "smoke-llm-1"
    assert spec.command[-4:] == ["--dataset-version", "smoke-llm-1", "--epochs", "1"]
    # The image holds its own copy of the config, so the flags are the only way the overrides reach the job.
    assert resolve_command(spec, local=True)[1] == hf_spec_path()


def test_apply_overrides_sets_epochs_and_dataset_version():
    cfg = make_cfg(train={"batch_size": 8})
    out = apply_overrides(cfg, dataset_version="smoke-llm-1", epochs=2)

    assert out.dataset_version == "smoke-llm-1"
    assert out.train == {"batch_size": 8, "epochs": 2}
    assert cfg.train == {"batch_size": 8}  # the input is not mutated


def test_apply_overrides_rejects_epochs_for_crfsuite():
    with pytest.raises(ValueError, match="hf"):
        apply_overrides(make_cfg(family="crfsuite", types=("ml.c7i.4xlarge",)), epochs=2)


def test_apply_overrides_sets_epochs_for_rnn():
    cfg = make_cfg(name="bilstm-round1", family="rnn", train={"batch_size": 8})
    out = apply_overrides(cfg, epochs=1)

    assert out.train == {"batch_size": 8, "epochs": 1}
    assert cfg.train == {"batch_size": 8}


def test_job_spec_for_rnn_uses_gpu_image():
    cfg = make_cfg(name="bilstm-round1", family="rnn")
    spec = job_spec_for(cfg, "configs/experiments/round1/bilstm.yaml", "ml.g6.xlarge")

    assert spec.image == "gpu"


# Sweep planning


def test_plan_sweep_spreads_gpu():
    cfgs = [make_cfg(name=f"m{i}-round1") for i in range(6)]
    plan = plan_sweep(cfgs, gpu_quotas(), {})

    assert [c.name for c, _ in plan] == ["m0-round1", "m1-round1", "m2-round1"]
    assert [t for _, t in plan] == list(GPU)


def test_plan_sweep_counts_jobs_already_running():
    cfgs = [make_cfg(name="m0-round1")]
    running = {quota_name_for("ml.g6.xlarge", "training", True): 1}
    plan = plan_sweep(cfgs, gpu_quotas(), running)

    assert plan == [(cfgs[0], "ml.g5.xlarge")]


def test_plan_sweep_cpu():
    cfgs = [make_cfg(name=f"crf-{i}-round1", family="crfsuite", types=("ml.c7i.4xlarge",), spot=False) for i in range(2)]
    quotas = {quota_name_for("ml.c7i.4xlarge", "training", False): 4}

    assert [t for _, t in plan_sweep(cfgs, quotas, {})] == ["ml.c7i.4xlarge", "ml.c7i.4xlarge"]


def test_plan_sweep_leaves_configs_without_quota_for_later():
    assert plan_sweep([make_cfg()], {}, {}) == []


def test_run_sweep_queues_and_launches_on_completion():
    cfgs = [make_cfg(name=f"m{i}-round1") for i in range(6)]
    launched: list[tuple[str, str]] = []
    polls: dict[str, int] = {}
    sleeps: list[float] = []

    def launch_one(cfg, instance):
        launched.append((cfg.name, instance))
        return f"qs-{cfg.name}-1"

    def describe(job):
        polls[job] = polls.get(job, 0) + 1
        return "Completed" if polls[job] >= 2 else "InProgress"

    rows = run_sweep(
        cfgs,
        quotas=gpu_quotas(),
        running={},
        launch_one=launch_one,
        describe=describe,
        wait=True,
        poll_s=60,
        sleep=sleeps.append,
        echo=lambda _: None,
    )

    assert sorted(name for name, _ in launched) == sorted(c.name for c in cfgs)
    assert set(sleeps) == {60}
    assert [row.status for row in rows] == ["Completed"] * 6


def test_run_sweep_without_wait_submits_what_fits_and_queues_the_rest():
    cfgs = [make_cfg(name=f"m{i}-round1") for i in range(6)]
    rows = run_sweep(
        cfgs,
        quotas=gpu_quotas(),
        running={},
        launch_one=lambda cfg, instance: f"qs-{cfg.name}-1",
        describe=lambda job: "InProgress",
        wait=False,
        poll_s=60,
        sleep=lambda _: pytest.fail("no polling without --wait"),
        echo=lambda _: None,
    )

    assert [row.status for row in rows][:3] == ["submitted"] * 3
    assert all(row.status.startswith("not launched: no free") for row in rows[3:])
    assert rows[1].instance == "ml.g5.xlarge"


def test_run_sweep_records_a_preflight_rejection_and_continues():
    cfgs = [make_cfg(name="m0-round1"), make_cfg(name="m1-round1")]

    def launch_one(cfg, instance):
        if cfg.name == "m0-round1":
            raise PreflightError(["image is not in ECR"])
        return "qs-m1-round1-1"

    rows = run_sweep(
        cfgs,
        quotas=gpu_quotas(),
        running={},
        launch_one=launch_one,
        describe=lambda job: "InProgress",
        wait=False,
        poll_s=60,
        sleep=lambda _: None,
        echo=lambda _: None,
    )

    assert rows[0].status.startswith("rejected: image is not in ECR")
    assert rows[1].status == "submitted"


def _job(name: str, status: str, instance: str = "ml.g6.xlarge", spot: bool = True) -> dict:
    return {
        "TrainingJobName": name,
        "TrainingJobStatus": status,
        "ResourceConfig": {"InstanceType": instance},
        "EnableManagedSpotTraining": spot,
    }


class _FakeSageMaker:
    """Training jobs served by ``list_training_jobs`` in pages of ``page_size``; ``NextToken`` is the next index."""

    def __init__(self, jobs: list[dict], page_size: int = 100):
        self.jobs = jobs
        self.page_size = page_size
        self.list_calls: list[str] = []

    def list_training_jobs(self, StatusEquals, NextToken=None):
        self.list_calls.append(StatusEquals)
        matching = [j for j in self.jobs if j["TrainingJobStatus"] == StatusEquals]
        start = int(NextToken or 0)
        page = matching[start:start + self.page_size]
        response = {"TrainingJobSummaries": [{"TrainingJobName": j["TrainingJobName"]} for j in page]}
        if start + self.page_size < len(matching):
            response["NextToken"] = str(start + self.page_size)
        return response

    def describe_training_job(self, TrainingJobName):
        return next(j for j in self.jobs if j["TrainingJobName"] == TrainingJobName)


def test_running_counts_groups_by_quota():
    sm = _FakeSageMaker([
        _job("a", "InProgress"),
        _job("b", "InProgress", "ml.c7i.4xlarge", spot=False),
        _job("c", "Completed"),
    ])

    counts = running_counts(sm)

    assert counts == {
        quota_name_for("ml.g6.xlarge", "training", True): 1,
        quota_name_for("ml.c7i.4xlarge", "training", False): 1,
    }
    assert sm.list_calls == ["InProgress", "Stopping"]


def test_running_counts_counts_stopping_jobs_across_pages():
    # Stopping still holds its instances, so it must take a slot. page_size=1 forces NextToken paging.
    sm = _FakeSageMaker(
        [_job("a", "InProgress"), _job("b", "Stopping"), _job("c", "Stopping")],
        page_size=1,
    )

    assert running_counts(sm) == {quota_name_for("ml.g6.xlarge", "training", True): 3}


def test_stopping_job_holds_its_slot_so_the_sweep_does_not_overbook():
    sm = _FakeSageMaker([_job("old", "Stopping")])
    plan = plan_sweep([make_cfg()], gpu_quotas(), running_counts(sm))

    assert plan == [(plan[0][0], "ml.g5.xlarge")]


class _FakeQuotas:
    def __init__(self, pages: list[list[dict]]):
        self.pages = pages

    def list_service_quotas(self, ServiceCode, NextToken=None):
        index = 0 if NextToken is None else int(NextToken)
        response = {"Quotas": self.pages[index]}
        if index + 1 < len(self.pages):
            response["NextToken"] = str(index + 1)
        return response


def test_quota_values_paginates_and_defaults_missing_to_zero():
    quotas = _FakeQuotas([
        [{"QuotaName": "ml.g6.xlarge for spot training job usage", "Value": 1.0}],
        [{"QuotaName": "ml.c7i.4xlarge for training job usage", "Value": 4.0}],
    ])
    values = quota_values(quotas, [
        "ml.c7i.4xlarge for training job usage",
        "ml.g6.xlarge for spot training job usage",
        "ml.g5.xlarge for spot training job usage",
    ])

    assert values == {
        "ml.c7i.4xlarge for training job usage": 4.0,
        "ml.g6.xlarge for spot training job usage": 1.0,
        "ml.g5.xlarge for spot training job usage": 0.0,
    }


# Resume from checkpoints


def test_build_request_resumes_from_another_jobs_checkpoints(s):
    spec = job_spec_for(make_cfg(), hf_spec_path(), "ml.g6.xlarge")
    previous = "qs-mdeberta-round1-20261205-101010"
    request = build_request(spec, s, f"{ECR_GPU}:{TAG}", NOW, checkpoints_from=previous)

    assert request["CheckpointConfig"]["S3Uri"] == f"s3://{BUCKET}/runs/{previous}/checkpoints/"
    assert request["TrainingJobName"].startswith("qs-mdeberta-round1-20261206-090000")


def test_build_request_without_resume_checkpoints_under_its_own_name(s):
    spec = job_spec_for(make_cfg(), hf_spec_path(), "ml.g6.xlarge")
    request = build_request(spec, s, f"{ECR_GPU}:{TAG}", NOW)

    name = request["TrainingJobName"]
    assert request["CheckpointConfig"]["S3Uri"] == f"s3://{BUCKET}/runs/{name}/checkpoints/"


def test_build_request_rejects_resume_for_processing_and_bad_names(s):
    spec = bench_spec(["qs-a-1"], dataset_version="v1")
    with pytest.raises(JobSpecError):
        build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW, checkpoints_from="qs-a-1")

    training = job_spec_for(make_cfg(), hf_spec_path(), "ml.g6.xlarge")
    with pytest.raises(JobSpecError):
        build_request(training, s, f"{ECR_GPU}:{TAG}", NOW, checkpoints_from="not a job")


# Bench launch


def test_bench_spec_mounts_one_channel_per_model():
    spec = bench_spec(["qs-a-20261205-101010", "qs-b-20261205-111111"], dataset_version="v1")

    assert spec.kind == "processing"
    assert spec.image == "cpu"
    assert spec.instance_type == "ml.c7i.2xlarge"
    assert spec.inputs == {
        "m0": "run:qs-a-20261205-101010",
        "m1": "run:qs-b-20261205-111111",
        "dataset": "dataset:v1",
    }
    assert spec.outputs == {"bench": "benchmarks"}
    assert resolve_command(spec) == [
        "bench",
        "--models",
        "/opt/ml/processing/input/m0",
        "--models",
        "/opt/ml/processing/input/m1",
        "--data",
        "/opt/ml/processing/input/dataset",
        "--out",
        "/opt/ml/processing/output/bench",
    ]
    # The spec passes the same validation a YAML job spec gets.
    JobSpec.from_mapping(dataclasses.asdict(spec), "bench-launch")


def test_bench_request_reads_each_model_from_its_training_output(s):
    spec = bench_spec(["qs-a-20261205-101010"], dataset_version="v1")
    request = build_request(spec, s, f"{ECR_CPU}:{TAG}", NOW)

    by_name = {item["InputName"]: item["S3Input"]["S3Uri"] for item in request["ProcessingInputs"]}
    assert by_name["m0"] == f"s3://{BUCKET}/runs/qs-a-20261205-101010/qs-a-20261205-101010/output/"
    assert request["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3Uri"] == f"s3://{BUCKET}/benchmarks/"


# CLI


@pytest.fixture
def no_aws(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the command reached AWS settings")

    monkeypatch.setattr(AwsSettings, "load", boom)


@pytest.fixture
def repo_cwd(monkeypatch):
    monkeypatch.chdir(REPO)


def test_launch_experiment_dry_run_prints_the_spec_without_aws(no_aws, repo_cwd):
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "launch-experiment",
            "configs/experiments/round1/mdeberta.yaml",
            "--dry-run",
            "--dataset-version",
            "smoke-llm-1",
            "--epochs",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "mdeberta-round1" in result.output
    assert "smoke-llm-1" in result.output
    assert "gpu" in result.output
    assert "--epochs" in result.output
    assert "no AWS call" in result.output


def test_launch_experiment_rejects_instance_outside_the_config(no_aws, repo_cwd):
    result = CliRunner().invoke(
        cli.app,
        ["launch-experiment", "configs/experiments/round1/mdeberta.yaml", "--dry-run", "--instance-type", "ml.c7i.4xlarge"],
    )

    assert result.exit_code == 1
    assert "instance_types" in result.output


def test_launch_experiment_rejects_config_outside_configs(no_aws, repo_cwd, tmp_path):
    outside = tmp_path / "exp.yaml"
    outside.write_text(
        "name: x\nfamily: crfsuite\ndataset_version: v1\nhead: crf\nmodel: {name: crf}\njob:\n  instance_types: [ml.c7i.4xlarge]\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli.app, ["launch-experiment", str(outside), "--dry-run"])

    assert result.exit_code == 1
    assert "configs/" in result.output


def test_bench_launch_rejects_a_repeated_job_without_aws(no_aws):
    result = CliRunner().invoke(cli.app, ["bench-launch", "qs-a-1", "qs-a-1"])

    assert result.exit_code == 1
    assert "once" in result.output


def test_sweep_record_has_the_rows_and_start_time():
    rows = run_sweep(
        [make_cfg()],
        quotas=gpu_quotas(),
        running={},
        launch_one=lambda cfg, instance: "qs-mdeberta-round1-1",
        describe=lambda job: "Completed",
        wait=False,
        poll_s=60,
        sleep=lambda _: None,
        echo=lambda _: None,
    )
    record = sweep_record(rows, wait=False, now=NOW)

    assert record["rows"][0] == {
        "name": "mdeberta-round1",
        "job": "qs-mdeberta-round1-1",
        "instance": "ml.g6.xlarge",
        "status": "submitted",
    }
    assert record["started"] == "2026-12-06T09:00:00"


# run_sweep: failures, freed slots and reasons


def test_run_sweep_ends_failed_and_stopped_jobs_and_frees_their_slots():
    cfgs = [make_cfg(name=f"m{i}-round1") for i in range(4)]
    calls: dict[str, int] = {}

    def describe(job):
        calls[job] = calls.get(job, 0) + 1
        if job == "qs-m0-round1-1":
            return "Failed"
        if job == "qs-m1-round1-1":
            return "Stopped"
        if job == "qs-m2-round1-1":
            return "Completed" if calls[job] >= 2 else "InProgress"
        return "Completed"

    rows = run_sweep(
        cfgs,
        quotas=gpu_quotas(),
        running={},
        launch_one=lambda cfg, instance: f"qs-{cfg.name}-1",
        describe=describe,
        wait=True,
        poll_s=60,
        sleep=lambda _: None,
        echo=lambda _: None,
    )

    by_name = {row.name: row for row in rows}
    assert by_name["m0-round1"].status == "Failed"
    assert by_name["m1-round1"].status == "Stopped"
    assert by_name["m2-round1"].status == "Completed"
    # m3 waited for a slot, and m0's failure freed the first GPU type.
    assert by_name["m3-round1"].status == "Completed"
    assert by_name["m3-round1"].instance == "ml.g6.xlarge"


def test_run_sweep_reuses_a_slot_freed_by_a_rejection_without_waiting():
    quotas = {
        quota_name_for("ml.g6.xlarge", "training", True): 1,
        quota_name_for("ml.g5.xlarge", "training", True): 1,
    }
    cfgs = [
        make_cfg(name="m0-round1", types=("ml.g6.xlarge",)),
        make_cfg(name="m1-round1", types=("ml.g6.xlarge", "ml.g5.xlarge")),
        make_cfg(name="m2-round1", types=("ml.g5.xlarge",)),
    ]

    def launch_one(cfg, instance):
        if cfg.name == "m0-round1":
            raise PreflightError(["image is not in ECR"])
        return f"qs-{cfg.name}-1"

    rows = run_sweep(
        cfgs,
        quotas=quotas,
        running={},
        launch_one=launch_one,
        describe=lambda job: "InProgress",
        wait=False,
        poll_s=60,
        sleep=lambda _: None,
        echo=lambda _: None,
    )

    by_name = {row.name: row for row in rows}
    assert by_name["m0-round1"].status.startswith("rejected")
    # The plan made before the rejection put m1 on g5. Re-planning moves it to the g6 slot the rejection freed.
    assert by_name["m1-round1"].instance == "ml.g6.xlarge"
    assert by_name["m2-round1"].instance == "ml.g5.xlarge"


def test_run_sweep_says_why_a_config_was_not_launched():
    cfgs = [
        make_cfg(name="a-round1", types=("ml.g6.xlarge",)),
        make_cfg(name="b-round1", types=("ml.g6e.xlarge",)),
        make_cfg(name="c-round1", types=("ml.g6.xlarge",)),
    ]
    quotas = {quota_name_for("ml.g6.xlarge", "training", True): 1}
    rows = run_sweep(
        cfgs,
        quotas=quotas,
        running={},
        launch_one=lambda cfg, instance: f"qs-{cfg.name}-1",
        describe=lambda job: "InProgress",
        wait=False,
        poll_s=60,
        sleep=lambda _: None,
        echo=lambda _: None,
    )

    by_name = {row.name: row for row in rows}
    assert by_name["a-round1"].status == "submitted"
    assert by_name["b-round1"].status == (
        "not launched: quota " + quota_name_for("ml.g6e.xlarge", "training", True) + " is 0 or missing"
    )
    assert by_name["c-round1"].status == "not launched: no free ml.g6.xlarge slot"


def test_run_sweep_updates_rows_in_place_and_reports_each_change():
    cfgs = [make_cfg(name="m0-round1")]
    rows = new_rows(cfgs)
    seen: list[str] = []
    run_sweep(
        cfgs,
        rows=rows,
        quotas=gpu_quotas(),
        running={},
        launch_one=lambda cfg, instance: "qs-m0-round1-1",
        describe=lambda job: "Completed",
        wait=True,
        poll_s=60,
        sleep=lambda _: None,
        echo=lambda _: None,
        on_update=lambda: seen.append(rows[0].status),
    )

    assert rows[0].status == "Completed"
    assert seen[0] == "submitted"
    assert seen[-1] == "Completed"


# resume_problems and the launch preflight merge


class _FakeTrainingSM:
    def __init__(self, status: str | None):
        self.status = status

    def describe_training_job(self, TrainingJobName):
        if self.status is None:
            raise ClientError({"Error": {"Code": "ValidationException", "Message": "not found"}}, "DescribeTrainingJob")
        return {"TrainingJobName": TrainingJobName, "TrainingJobStatus": self.status, "FailureReason": ""}


class _FakeS3Count:
    def __init__(self, count: int):
        self.count = count

    def list_objects_v2(self, **kwargs):
        return {"KeyCount": self.count}


OLD_JOB = "qs-mdeberta-round1-20261205-101010"


@pytest.mark.parametrize(
    ("status", "checkpoints", "expected"),
    [
        ("Completed", 1, []),
        ("Failed", 1, []),
        ("InProgress", 1, "still InProgress"),
        ("Stopping", 1, "still Stopping"),
        ("Failed", 0, "no checkpoints"),
    ],
)
def test_resume_problems(s, status, checkpoints, expected):
    problems = resume_problems(OLD_JOB, s, s3=_FakeS3Count(checkpoints), sm=_FakeTrainingSM(status))

    if expected == []:
        assert problems == []
    else:
        assert len(problems) == 1 and expected in problems[0]


def test_resume_problems_names_a_missing_job(s):
    problems = resume_problems(OLD_JOB, s, s3=_FakeS3Count(1), sm=_FakeTrainingSM(None))

    assert problems and "no training job named" in problems[0]


def test_resume_problems_without_sagemaker_checks_only_checkpoints(s):
    assert resume_problems(OLD_JOB, s, s3=_FakeS3Count(1)) == []
    assert "no checkpoints" in resume_problems(OLD_JOB, s, s3=_FakeS3Count(0))[0]


def test_launch_merges_resume_problems_with_preflight_problems(s, monkeypatch):
    def fake_preflight(spec, settings, **kwargs):
        return ["image is not in ECR"]

    monkeypatch.setattr(jobs_mod, "preflight", fake_preflight)
    spec = job_spec_for(make_cfg(), hf_spec_path(), "ml.g6.xlarge")

    with pytest.raises(PreflightError) as info:
        jobs_mod.launch(
            spec,
            s,
            sm=_FakeTrainingSM("Completed"),
            tag=TAG,
            s3=_FakeS3Count(0),
            now=NOW,
            checkpoints_from=OLD_JOB,
        )

    assert info.value.problems[0] == "image is not in ECR"
    assert any("no checkpoints" in problem for problem in info.value.problems)


def test_run_training_applies_overrides_to_the_model_meta(tmp_path, tiny_dataset):
    """The container trains with the overrides the launcher passed as flags, and the model meta records them."""
    from qshield.train.registry import META_NAME
    from qshield.train.runner import run_training

    cfg_path = tmp_path / "crf.yaml"
    cfg_path.write_text(
        "\n".join([
            "name: crf-override",
            "family: crfsuite",
            "dataset_version: tiny",
            "head: crf",
            "model:",
            "  name: lbfgs",
            "  algorithm: lbfgs",
            f"  resources_dir: {REPO / 'resources'}",
            "  c1_grid: [0.1]",
            "  c2_grid: [0.05]",
            "  max_iterations: 20",
            "job:",
            "  instance_types: [ml.c7i.4xlarge]",
            "",
        ]),
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    run_training(cfg_path, tiny_dataset, model_dir, tmp_path / "ckpt", dataset_version="v-override")

    meta = json.loads((model_dir / META_NAME).read_text(encoding="utf-8"))
    assert meta["config"]["dataset_version"] == "v-override"
    assert meta["config"]["dataset_version"] != "tiny"


# CLI: the submitting paths, with launch and boto clients stubbed


TAG_FAKE = "0123456789ab"
HF_YAML = """name: {name}-round1
family: hf
dataset_version: v1
head: softmax
model: {{name: microsoft/mdeberta-v3-base}}
job:
  instance_types: [ml.g6.xlarge]
"""


class _FakeQuotaClient:
    """Two spot g6 slots, so both sweep configs fit unless a test fails one."""

    def list_service_quotas(self, ServiceCode, NextToken=None):
        return {"Quotas": [{"QuotaName": "ml.g6.xlarge for spot training job usage", "Value": 2.0}]}


class _FakeSweepSM:
    def list_training_jobs(self, **kwargs):
        return {"TrainingJobSummaries": []}


class _FakeSettingsForCli:
    region = "eu-central-1"

    def session(self):
        return self

    def client(self, service, region_name=None):
        return {"sagemaker": _FakeSweepSM(), "service-quotas": _FakeQuotaClient()}[service]


@pytest.fixture
def stub_aws(monkeypatch):
    monkeypatch.setattr(cli.AwsSettings, "load", lambda *a, **k: _FakeSettingsForCli())
    monkeypatch.setattr(cli.image_mod, "image_tag", lambda allow_dirty=False: TAG_FAKE)


@pytest.fixture
def fake_launch(monkeypatch, stub_aws):
    calls: list[tuple[JobSpec, dict]] = []

    def record(spec, settings, **kwargs):
        calls.append((spec, kwargs))
        return f"qs-{spec.name}-1"

    monkeypatch.setattr(cli, "launch", record)
    return calls


def test_launch_experiment_submits_with_its_flags(repo_cwd, fake_launch):
    result = CliRunner().invoke(
        cli.app,
        [
            "launch-experiment",
            "configs/experiments/round1/mdeberta.yaml",
            "--dataset-version",
            "smoke-llm-1",
            "--epochs",
            "1",
            "--resume-from",
            "qs-old-1",
            "--wait",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "submitted qs-mdeberta-round1-1" in result.output
    (spec, kwargs), = fake_launch
    assert spec.inputs == {"dataset": "dataset:smoke-llm-1"}
    assert spec.command[-4:] == ["--dataset-version", "smoke-llm-1", "--epochs", "1"]
    assert kwargs["checkpoints_from"] == "qs-old-1"
    assert kwargs["wait"] is True
    assert kwargs["tag"] == TAG_FAKE


def test_bench_launch_submits_one_channel_per_job(stub_aws, fake_launch):
    result = CliRunner().invoke(cli.app, ["bench-launch", "qs-a-1", "qs-b-1", "--dataset-version", "v1"])

    assert result.exit_code == 0, result.output
    (spec, kwargs), = fake_launch
    assert spec.kind == "processing"
    assert spec.inputs == {"m0": "run:qs-a-1", "m1": "run:qs-b-1", "dataset": "dataset:v1"}
    assert kwargs["tag"] == TAG_FAKE


# CLI: sweep, which must keep its record current through errors and interrupts


@pytest.fixture
def sweep_env(tmp_path, monkeypatch, stub_aws):
    monkeypatch.chdir(tmp_path)
    experiments = tmp_path / "configs" / "experiments"
    experiments.mkdir(parents=True)
    for name in ("a", "b"):
        (experiments / f"{name}.yaml").write_text(HF_YAML.format(name=name), encoding="utf-8")

    hooks: dict[str, object] = {}
    launched: list[str] = []

    def fake_launch(spec, settings, **kwargs):
        launched.append(spec.name)
        hook = hooks.get(spec.name)
        if hook is not None:
            hook()
        return f"qs-{spec.name}-1"

    monkeypatch.setattr(cli, "launch", fake_launch)
    monkeypatch.setattr(cli, "describe_job", lambda job, sm: SimpleNamespace(status="Completed"))
    return SimpleNamespace(root=tmp_path, hooks=hooks, launched=launched, monkeypatch=monkeypatch)


def _sweep_record(root: Path) -> dict:
    files = sorted((root / "data" / "sweeps").glob("*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text(encoding="utf-8"))


def _client_error(code: str, message: str, operation: str = "CreateTrainingJob") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, operation)


def test_sweep_records_a_launch_error_and_launches_the_rest(sweep_env):
    def refused():
        raise _client_error("ResourceLimitExceeded", "over quota")

    sweep_env.hooks["a-round1"] = refused
    result = CliRunner().invoke(cli.app, ["sweep", "configs/experiments"])

    assert result.exit_code == 0, result.output
    record = _sweep_record(sweep_env.root)
    rows = {row["name"]: row for row in record["rows"]}
    assert rows["a-round1"]["status"] == "error: ResourceLimitExceeded: over quota"
    assert rows["a-round1"]["job"] is None
    assert rows["b-round1"]["status"] == "submitted"
    assert record["wait"] is False
    assert "started" in record


def test_sweep_interrupt_keeps_the_record_and_names_submitted_jobs(sweep_env):
    def interrupted():
        raise KeyboardInterrupt

    sweep_env.hooks["b-round1"] = interrupted
    result = CliRunner().invoke(cli.app, ["sweep", "configs/experiments"])

    assert result.exit_code == 130
    assert "still submitted: qs-a-round1-1" in result.output
    rows = {row["name"]: row for row in _sweep_record(sweep_env.root)["rows"]}
    assert rows["a-round1"]["status"] == "submitted"
    assert rows["b-round1"]["status"] == "queued"


def test_sweep_survives_a_failed_poll_while_waiting(sweep_env):
    polls: dict[str, int] = {}

    def describe(job, sm):
        polls[job] = polls.get(job, 0) + 1
        if job == "qs-a-round1-1" and polls[job] == 1:
            raise _client_error("ThrottlingException", "slow down", "DescribeTrainingJob")
        return SimpleNamespace(status="Completed")

    sweep_env.monkeypatch.setattr(cli, "describe_job", describe)
    sweep_env.monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    result = CliRunner().invoke(cli.app, ["sweep", "configs/experiments", "--wait", "--poll-s", "1"])

    assert result.exit_code == 0, result.output
    rows = {row["name"]: row for row in _sweep_record(sweep_env.root)["rows"]}
    assert rows["a-round1"]["status"] == "Completed"
    assert rows["b-round1"]["status"] == "Completed"
    assert record_has_wait(sweep_env.root)


def record_has_wait(root: Path) -> bool:
    return _sweep_record(root)["wait"] is True
