"""SageMaker job specs (YAML), the preflight checks and the launcher.

A job spec names one Processing or Training job: image, instance, command, and the S3 inputs and outputs. ``preflight``
checks the spec against the account before anything is submitted: instance type, service quota, image in ECR, dataset
version and tokens in ``env``. ``launch`` runs the same checks and then submits the job with plain boto3 requests.
``--local`` runs the same command on this machine instead.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import yaml
from botocore.exceptions import ClientError

from qshield.aws.image import image_exists, image_tag
from qshield.aws.settings import AwsSettings, SettingsError
from qshield.aws.storage import (
    InvalidVersionError,
    _check_version,
    dataset_uri,
    version_exists,
)

JOB_KINDS = ("processing", "training")
IMAGES = ("cpu", "gpu")
POLL_SECONDS = 30
TERMINAL_STATES = frozenset({"Completed", "Failed", "Stopped"})
_NAME_RE = re.compile(r"[a-z0-9-]{1,30}")
# A SageMaker job name: alphanumerics and single hyphens, at most 63 characters.
_JOB_NAME_RE = re.compile(r"[A-Za-z0-9](?:-*[A-Za-z0-9]){0,62}")
TRAINING_OUTPUT_DIR = "output"
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_SENSITIVE_KEY_RE = re.compile(r"(?i)(token|secret|password|api_key)")
_PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
_RESERVED_ENV = frozenset(
    {
        "QSHIELD_BUCKET",
        "QSHIELD_MLFLOW_ARN",
        "QSHIELD_HF_SECRET_ID",
        "QSHIELD_JOB_NAME",
        "AWS_REGION",
    }
)
_REQUIRED = ("name", "kind", "image", "instance_type", "max_runtime_s", "command")


class JobSpecError(ValueError):
    """Raised when a job spec is malformed, names an unknown key, alias or placeholder, or is inconsistent."""


class PreflightError(RuntimeError):
    """Raised by ``launch`` when preflight finds problems. ``problems`` lists every one."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class TokenInSpecError(RuntimeError):
    """Raised when a job request would carry a credential: a token-like value or a credential-named env key."""


class LaunchError(RuntimeError):
    """Raised by ``launch(wait=True)`` when the submitted job ends in a state other than Completed."""


class JobState(NamedTuple):
    kind: str
    status: str
    reason: str


@dataclass
class JobSpec:
    name: str
    kind: str
    image: str
    instance_type: str
    max_runtime_s: int
    command: list[str]
    instance_count: int = 1
    volume_gb: int = 50
    spot: bool = False
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    continuous_outputs: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    dataset_version: str | None = None
    # Training only: types SageMaker may use, in order, when instance_type has no capacity.
    fallback_instance_types: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | str) -> JobSpec:
        path = Path(path)
        if not path.is_file():
            raise JobSpecError(f"missing job spec {path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.from_mapping(data, str(path))

    @classmethod
    def from_mapping(cls, data: Any, source: str = "job spec") -> JobSpec:
        if not isinstance(data, dict):
            raise JobSpecError(f"{source} must contain a mapping")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(str(key) for key in data if key not in known)
        if unknown:
            raise JobSpecError(f"unknown key(s) {unknown} in {source}")
        missing = [key for key in _REQUIRED if key not in data]
        if missing:
            raise JobSpecError(f"missing key(s) {missing} in {source}")
        spec = cls(**data)
        _validate(spec, source)
        return spec


def _validate(spec: JobSpec, where: str) -> None:
    def fail(message: str) -> None:
        raise JobSpecError(f"{where}: {message}")

    if not isinstance(spec.name, str) or not _NAME_RE.fullmatch(spec.name):
        fail("name must match [a-z0-9-] and be 1 to 30 characters")
    if spec.kind not in JOB_KINDS:
        fail(f"kind must be one of {', '.join(JOB_KINDS)}")
    if spec.image not in IMAGES:
        fail(f"image must be one of {', '.join(IMAGES)}")
    if not isinstance(spec.instance_type, str) or not spec.instance_type:
        fail("instance_type must be a non-empty string")
    for key in ("instance_count", "volume_gb", "max_runtime_s"):
        value = getattr(spec, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            fail(f"{key} must be a positive integer")
    if not isinstance(spec.spot, bool):
        fail("spot must be true or false")
    if spec.spot and spec.kind != "training":
        fail("spot is only allowed for training jobs")
    if spec.fallback_instance_types:
        if spec.kind != "training" or spec.spot:
            fail("fallback_instance_types is only allowed for on-demand training jobs")
        if len(spec.fallback_instance_types) > 4:
            fail("fallback_instance_types takes at most 4 types (SageMaker allows 5 in all)")
    if not isinstance(spec.command, list) or not spec.command or not all(isinstance(arg, str) for arg in spec.command):
        fail("command must be a non-empty list of strings")

    _check_named_aliases(spec.inputs, "input", where, output=False)
    _check_named_aliases(spec.outputs, "output", where, output=True)
    shared = sorted(set(spec.inputs) & set(spec.outputs))
    if shared:
        fail(
            f"input and output names must be globally unique, but {shared} are used as both an input and an output "
            "(SageMaker rejects this with ValidationException: Input and Output names must be globally unique); "
            "rename one side"
        )
    if spec.kind == "training" and spec.outputs:
        fail("outputs are only supported for processing jobs; training writes {model} and {checkpoints}")

    if not isinstance(spec.continuous_outputs, list) or not all(isinstance(n, str) for n in spec.continuous_outputs):
        fail("continuous_outputs must be a list of output names")
    if spec.continuous_outputs and spec.kind != "processing":
        fail("continuous_outputs is only allowed for processing jobs")
    unknown_outputs = [n for n in spec.continuous_outputs if n not in spec.outputs]
    if unknown_outputs:
        fail(f"continuous_outputs names unknown output(s) {unknown_outputs}")

    if not isinstance(spec.env, dict):
        fail("env must be a mapping")
    for key, value in spec.env.items():
        if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
            fail(f"env key {key!r} is not a valid variable name")
        if key in _RESERVED_ENV:
            fail(f"env key {key} is set by the launcher")
        if not isinstance(value, str):
            fail(f"env {key} must be a string: quote the value in YAML")

    if spec.dataset_version is not None:
        if not isinstance(spec.dataset_version, str):
            fail("dataset_version must be a string: quote it in YAML")
        try:
            _check_version(spec.dataset_version)
        except InvalidVersionError as exc:
            fail(str(exc))

    for name, alias in spec.outputs.items():
        if alias.startswith("s3://") and (_s3_key(alias) == "" or _s3_key(alias).startswith("datasets")):
            fail(f"output {name} is an s3:// path into dataset storage; use the dataset alias instead")

    for arg in spec.command:
        for token in _PLACEHOLDER_RE.findall(arg):
            _check_token(spec, token, where)

    if "dataset" in spec.outputs.values():
        _check_dataset_output(spec, where)


def _s3_key(uri: str) -> str:
    """The key part of ``s3://bucket/key``, or "" for a bucket-only URI."""
    _, _, rest = uri[len("s3://") :].partition("/")
    return rest


def _version_flag_values(command: list[str]) -> list[str]:
    """Every value given to ``--version`` in ``command``, in either ``--version V`` or ``--version=V`` form."""
    values: list[str] = []
    for index, arg in enumerate(command):
        if arg == "--version":
            values.append(command[index + 1] if index + 1 < len(command) else "")
        elif arg.startswith("--version="):
            values.append(arg.split("=", 1)[1])
    return values


def _check_dataset_output(spec: JobSpec, where: str) -> None:
    """A ``dataset`` output writes version ``dataset_version``, so the command must write that same version."""
    if spec.dataset_version is None:
        raise JobSpecError(f"{where}: an output is 'dataset' so dataset_version must be set")
    values = _version_flag_values(spec.command)
    if not values:
        raise JobSpecError(f"{where}: a dataset output needs --version {{dataset_version}} in the command")
    for value in values:
        if value not in ("{dataset_version}", spec.dataset_version):
            raise JobSpecError(
                f"{where}: --version {value} does not match dataset_version {spec.dataset_version}; "
                "the dataset would be written under a different version"
            )


def _credential_findings(spec: JobSpec) -> list[str]:
    """Credentials that must not reach a job request. Messages name the place, never the value."""
    findings: list[str] = []
    for index, arg in enumerate(spec.command):
        if _TOKEN_RE.search(arg):
            findings.append(f"command argument {index} contains a Hugging Face token")
    for label, mapping in (("input", spec.inputs), ("output", spec.outputs)):
        for name, alias in mapping.items():
            if _TOKEN_RE.search(alias):
                findings.append(f"{label} {name} alias contains a Hugging Face token")
    for key, value in spec.env.items():
        if _SENSITIVE_KEY_RE.search(key):
            findings.append(f"env key {key} names a credential: tokens and secrets never go in job specs")
        if _TOKEN_RE.search(value):
            findings.append(f"env {key} contains a Hugging Face token: the job reads its secret itself")
    return findings


def _check_named_aliases(mapping: Any, label: str, where: str, *, output: bool) -> None:
    if not isinstance(mapping, dict):
        raise JobSpecError(f"{where}: {label}s must be a mapping of name to alias")
    for name, alias in mapping.items():
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise JobSpecError(f"{where}: {label} name {name!r} must match [a-z0-9-] and be 1 to 30 characters")
        if not isinstance(alias, str) or not _alias_ok(alias, output=output):
            raise JobSpecError(f"{where}: {label} {name} has unknown alias {alias!r}")


def _alias_ok(alias: str, *, output: bool) -> bool:
    """Input aliases: raw, cache, dataset:<version>, run:<training-job>, s3://.
    Output aliases: raw, dataset, cache, benchmarks, s3://."""
    if alias.startswith("s3://"):
        return len(alias) > len("s3://")
    if output:
        return alias in ("raw", "dataset", "cache", "benchmarks")
    if alias in ("raw", "cache"):
        return True
    if alias.startswith("run:"):
        return _JOB_NAME_RE.fullmatch(alias.split(":", 1)[1]) is not None
    if alias.startswith("dataset:"):
        try:
            _check_version(alias.split(":", 1)[1])
        except InvalidVersionError:
            return False
        return True
    return False


def _check_token(spec: JobSpec, token: str, where: str) -> None:
    role, _, name = token.partition(":")
    if token == "dataset_version":
        if spec.dataset_version is None:
            raise JobSpecError(f"{where}: placeholder {{dataset_version}} needs dataset_version to be set")
        return
    if token in ("model", "checkpoints"):
        if spec.kind != "training":
            raise JobSpecError(f"{where}: placeholder {{{token}}} is only available to training jobs")
        return
    if role == "input" and name in spec.inputs:
        return
    if role == "output" and name in spec.outputs:
        return
    raise JobSpecError(f"{where}: unknown placeholder {{{token}}}")


def job_name(spec: JobSpec, now: datetime) -> str:
    """``qs-<name>-<YYYYmmdd-HHMMSS>``. Names are at most 30 characters, so the result is at most 49."""
    return f"qs-{spec.name}-{now:%Y%m%d-%H%M%S}"


def image_uri(spec: JobSpec, s: AwsSettings, tag: str) -> str:
    repo = s.ecr_gpu if spec.image == "gpu" else s.ecr_cpu
    if not repo:
        raise SettingsError(f"ecr_{spec.image} is not set: run qshield aws sync-outputs")
    return f"{repo}:{tag}"


# Placeholders


def resolve_command(spec: JobSpec, s: AwsSettings | None = None, *, local: bool = False) -> list[str]:
    """``spec.command`` with every placeholder replaced by its container path, or its local path when ``local``."""
    return [_PLACEHOLDER_RE.sub(lambda m: _resolve_token(spec, m.group(1), local), arg) for arg in spec.command]


def _resolve_token(spec: JobSpec, token: str, local: bool) -> str:
    if token == "model":
        return "data/model" if local else "/opt/ml/model"
    if token == "checkpoints":
        return "data/checkpoints" if local else "/opt/ml/checkpoints"
    if token == "dataset_version":
        if spec.dataset_version is None:
            raise JobSpecError("placeholder {dataset_version} needs dataset_version to be set")
        return spec.dataset_version
    role, _, name = token.partition(":")
    if role == "input":
        if local:
            return _local_input(spec.inputs[name])
        channel = "/opt/ml/processing/input" if spec.kind == "processing" else "/opt/ml/input/data"
        return f"{channel}/{name}"
    if role == "output":
        if local:
            return _local_output(spec.outputs[name])
        return f"/opt/ml/processing/output/{name}"
    raise JobSpecError(f"unknown placeholder {{{token}}}")


def _local_input(alias: str) -> str:
    if alias == "raw":
        return "data/raw"
    if alias == "cache":
        return "data/cache/llm"
    if alias.startswith("dataset:"):
        return f"data/{alias.split(':', 1)[1]}"
    raise JobSpecError(f"input {alias} has no local path: with --local use raw, cache or dataset:<version>")


def _local_output(alias: str) -> str:
    if alias == "raw":
        return "data/raw"
    if alias == "dataset":
        return "data/"
    if alias == "cache":
        return "data/cache/llm"
    if alias == "benchmarks":
        return "data/benchmarks"
    raise JobSpecError(f"output {alias} has no local path: with --local use dataset, cache or benchmarks")


def _bucket(s: AwsSettings) -> str:
    if not s.bucket:
        raise SettingsError("bucket is not set: run qshield aws sync-outputs")
    return s.bucket


def _remote_input(alias: str, s: AwsSettings) -> str:
    if alias.startswith("s3://"):
        return alias
    if alias == "raw":
        return f"s3://{_bucket(s)}/{s.raw_prefix}/"
    if alias == "cache":
        return f"s3://{_bucket(s)}/{s.cache_prefix}/"
    if alias.startswith("run:"):
        # The training launcher sets S3OutputPath to runs/<job>/, and SageMaker writes <job>/output/ below it.
        job = alias.split(":", 1)[1]
        return f"s3://{_bucket(s)}/runs/{job}/{job}/{TRAINING_OUTPUT_DIR}/"
    return dataset_uri(s, alias.split(":", 1)[1])


def _remote_output(alias: str, s: AwsSettings) -> str:
    if alias.startswith("s3://"):
        return alias
    if alias == "raw":
        return f"s3://{_bucket(s)}/{s.raw_prefix}/"
    if alias == "dataset":
        return f"s3://{_bucket(s)}/{s.dataset_prefix}/"
    if alias == "benchmarks":
        return f"s3://{_bucket(s)}/benchmarks/"
    return f"s3://{_bucket(s)}/{s.cache_prefix}/"


# Requests


def build_request(
    spec: JobSpec,
    s: AwsSettings,
    image_uri: str,
    now: datetime,
    *,
    checkpoints_from: str | None = None,
) -> dict[str, Any]:
    """Keyword arguments for ``create_processing_job`` or ``create_training_job``. Never contains a token.

    ``checkpoints_from`` (training only) names an earlier training job whose checkpoints this job restores: SageMaker
    downloads ``runs/<job>/checkpoints/`` to ``/opt/ml/checkpoints`` at start, so the trainer resumes from them.

    Raises ``TokenInSpecError`` if the spec carries a credential, whether or not preflight ran.
    """
    findings = _credential_findings(spec)
    if findings:
        raise TokenInSpecError("refusing to build the job request: " + "; ".join(findings))
    if not s.role_arn:
        raise SettingsError("role_arn is not set: run qshield aws sync-outputs")
    name = job_name(spec, now)
    checkpoint_job = name
    if checkpoints_from is not None:
        if spec.kind != "training":
            raise JobSpecError("checkpoints_from is only allowed for training jobs")
        if not _JOB_NAME_RE.fullmatch(checkpoints_from):
            raise JobSpecError(f"checkpoints_from {checkpoints_from!r} is not a job name")
        checkpoint_job = checkpoints_from
    bucket = _bucket(s)
    entrypoint = ["qshield", *resolve_command(spec, s)]
    git_sha = image_uri.rsplit(":", 1)[-1]
    tags = [
        {"Key": "project", "Value": "qshield"},
        {"Key": "git_sha", "Value": git_sha},
        {"Key": "dataset_version", "Value": spec.dataset_version or "none"},
    ]
    environment = {
        "QSHIELD_BUCKET": bucket,
        "QSHIELD_MLFLOW_ARN": s.mlflow_arn or "",
        "QSHIELD_HF_SECRET_ID": s.hf_secret_id,
        "QSHIELD_JOB_NAME": name,
        "AWS_REGION": s.region,
        **spec.env,
    }
    resources = {
        "InstanceCount": spec.instance_count,
        "InstanceType": spec.instance_type,
        "VolumeSizeInGB": spec.volume_gb,
    }

    if spec.kind == "processing":
        request: dict[str, Any] = {
            "ProcessingJobName": name,
            "RoleArn": s.role_arn,
            "AppSpecification": {
                "ImageUri": image_uri,
                "ContainerEntrypoint": entrypoint,
            },
            "ProcessingResources": {"ClusterConfig": resources},
            "StoppingCondition": {"MaxRuntimeInSeconds": spec.max_runtime_s},
            "Environment": environment,
            "Tags": tags,
        }
        if spec.inputs:
            request["ProcessingInputs"] = [
                {
                    "InputName": input_name,
                    "S3Input": {
                        "S3Uri": _remote_input(alias, s),
                        "LocalPath": f"/opt/ml/processing/input/{input_name}",
                        "S3DataType": "S3Prefix",
                        "S3InputMode": "File",
                        "S3DataDistributionType": "FullyReplicated",
                    },
                }
                for input_name, alias in spec.inputs.items()
            ]
        if spec.outputs:
            request["ProcessingOutputConfig"] = {
                "Outputs": [
                    {
                        "OutputName": output_name,
                        "S3Output": {
                            "S3Uri": _remote_output(alias, s),
                            "LocalPath": f"/opt/ml/processing/output/{output_name}",
                            "S3UploadMode": "Continuous" if output_name in spec.continuous_outputs else "EndOfJob",
                        },
                    }
                    for output_name, alias in spec.outputs.items()
                ]
            }
        return request

    stopping: dict[str, Any] = {"MaxRuntimeInSeconds": spec.max_runtime_s}
    if spec.spot:
        stopping["MaxWaitTimeInSeconds"] = 2 * spec.max_runtime_s
    if spec.fallback_instance_types:
        resources = {
            "VolumeSizeInGB": spec.volume_gb,
            "InstancePreferences": [
                {"InstanceType": kind, "InstanceCount": spec.instance_count}
                for kind in (spec.instance_type, *spec.fallback_instance_types)
            ],
        }
    request = {
        "TrainingJobName": name,
        "RoleArn": s.role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": entrypoint,
        },
        "ResourceConfig": resources,
        "StoppingCondition": stopping,
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/runs/{name}/"},
        "CheckpointConfig": {
            "S3Uri": f"s3://{bucket}/runs/{checkpoint_job}/checkpoints/",
            "LocalPath": "/opt/ml/checkpoints",
        },
        "EnableManagedSpotTraining": spec.spot,
        "Environment": environment,
        "Tags": tags,
    }
    if spec.inputs:
        request["InputDataConfig"] = [
            {
                "ChannelName": input_name,
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": _remote_input(alias, s),
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "InputMode": "File",
            }
            for input_name, alias in spec.inputs.items()
        ]
    return request


# Preflight


def quota_name(spec: JobSpec) -> str:
    return quota_name_for(spec.instance_type, spec.kind, spec.spot)


def quota_name_for(instance_type: str, kind: str, spot: bool) -> str:
    """The Service Quotas name that limits ``kind`` jobs on ``instance_type`` (spot training has its own quota)."""
    if kind == "processing":
        return f"{instance_type} for processing job usage"
    if spot:
        return f"{instance_type} for spot training job usage"
    return f"{instance_type} for training job usage"


def _find_quota(quotas: Any, name: str) -> float | None:
    """The ``Value`` of the sagemaker quota called ``name``, paginating ``list_service_quotas``; None if absent."""
    params: dict[str, Any] = {"ServiceCode": "sagemaker"}
    while True:
        response = quotas.list_service_quotas(**params)
        for item in response.get("Quotas", []):
            if item["QuotaName"] == name:
                return float(item["Value"])
        token = response.get("NextToken")
        if not token:
            return None
        params = {"ServiceCode": "sagemaker", "NextToken": token}


def _input_location(alias: str, s: AwsSettings) -> tuple[str, str]:
    """The (bucket, key prefix) an input alias reads from."""
    uri = _remote_input(alias, s)
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    return bucket, prefix


def _empty_input_problems(spec: JobSpec, s: AwsSettings, s3: Any) -> list[str]:
    """One problem per input whose S3 prefix holds no objects: SageMaker refuses to start such a job."""
    if not spec.inputs:
        return []
    client = s3 if s3 is not None else s.session().client("s3")
    problems: list[str] = []
    for name, alias in spec.inputs.items():
        bucket, prefix = _input_location(alias, s)
        listed = client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
        if listed.get("KeyCount", 0) == 0:
            if alias == "raw":
                hint = "run qshield launch configs/jobs/fetch-raw.yaml first"
            elif alias == "cache":
                hint = "run qshield aws init-cache"
            elif alias.startswith("run:"):
                hint = f"check the training job with qshield jobs status {alias.split(':', 1)[-1]}"
            else:
                hint = f"publish dataset {alias.split(':', 1)[-1]} first"
            problems.append(f"input {name} ({alias}) has no objects under s3://{bucket}/{prefix}: {hint}")
    return problems


def resume_problems(job: str, s: AwsSettings, s3: Any = None, sm: Any = None) -> list[str]:
    """Problems that stop a resume from ``job``: no such training job, a job still InProgress or Stopping (its
    checkpoints are still being written), or no checkpoints in S3 (a resumed launch would start over).

    The resumed job writes its checkpoints back into ``runs/<job>/checkpoints/``, so it overwrites the source's last
    checkpoint. Only pass a job that has ended, and resume it once.
    """
    if not _JOB_NAME_RE.fullmatch(job):
        return [f"checkpoints_from {job!r} is not a job name"]
    problems: list[str] = []
    if sm is not None:
        try:
            state = _describe_kind(sm, "training", job)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ValidationException":
                raise
            return [f"no training job named {job}: check the name with qshield jobs status {job}"]
        if state.status in ("InProgress", "Stopping"):
            problems.append(
                f"training job {job} is still {state.status}: its checkpoints are still being written; "
                "wait until it has ended before resuming it"
            )
    client = s3 if s3 is not None else s.session().client("s3")
    prefix = f"runs/{job}/checkpoints/"
    listed = client.list_objects_v2(Bucket=_bucket(s), Prefix=prefix, MaxKeys=1)
    if listed.get("KeyCount", 0) == 0:
        problems.append(
            f"no checkpoints under s3://{_bucket(s)}/{prefix}: the job must have checkpointed to resume it; "
            f"check qshield jobs status {job}"
        )
    return problems


def preflight(
    spec: JobSpec,
    s: AwsSettings,
    *,
    tag: str | None = None,
    sm: Any = None,
    quotas: Any = None,
    ecr: Any = None,
    s3: Any = None,
) -> list[str]:
    """Problems that would stop the job from running. An empty list means it can be submitted."""
    problems: list[str] = []
    sm = sm if sm is not None else s.session().client("sagemaker", region_name=s.region)

    shape = "ProcessingInstanceType" if spec.kind == "processing" else "TrainingInstanceType"
    offered = sm.meta.service_model.shape_for(shape).enum
    if spec.instance_type not in offered:
        problems.append(f"instance type {spec.instance_type} is not a valid {shape} (region {s.region})")
    else:
        name = quota_name(spec)
        client = quotas if quotas is not None else s.session().client("service-quotas", region_name=s.region)
        value = _find_quota(client, name)
        if value is None:
            problems.append(f"no service quota named '{name}' in {s.region}: {spec.instance_type} is not offered there")
        elif value < spec.instance_count:
            problems.append(f"service quota '{name}' is {value:g} in {s.region}; the job needs {spec.instance_count}")

    tag = tag if tag is not None else image_tag(False)
    if not image_exists(s, spec.image, tag, ecr=ecr):
        problems.append(
            f"image {image_uri(spec, s, tag)} is not in ECR: run qshield image build {spec.image}"
        )

    if "dataset" in spec.outputs.values():
        version = spec.dataset_version
        if version is None:
            problems.append("an output is 'dataset' but dataset_version is not set")
        elif version_exists(s, version, s3=s3):
            problems.append(
                f"dataset version {version} already exists in S3; versions are immutable: choose a new dataset_version"
            )

    problems.extend(_empty_input_problems(spec, s, s3))
    problems.extend(_credential_findings(spec))
    return problems


# Launcher


def launch(
    spec: JobSpec,
    s: AwsSettings | None,
    *,
    local: bool = False,
    wait: bool = False,
    sm: Any = None,
    run: Callable[..., Any] = subprocess.run,
    tag: str | None = None,
    quotas: Any = None,
    ecr: Any = None,
    s3: Any = None,
    now: datetime | None = None,
    sleep: Callable[[float], Any] = time.sleep,
    echo: Callable[[str], Any] = print,
    checkpoints_from: str | None = None,
) -> str:
    """Submit ``spec`` as a SageMaker job and return its name, or run it locally and return ``"local"``.

    Remote launches run ``preflight`` first and raise ``PreflightError`` listing every problem, before any create call.
    ``tag`` is the image tag (``image_tag(allow_dirty)``); it is computed from git when not given.
    ``checkpoints_from`` resumes from an earlier training job's checkpoints (see ``build_request``).
    """
    if local:
        run(["qshield", *resolve_command(spec, local=True)], check=True)
        return "local"
    if s is None:
        raise SettingsError("AWS settings are required to launch a remote job")
    if checkpoints_from is not None and spec.kind != "training":
        raise JobSpecError("checkpoints_from is only allowed for training jobs")

    client = sm if sm is not None else s.session().client("sagemaker", region_name=s.region)
    tag = tag if tag is not None else image_tag(False)
    problems = preflight(spec, s, tag=tag, sm=client, quotas=quotas, ecr=ecr, s3=s3)
    if checkpoints_from is not None:
        problems.extend(resume_problems(checkpoints_from, s, s3, sm=client))
    if problems:
        raise PreflightError(problems)

    now = now if now is not None else datetime.now(UTC)
    name = job_name(spec, now)
    request = build_request(spec, s, image_uri(spec, s, tag), now, checkpoints_from=checkpoints_from)
    if spec.kind == "processing":
        client.create_processing_job(**request)
    else:
        client.create_training_job(**request)
    if wait:
        _wait(client, spec.kind, name, sleep, echo)
    return name


def _describe_kind(sm: Any, kind: str, name: str) -> JobState:
    if kind == "processing":
        response = sm.describe_processing_job(ProcessingJobName=name)
        return JobState(kind, response["ProcessingJobStatus"], response.get("FailureReason", ""))
    response = sm.describe_training_job(TrainingJobName=name)
    return JobState(kind, response["TrainingJobStatus"], response.get("FailureReason", ""))


def describe_job(name: str, sm: Any) -> JobState:
    """Status of the job ``name``, looked up as a processing job first and then as a training job."""
    try:
        return _describe_kind(sm, "processing", name)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "ValidationException":
            raise
    return _describe_kind(sm, "training", name)


def _wait(
    sm: Any,
    kind: str,
    name: str,
    sleep: Callable[[float], Any],
    echo: Callable[[str], Any],
) -> None:
    """Poll every ``POLL_SECONDS`` and echo each status change until the job reaches a terminal state."""
    last: str | None = None
    while True:
        state = _describe_kind(sm, kind, name)
        if state.status != last:
            echo(f"{name}: {state.status}")
            last = state.status
        if state.status in TERMINAL_STATES:
            break
        sleep(POLL_SECONDS)
    if state.status != "Completed":
        detail = f": {state.reason}" if state.reason else ""
        raise LaunchError(f"{name} ended {state.status}{detail}")
