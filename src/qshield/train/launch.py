"""Experiment launches and the sweep: one SageMaker training job per experiment config, placed on the quota it fits,
and the benchmark job that scores the trained models.

Every function that talks to AWS takes its client as an argument, so tests pass plain fakes. The CLI wires in boto3.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from botocore.exceptions import ClientError

from qshield.aws.jobs import (
    TERMINAL_STATES,
    JobSpec,
    PreflightError,
    _find_quota,
    quota_name_for,
)
from qshield.train.config import ExperimentConfig

BENCH_NAME = "bench"
BENCH_INSTANCE = "ml.c7i.2xlarge"
BENCH_MAX_RUNTIME_S = 6 * 3600
BENCH_VOLUME_GB = 100
DEFAULT_DATASET_VERSION = "v1"
# Both statuses hold their quota: a job that is Stopping still occupies its instances.
QUOTA_HOLDING_STATUSES = ("InProgress", "Stopping")


def job_spec_for(
    cfg: ExperimentConfig,
    cfg_path: str,
    instance_type: str,
    *,
    dataset_version: str | None = None,
    epochs: int | None = None,
) -> JobSpec:
    """The training job for ``cfg``, read from ``cfg_path`` inside the image.

    ``cfg`` is expected to carry any overrides already. ``dataset_version`` and ``epochs`` are the same overrides given
    as flags, so the trainer in the container applies them too: the image holds its own copy of the config file.
    The image is ``gpu`` for the hf and rnn families and ``cpu`` otherwise.
    """
    command = ["train", cfg_path, "--data", "{input:dataset}", "--out", "{model}", "--checkpoints", "{checkpoints}"]
    if dataset_version is not None:
        command += ["--dataset-version", dataset_version]
    if epochs is not None:
        command += ["--epochs", str(epochs)]
    return JobSpec(
        name=cfg.name,
        kind="training",
        image="gpu" if cfg.family in ("hf", "rnn") else "cpu",
        instance_type=instance_type,
        max_runtime_s=cfg.job.max_runtime_s,
        volume_gb=cfg.job.volume_gb,
        spot=cfg.job.spot,
        command=command,
        inputs={"dataset": f"dataset:{cfg.dataset_version}"},
        dataset_version=cfg.dataset_version,
    )


def bench_spec(
    jobs: Sequence[str],
    *,
    instance_type: str = BENCH_INSTANCE,
    dataset_version: str = DEFAULT_DATASET_VERSION,
) -> JobSpec:
    """A processing job that benches the models of ``jobs``. Each training job is one input channel ``m<i>``, so
    ``bench`` gets one ``--models`` directory per model. Its report name comes from the model meta, not the channel."""
    if not jobs:
        raise ValueError("bench needs at least one training job")
    inputs = {f"m{index}": f"run:{job}" for index, job in enumerate(jobs)}
    inputs["dataset"] = f"dataset:{dataset_version}"
    command = ["bench"]
    for index in range(len(jobs)):
        command += ["--models", f"{{input:m{index}}}"]
    command += ["--data", "{input:dataset}", "--out", "{output:bench}"]
    return JobSpec(
        name=BENCH_NAME,
        kind="processing",
        image="cpu",
        instance_type=instance_type,
        max_runtime_s=BENCH_MAX_RUNTIME_S,
        volume_gb=BENCH_VOLUME_GB,
        command=command,
        inputs=inputs,
        outputs={"bench": "benchmarks"},
        dataset_version=dataset_version,
    )


def plan_sweep(
    cfgs: Sequence[ExperimentConfig],
    quotas: dict[str, float],
    running: dict[str, int],
) -> list[tuple[ExperimentConfig, str]]:
    """Give each config the first instance type in ``job.instance_types`` with a free slot, in config order.

    A slot is free when the quota named by ``quota_name_for`` (spot or on-demand, as the config says) exceeds the
    jobs already ``running`` on it plus the slots this plan has taken. Configs without a slot are not in the result.
    """
    in_use = dict(running)
    plan: list[tuple[ExperimentConfig, str]] = []
    for cfg in cfgs:
        for instance in cfg.job.instance_types:
            key = quota_name_for(instance, "training", cfg.job.spot)
            if quotas.get(key, 0) - in_use.get(key, 0) >= 1:
                in_use[key] = in_use.get(key, 0) + 1
                plan.append((cfg, instance))
                break
    return plan


@dataclass
class SweepRow:
    name: str
    job: str | None
    instance: str | None
    status: str


def new_rows(cfgs: Sequence[ExperimentConfig]) -> list[SweepRow]:
    """One ``queued`` row per config, in config order. ``run_sweep`` fills these in place."""
    return [SweepRow(cfg.name, None, None, "queued") for cfg in cfgs]


def _client_error_text(exc: ClientError) -> str:
    error = exc.response.get("Error", {})
    return f"{error.get('Code', 'ClientError')}: {error.get('Message', '')}"


def _not_launched_reason(cfg: ExperimentConfig, quotas: dict[str, float]) -> str:
    """Why no slot was found for ``cfg``: the quota is zero or missing, or every quota it could use is full."""
    reasons: list[str] = []
    for instance in cfg.job.instance_types:
        key = quota_name_for(instance, "training", cfg.job.spot)
        value = quotas.get(key, 0)
        if value < 1:
            reasons.append(f"quota {key} is {value:g} or missing")
        else:
            reasons.append(f"no free {instance} slot")
    return "; ".join(reasons)


def run_sweep(
    cfgs: Sequence[ExperimentConfig],
    *,
    rows: list[SweepRow] | None = None,
    quotas: dict[str, float],
    running: dict[str, int],
    launch_one: Callable[[ExperimentConfig, str], str],
    describe: Callable[[str], str],
    wait: bool,
    poll_s: float,
    sleep: Callable[[float], Any],
    echo: Callable[[str], Any],
    on_update: Callable[[], Any] | None = None,
) -> list[SweepRow]:
    """Launch what fits, then (with ``wait``) poll every ``poll_s`` seconds and launch the queued configs as quota frees.

    ``rows`` (from ``new_rows``) is updated in place and ``on_update()`` runs after every change, so a caller can keep
    a record current even if this function is interrupted. ``launch_one(cfg, instance)`` submits a job and returns its
    name; ``describe(job)`` returns its status. A config that preflight rejects, or that SageMaker refuses with a
    ClientError, gets an error row and the others go on; the slot it would have used is re-planned at once. A failed
    poll keeps the job active and records the error, so one throttled call does not stop the sweep. A config with no
    slot ends ``not launched: <reason>``.
    """
    rows = new_rows(cfgs) if rows is None else rows
    by_name = {row.name: row for row in rows}
    pending = list(cfgs)
    active: dict[str, tuple[str, str]] = {}  # config name -> (job name, quota name)

    def changed() -> None:
        if on_update is not None:
            on_update()

    while True:
        in_use = dict(running)
        for _, key in active.values():
            in_use[key] = in_use.get(key, 0) + 1
        replan = False
        for cfg, instance in plan_sweep(pending, quotas, in_use):
            pending = [other for other in pending if other.name != cfg.name]
            row = by_name[cfg.name]
            try:
                job = launch_one(cfg, instance)
            except PreflightError as exc:
                row.job, row.instance = None, instance
                row.status = "rejected: " + "; ".join(exc.problems)
                echo(f"{cfg.name}: rejected by preflight")
                changed()
                replan = True
                break
            except ClientError as exc:
                row.job, row.instance = None, instance
                row.status = "error: " + _client_error_text(exc)
                echo(f"{cfg.name}: {row.status}")
                changed()
                replan = True
                break
            active[cfg.name] = (job, quota_name_for(instance, "training", cfg.job.spot))
            row.job, row.instance, row.status = job, instance, "submitted"
            echo(f"{cfg.name}: submitted {job} on {instance}")
            changed()
        if replan:
            continue
        if not wait or not active:
            break
        sleep(poll_s)
        for name in list(active):
            job, _ = active[name]
            try:
                status = describe(job)
            except ClientError as exc:
                by_name[name].status = "describe failed: " + _client_error_text(exc)
                echo(f"{name}: {by_name[name].status}")
                changed()
                continue
            by_name[name].status = status
            changed()
            if status in TERMINAL_STATES:
                del active[name]
                echo(f"{name}: {status}")
    for cfg in pending:
        by_name[cfg.name].status = "not launched: " + _not_launched_reason(cfg, quotas)
    changed()
    return rows


def sweep_record(rows: Sequence[SweepRow], *, wait: bool, now: datetime) -> dict[str, Any]:
    """The JSON written to ``data/sweeps/<UTC timestamp>.json``."""
    return {
        "started": now.isoformat(timespec="seconds"),
        "wait": wait,
        "rows": [{"name": r.name, "job": r.job, "instance": r.instance, "status": r.status} for r in rows],
    }


def quota_values(quotas: Any, keys: Sequence[str]) -> dict[str, float]:
    """The Service Quotas value of each name in ``keys``; 0 when the quota is not offered in the region."""
    return {key: _find_quota(quotas, key) or 0.0 for key in keys}


def running_counts(sm: Any) -> dict[str, int]:
    """Training jobs that hold a quota (InProgress or Stopping), counted by the quota they use."""
    counts: dict[str, int] = {}
    for status in QUOTA_HOLDING_STATUSES:
        params: dict[str, Any] = {"StatusEquals": status}
        while True:
            response = sm.list_training_jobs(**params)
            for summary in response.get("TrainingJobSummaries", []):
                job = sm.describe_training_job(TrainingJobName=summary["TrainingJobName"])
                key = quota_name_for(
                    job["ResourceConfig"]["InstanceType"],
                    "training",
                    bool(job.get("EnableManagedSpotTraining")),
                )
                counts[key] = counts.get(key, 0) + 1
            token = response.get("NextToken")
            if not token:
                break
            params = {"StatusEquals": status, "NextToken": token}
    return counts
