"""MLflow tracking: the tracking URI, runs with standard tags, and control of the SageMaker managed server.

``mlflow`` is imported only inside ``start_run`` and only when a URI is set, so code that never tracks does not pay
for the import. Runs go through ``MlflowClient`` rather than the fluent API, so no global tracking URI is changed.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qshield.aws import image as image_mod
from qshield.aws.settings import AwsSettings

TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
JOB_NAME_ENV = "QSHIELD_JOB_NAME"
# Matches MLFLOW_SERVER_NAME in infra/qshield_stack.py.
SERVER_NAME = "qshield-mlflow"


def tracking_uri(s: AwsSettings | None) -> str | None:
    """``MLFLOW_TRACKING_URI`` if set and non-empty, else the managed server ARN, else None."""
    env_uri = os.environ.get(TRACKING_URI_ENV)
    if env_uri:
        return env_uri
    if s is not None and s.mlflow_arn:
        return s.mlflow_arn
    return None


def _git_sha() -> str:
    try:
        return image_mod.git_sha()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@dataclass
class ActiveRun:
    """A started MLflow run. Yielded by ``start_run`` when a URI is set."""

    client: Any
    run_id: str

    def log_metrics(self, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            self.client.log_metric(self.run_id, key, value)

    def log_artifact(self, path: Path) -> None:
        self.client.log_artifact(self.run_id, str(path))


@contextmanager
def start_run(
    experiment: str,
    run_name: str,
    *,
    params: dict[str, Any],
    tags: dict[str, str],
    uri: str | None,
) -> Iterator[ActiveRun | None]:
    """Run a block as one MLflow run in ``experiment``. Yields None and does nothing when ``uri`` is None.

    Every run carries the tags ``git_sha``, ``dataset_version`` (from ``tags``, else "unknown") and ``job_name``
    (from ``QSHIELD_JOB_NAME``, else "local"). The run is marked FAILED if the block raises.
    """
    if uri is None:
        yield None
        return

    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    found = client.get_experiment_by_name(experiment)
    experiment_id = found.experiment_id if found is not None else client.create_experiment(experiment)
    standard = {
        "git_sha": _git_sha(),
        "dataset_version": tags.get("dataset_version", "unknown"),
        "job_name": os.environ.get(JOB_NAME_ENV) or "local",
    }
    run = client.create_run(experiment_id, run_name=run_name, tags={**tags, **standard})
    run_id = run.info.run_id
    try:
        for key, value in params.items():
            client.log_param(run_id, key, value)
        yield ActiveRun(client, run_id)
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id, "FINISHED")


# SageMaker managed tracking server

def start_server(client: Any) -> None:
    client.start_mlflow_tracking_server(TrackingServerName=SERVER_NAME)


def stop_server(client: Any) -> None:
    client.stop_mlflow_tracking_server(TrackingServerName=SERVER_NAME)


def server_status(client: Any) -> tuple[str, str]:
    """``(TrackingServerStatus, IsActive)`` of the managed tracking server."""
    described = client.describe_mlflow_tracking_server(TrackingServerName=SERVER_NAME)
    return described["TrackingServerStatus"], described["IsActive"]


def presigned_ui_url(client: Any) -> str:
    """A presigned URL that opens the MLflow UI. It is a bearer link: print it, never log it."""
    response = client.create_presigned_mlflow_tracking_server_url(TrackingServerName=SERVER_NAME)
    return response["AuthorizedUrl"]
