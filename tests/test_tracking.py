"""MLflow tracking helpers, the logged dataset build and the SageMaker tracking-server commands.

Runs use a local file store (``file:{tmp_path}``). The SageMaker client is stubbed with botocore's Stubber.
"""

import json
import logging
import os
import re
from pathlib import Path

import boto3
import pytest
from botocore.stub import Stubber
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from qshield import cli, tracking
from qshield.aws.settings import AwsSettings
from qshield.data.build import build_dataset, load_build_config

pytestmark = pytest.mark.mlflow

SMOKE = "configs/dataset/smoke.yaml"
ARN = "arn:aws:sagemaker:eu-central-1:123456789012:mlflow-tracking-server/qshield-mlflow"
SERVER = "qshield-mlflow"
# Captured at import, before the autouse fixture in tests/conftest.py replaces cli._optional_settings.
REAL_OPTIONAL_SETTINGS = cli._optional_settings


class FakeLLM:
    """Echoes the values the prompt asks for, so every value occurs verbatim in the reply."""

    def complete(self, system: str, user: str) -> str:
        values = json.loads(re.search(r"character for character: (\[.*\])", user).group(1))
        return json.dumps({"text": "Сообщение: " + " ; ".join(values)}, ensure_ascii=False)


@pytest.fixture(autouse=True)
def clean_tracking_env(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("QSHIELD_JOB_NAME", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")


def _sagemaker():
    client = boto3.Session(region_name="eu-central-1").client("sagemaker")
    return client, Stubber(client)


def test_tracking_uri_prefers_env_then_arn_then_none(monkeypatch):
    settings = AwsSettings(region="eu-central-1", mlflow_arn=ARN)
    assert tracking.tracking_uri(None) is None
    assert tracking.tracking_uri(AwsSettings(region="eu-central-1")) is None
    assert tracking.tracking_uri(settings) == ARN
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:/somewhere")
    assert tracking.tracking_uri(settings) == "file:/somewhere"
    assert tracking.tracking_uri(None) == "file:/somewhere"


def _job_env(monkeypatch, tmp_path):
    """Environment of a SageMaker job: the baked-in config only, no aws.local.yaml, the env names the ARN."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "aws.yaml").write_text("region: eu-central-1\nprofile: qshield\n", encoding="utf-8")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("QSHIELD_BUCKET", "qs-bucket")
    monkeypatch.setenv("QSHIELD_MLFLOW_ARN", ARN)
    monkeypatch.setenv("AWS_REGION", "eu-central-1")


def test_job_env_resolves_mlflow_arn_through_optional_settings(tmp_path, monkeypatch):
    _job_env(monkeypatch, tmp_path)
    settings = REAL_OPTIONAL_SETTINGS()
    assert settings is not None
    assert settings.profile is None
    assert tracking.tracking_uri(settings) == ARN


def test_build_cli_in_job_env_passes_arn_settings(tmp_path, monkeypatch):
    smoke = Path(SMOKE).resolve()  # before _job_env changes the working directory
    _job_env(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_optional_settings", REAL_OPTIONAL_SETTINGS)
    captured = {}

    def fake_build(cfg, llm_client=None, **kwargs):
        captured.update(kwargs)
        return tmp_path / "out"

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    r = CliRunner().invoke(cli.app, ["build-dataset", str(smoke)])

    assert r.exit_code == 0, r.output
    assert tracking.tracking_uri(captured["settings"]) == ARN


def test_start_run_noop_without_uri():
    with tracking.start_run("qshield-datasets", "run", params={"seed": 1}, tags={}, uri=None) as run:
        assert run is None


def test_run_tags_include_git_sha(tmp_path, monkeypatch):
    from qshield.aws import image

    monkeypatch.setenv("QSHIELD_JOB_NAME", "job-42")
    uri = f"file:{tmp_path}"
    with tracking.start_run("qshield-datasets", "run", params={}, tags={"dataset_version": "v9"}, uri=uri) as run:
        run_id = run.run_id

    tags = MlflowClient(tracking_uri=uri).get_run(run_id).data.tags
    assert tags["git_sha"] == image.git_sha()
    assert tags["job_name"] == "job-42"
    assert tags["dataset_version"] == "v9"


def test_build_logs_run(tmp_path, monkeypatch):
    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    cfg = load_build_config(SMOKE, out_root=tmp_path / "data")

    out = build_dataset(cfg, llm_client=FakeLLM())

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("qshield-datasets")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert "stats.json" in {a.path for a in client.list_artifacts(run.info.run_id)}
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert run.data.metrics["train_examples"] == stats["splits"]["train"]["examples"]
    assert run.data.metrics["dev_examples"] == stats["splits"]["dev"]["examples"]
    assert run.data.params["seed"] == str(cfg.seed)
    assert run.data.params["version"] == cfg.version
    assert run.data.tags["dataset_version"] == cfg.version


def test_build_survives_mlflow_failure(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")

    def unreachable(*args, **kwargs):
        raise ConnectionError("tracking server unreachable")

    monkeypatch.setattr(tracking, "start_run", unreachable)
    cfg = load_build_config(SMOKE, out_root=tmp_path / "data")

    with caplog.at_level(logging.WARNING, logger="qshield.data.build"):
        out = build_dataset(cfg, llm_client=FakeLLM())

    assert (out / "train.jsonl").is_file()
    assert (out / "stats.json").is_file()
    assert any(r.levelno == logging.WARNING and "MLflow" in r.getMessage() for r in caplog.records)


def test_stop_calls_api():
    client, stub = _sagemaker()
    stub.add_response(
        "stop_mlflow_tracking_server", {"TrackingServerArn": ARN}, {"TrackingServerName": SERVER}
    )
    with stub:
        tracking.stop_server(client)
    stub.assert_no_pending_responses()


def test_start_status_and_ui_call_api():
    client, stub = _sagemaker()
    stub.add_response("start_mlflow_tracking_server", {"TrackingServerArn": ARN}, {"TrackingServerName": SERVER})
    stub.add_response(
        "describe_mlflow_tracking_server",
        {"TrackingServerArn": ARN, "TrackingServerName": SERVER, "TrackingServerStatus": "Started", "IsActive": "Active"},
        {"TrackingServerName": SERVER},
    )
    stub.add_response(
        "create_presigned_mlflow_tracking_server_url",
        {"AuthorizedUrl": "https://example.invalid/presigned"},
        {"TrackingServerName": SERVER},
    )
    with stub:
        tracking.start_server(client)
        assert tracking.server_status(client) == ("Started", "Active")
        assert tracking.presigned_ui_url(client) == "https://example.invalid/presigned"
    stub.assert_no_pending_responses()


def test_cli_mlflow_status_prints_state(monkeypatch):
    client, stub = _sagemaker()
    stub.add_response(
        "describe_mlflow_tracking_server",
        {"TrackingServerArn": ARN, "TrackingServerName": SERVER, "TrackingServerStatus": "Stopped", "IsActive": "Inactive"},
        {"TrackingServerName": SERVER},
    )
    monkeypatch.setattr(cli, "_sagemaker_client", lambda: client)
    with stub:
        result = CliRunner().invoke(cli.app, ["mlflow", "status"])
    assert result.exit_code == 0
    assert "Stopped" in result.output
    assert "Inactive" in result.output


def test_start_run_bounds_mlflow_http_env(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_TIMEOUT", raising=False)
    uri = f"file:{tmp_path}"
    with tracking.start_run("qshield-datasets", "run", params={}, tags={}, uri=uri) as run:
        assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "0"
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "10"
        run_id = run.run_id
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ
    assert "MLFLOW_HTTP_REQUEST_TIMEOUT" not in os.environ
    assert MlflowClient(tracking_uri=uri).get_run(run_id) is not None


def test_user_mlflow_http_env_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")
    with tracking.start_run("qshield-datasets", "run", params={}, tags={}, uri=f"file:{tmp_path}"):
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "30"
    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "30"


def test_unready_status_is_none_only_when_started(monkeypatch):
    client, stub = _sagemaker()
    stub.add_response(
        "describe_mlflow_tracking_server",
        {"TrackingServerArn": ARN, "TrackingServerName": SERVER, "TrackingServerStatus": "Started", "IsActive": "Active"},
        {"TrackingServerName": SERVER},
    )
    monkeypatch.setattr(tracking, "sagemaker_client", lambda region, session=None: client)
    with stub:
        assert tracking.unready_status(ARN, None) is None
    stub.assert_no_pending_responses()


def test_unready_status_ignores_plain_file_uri():
    assert tracking.unready_status("file:/tmp/mlruns", None) is None


def test_stopped_server_skips_build_logging_without_mlflow_calls(tmp_path, monkeypatch, caplog):
    client, stub = _sagemaker()
    stub.add_response(
        "describe_mlflow_tracking_server",
        {"TrackingServerArn": ARN, "TrackingServerName": SERVER, "TrackingServerStatus": "Stopped", "IsActive": "Inactive"},
        {"TrackingServerName": SERVER},
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", ARN)
    monkeypatch.setattr(tracking, "sagemaker_client", lambda region, session=None: client)

    def no_mlflow(*args, **kwargs):
        raise AssertionError("no MLflow call may be made while the server is stopped")

    monkeypatch.setattr(tracking, "start_run", no_mlflow)
    cfg = load_build_config(SMOKE, out_root=tmp_path / "data")

    with caplog.at_level(logging.WARNING, logger="qshield.data.build"), stub:
        out = build_dataset(cfg, llm_client=FakeLLM())

    stub.assert_no_pending_responses()
    assert (out / "stats.json").is_file()
    assert any("Stopped" in r.getMessage() and "skipping" in r.getMessage() for r in caplog.records)
