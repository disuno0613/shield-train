"""Repo-wide pytest options. Docker-marked tests need a running daemon, so they only run on request."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-docker",
        action="store_true",
        default=False,
        help="run tests marked docker",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-docker"):
        return
    skip = pytest.mark.skip(reason="needs --run-docker")
    for item in items:
        if "docker" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolate_cli_tracking(monkeypatch):
    """No test reaches a managed MLflow server. CLI tests never read the env URI or configs/aws.local.yaml."""
    from qshield import cli

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(cli, "_optional_settings", lambda: None)
