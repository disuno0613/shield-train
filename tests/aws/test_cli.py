import os

import pytest
from botocore.exceptions import NoCredentialsError
from typer.testing import CliRunner

from qshield import cli
from qshield.aws.secrets import SecretError

runner = CliRunner()


@pytest.fixture
def no_repo_dotenv(monkeypatch):
    """The fetch command loads the repo .env; tests must never read it."""
    monkeypatch.setattr(cli, "_load_dotenv", lambda path: None)


def test_dotenv_loader_sets_unset_values_and_prints_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.os, "environ", dict(os.environ))
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nHF_TOKEN="hf_from_file"\nexport OTHER=plain\n', encoding="utf-8")

    cli._load_dotenv(env_file)

    assert os.environ["HF_TOKEN"] == "hf_from_file"
    assert os.environ["OTHER"] == "plain"
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.fixture
def clean_environ(monkeypatch):
    """Give the test its own copy of os.environ, so loader writes do not leak between tests."""
    monkeypatch.setattr(cli.os, "environ", dict(os.environ))


def test_dotenv_strips_utf8_bom(tmp_path, clean_environ):
    env_file = tmp_path / ".env"
    env_file.write_bytes("﻿HF_TOKEN=hf_bom\n".encode("utf-8"))

    cli._load_dotenv(env_file)

    assert os.environ["HF_TOKEN"] == "hf_bom"


def test_dotenv_strips_inline_comment_from_unquoted_value(tmp_path, clean_environ):
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=hf_abc # note\nQUOTED=\"a # b\"\n", encoding="utf-8")

    cli._load_dotenv(env_file)

    assert os.environ["HF_TOKEN"] == "hf_abc"
    assert os.environ["QUOTED"] == "a # b"


def test_dotenv_does_not_override_preset_env(tmp_path, clean_environ):
    os.environ["HF_TOKEN"] = "hf_preset"
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=hf_from_file\n", encoding="utf-8")

    cli._load_dotenv(env_file)

    assert os.environ["HF_TOKEN"] == "hf_preset"


def test_sync_outputs_botocore_error_is_one_line(monkeypatch, no_repo_dotenv):
    def fake_sync(*args, **kwargs):
        raise NoCredentialsError()

    monkeypatch.setattr(cli, "sync_outputs", fake_sync)

    result = runner.invoke(cli.app, ["aws", "sync-outputs"])

    assert result.exit_code == 1
    assert result.output.startswith("error: ")
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1


def test_fetch_resolves_token_only_for_gated_source(tmp_path, monkeypatch, no_repo_dotenv):
    calls = []

    def fake_fetch(source, raw_root, token):
        calls.append((source, token))
        return tmp_path / source

    def fake_token(settings):
        raise AssertionError("token must not be resolved for a non-gated source")

    monkeypatch.setattr(cli.fetch_data, "fetch", fake_fetch)
    monkeypatch.setattr(cli, "get_hf_token", fake_token)

    result = runner.invoke(cli.app, ["fetch", "conll2003", "--raw-root", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert calls == [("conll2003", None)]


def test_fetch_gated_source_reports_secret_error_without_traceback(tmp_path, monkeypatch, no_repo_dotenv):
    def fake_token(settings):
        raise SecretError("cannot read secret qshield/hf-token: ResourceNotFoundException")

    monkeypatch.setattr(cli, "get_hf_token", fake_token)

    result = runner.invoke(cli.app, ["fetch", "kaznerd", "--raw-root", str(tmp_path)])

    assert result.exit_code == 1
    assert "qshield/hf-token" in result.output
    assert "Traceback" not in result.output


def test_fetch_inside_job_reads_token_from_secrets_manager(tmp_path, monkeypatch, no_repo_dotenv):
    """Inside a SageMaker job only QSHIELD_* and AWS_REGION are set. The token comes from Secrets Manager.

    The secret lives in moto, so nothing reaches AWS. HF_TOKEN is absent (conftest) and must stay absent.
    """
    import boto3
    from moto import mock_aws

    secret_id = "qshield/test-hf-token"
    monkeypatch.setenv("QSHIELD_BUCKET", "qs-test-bucket")
    monkeypatch.setenv("QSHIELD_HF_SECRET_ID", secret_id)
    monkeypatch.setenv("AWS_REGION", "eu-central-1")
    seen = []

    def fake_fetch(source, raw_root, token):
        seen.append((source, token, "HF_TOKEN" in os.environ))
        return tmp_path / source

    monkeypatch.setattr(cli.fetch_data, "fetch", fake_fetch)
    with mock_aws():
        sm = boto3.client("secretsmanager", region_name="eu-central-1")
        sm.create_secret(Name=secret_id, SecretString="hf_jobtoken0123456")
        result = runner.invoke(cli.app, ["fetch", "kaznerd", "--raw-root", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert seen == [("kaznerd", "hf_jobtoken0123456", False)]
    assert "hf_jobtoken0123456" not in result.output


def test_raw_push_force_flag_is_passed_through(monkeypatch, tmp_path):
    seen = []

    def fake_push(local, settings, force=False):
        seen.append(force)
        from qshield.aws.storage import SyncReport

        return SyncReport()

    monkeypatch.setattr(cli, "push_raw", fake_push)
    monkeypatch.setattr(cli.AwsSettings, "load", classmethod(lambda cls, *a, **k: object()))

    assert runner.invoke(cli.app, ["raw", "push"]).exit_code == 0
    assert runner.invoke(cli.app, ["raw", "push", "--force"]).exit_code == 0
    assert seen == [False, True]


def test_raw_push_refusal_is_one_error_line(monkeypatch):
    from qshield.aws.storage import RawPushError

    def fake_push(local, settings, force=False):
        raise RawPushError("1 file listed in the remote manifest is missing locally")

    monkeypatch.setattr(cli, "push_raw", fake_push)
    monkeypatch.setattr(cli.AwsSettings, "load", classmethod(lambda cls, *a, **k: object()))

    result = runner.invoke(cli.app, ["raw", "push"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1
