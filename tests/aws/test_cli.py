import os

import pytest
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
