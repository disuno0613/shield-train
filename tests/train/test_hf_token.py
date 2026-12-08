import os

from qshield import cli
from qshield.aws.secrets import SecretError
from qshield.aws.settings import AwsSettings

SETTINGS = AwsSettings(region="eu-central-1")


def test_train_in_a_job_takes_the_token_from_the_secret(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("QSHIELD_HF_SECRET_ID", "qshield/hf-token")
    monkeypatch.setattr(cli, "get_hf_token", lambda s: "hf_test")
    cli._use_hf_token(SETTINGS)
    assert os.environ.pop("HF_TOKEN") == "hf_test"


def test_unreadable_secret_does_not_stop_training(monkeypatch):
    def fail(s):
        raise SecretError("cannot read secret qshield/hf-token: AccessDeniedException")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("QSHIELD_HF_SECRET_ID", "qshield/hf-token")
    monkeypatch.setattr(cli, "get_hf_token", fail)
    cli._use_hf_token(SETTINGS)
    assert "HF_TOKEN" not in os.environ


def test_local_training_never_calls_secrets_manager(monkeypatch):
    monkeypatch.delenv("QSHIELD_HF_SECRET_ID", raising=False)
    monkeypatch.setattr(cli, "get_hf_token", lambda s: (_ for _ in ()).throw(AssertionError("called")))
    cli._use_hf_token(SETTINGS)
