import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError
from moto import mock_aws

from qshield.aws.secrets import SecretError, get_hf_token
from qshield.aws.settings import AwsSettings

SECRET_ID = "qshield/hf-token"
SETTINGS = AwsSettings(region="eu-central-1", profile=None, hf_secret_id=SECRET_ID)


class FakeSecrets:
    """Stands in for the Secrets Manager client. ``value`` is what the fake returns."""

    def __init__(self, value):
        self.value = value

    def get_secret_value(self, SecretId):
        assert SecretId == SECRET_ID
        return {"SecretString": self.value}


class RaisingSecrets:
    """Reads the stored value, then fails with a ClientError whose message contains that value."""

    def __init__(self, stored):
        self.stored = stored

    def get_secret_value(self, SecretId):
        _ = self.stored  # read, as a real call would
        raise ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": f"denied for {self.stored}"}},
            "GetSecretValue",
        )


class NoCredentialsSecrets:
    def get_secret_value(self, SecretId):
        raise NoCredentialsError()


def test_token_env_first():
    assert get_hf_token(None, env={"HF_TOKEN": "hf_x"}) == "hf_x"


@mock_aws
def test_token_from_secret():
    sm = boto3.client("secretsmanager", region_name="eu-central-1")
    sm.create_secret(Name=SECRET_ID, SecretString="hf_y")

    assert get_hf_token(SETTINGS, env={}, sm=sm) == "hf_y"


def test_empty_secret_error_never_contains_value():
    with pytest.raises(SecretError) as excinfo:
        get_hf_token(SETTINGS, env={}, sm=FakeSecrets(""))

    assert SECRET_ID in str(excinfo.value)
    assert "hf_" not in str(excinfo.value)


def test_client_error_after_reading_secret_never_leaks_value():
    with pytest.raises(SecretError) as excinfo:
        get_hf_token(SETTINGS, env={}, sm=RaisingSecrets("hf_SECRETVALUE123"))

    assert SECRET_ID in str(excinfo.value)
    assert "hf_" not in str(excinfo.value)


def test_botocore_error_becomes_secret_error():
    with pytest.raises(SecretError) as excinfo:
        get_hf_token(SETTINGS, env={}, sm=NoCredentialsSecrets())

    assert SECRET_ID in str(excinfo.value)
    assert "NoCredentialsError" in str(excinfo.value)


def test_missing_profile_becomes_secret_error(tmp_path):
    # The isolated test config has no [profile qshield], so creating the session fails inside get_hf_token.
    settings = AwsSettings(region="eu-central-1", profile="qshield", hf_secret_id=SECRET_ID)

    with pytest.raises(SecretError) as excinfo:
        get_hf_token(settings, env={})

    assert SECRET_ID in str(excinfo.value)
    assert "qshield" in str(excinfo.value)


@mock_aws
def test_missing_secret_error_names_id():
    sm = boto3.client("secretsmanager", region_name="eu-central-1")

    with pytest.raises(SecretError) as excinfo:
        get_hf_token(SETTINGS, env={}, sm=sm)

    assert SECRET_ID in str(excinfo.value)
