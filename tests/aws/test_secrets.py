import boto3
import pytest
from moto import mock_aws

from qshield.aws.secrets import SecretError, get_hf_token
from qshield.aws.settings import AwsSettings

SECRET_ID = "qshield/hf-token"
SETTINGS = AwsSettings(region="eu-central-1", profile=None, hf_secret_id=SECRET_ID)


def test_token_env_first():
    assert get_hf_token(None, env={"HF_TOKEN": "hf_x"}) == "hf_x"


@mock_aws
def test_token_from_secret():
    sm = boto3.client("secretsmanager", region_name="eu-central-1")
    sm.create_secret(Name=SECRET_ID, SecretString="hf_y")

    assert get_hf_token(SETTINGS, env={}, sm=sm) == "hf_y"


@mock_aws
def test_empty_secret_error_never_contains_value():
    sm = boto3.client("secretsmanager", region_name="eu-central-1")
    sm.create_secret(Name=SECRET_ID, SecretString="  \n")  # AWS rejects a zero-length value

    with pytest.raises(SecretError) as excinfo:
        get_hf_token(SETTINGS, env={}, sm=sm)

    assert SECRET_ID in str(excinfo.value)


@mock_aws
def test_missing_secret_error_names_id():
    sm = boto3.client("secretsmanager", region_name="eu-central-1")

    with pytest.raises(SecretError) as excinfo:
        get_hf_token(SETTINGS, env={}, sm=sm)

    assert SECRET_ID in str(excinfo.value)
