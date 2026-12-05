"""Hugging Face token resolution: ``HF_TOKEN`` from the environment, else the Secrets Manager secret.

Error messages name the secret id, never the value.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from botocore.exceptions import ClientError

from qshield.aws.settings import AwsSettings


class SecretError(RuntimeError):
    """Raised when the Hugging Face token cannot be resolved."""


def get_hf_token(
    settings: AwsSettings | None,
    *,
    env: Mapping[str, str] = os.environ,
    sm: Any = None,
) -> str:
    token = env.get("HF_TOKEN")
    if token:
        return token

    if settings is None:
        settings = AwsSettings.load(require_outputs=False)
    if sm is None:
        sm = settings.session().client("secretsmanager")
    secret_id = settings.hf_secret_id
    try:
        response = sm.get_secret_value(SecretId=secret_id)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "unknown")
        raise SecretError(f"cannot read secret {secret_id}: {code}") from None
    value = (response.get("SecretString") or "").strip()
    if not value:
        raise SecretError(f"secret {secret_id} is empty: put the HF token value in it")
    return value
