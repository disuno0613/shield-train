"""CDK entry point. Context keys (defaults in cdk.json): region, budget_usd, mlflow_enabled, budget_email."""

import aws_cdk as cdk

from qshield_stack import QShieldStack


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


app = cdk.App()
region = app.node.try_get_context("region")
if not region:
    raise SystemExit("CDK context 'region' is required (see cdk.json)")

budget_usd = app.node.try_get_context("budget_usd")
mlflow_enabled = app.node.try_get_context("mlflow_enabled")

QShieldStack(
    app,
    "QShieldStack",
    # Region only: no account, so the stack never looks up anything and synth needs no credentials.
    env=cdk.Environment(region=str(region)),
    budget_usd=int(300 if budget_usd is None else budget_usd),
    budget_email=app.node.try_get_context("budget_email") or None,
    mlflow_enabled=_as_bool(True if mlflow_enabled is None else mlflow_enabled),
)
app.synth()
