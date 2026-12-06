"""Synthesis tests for the QShield CDK stack. They only synthesise: no AWS calls."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("aws_cdk")

import aws_cdk as cdk  # noqa: E402
from aws_cdk import assertions  # noqa: E402
from aws_cdk.assertions import Match  # noqa: E402

INFRA_DIR = Path(__file__).resolve().parents[2] / "infra"
sys.path.insert(0, str(INFRA_DIR))

from qshield_stack import QShieldStack  # noqa: E402

PLACEHOLDER_EMAIL = "ops@example.com"


def _template(**overrides) -> assertions.Template:
    kwargs = {"budget_usd": 300, "budget_email": PLACEHOLDER_EMAIL, "mlflow_enabled": True}
    kwargs.update(overrides)
    app = cdk.App()
    stack = QShieldStack(app, "QShieldStack", **kwargs)
    return assertions.Template.from_stack(stack)


@pytest.fixture(scope="module")
def t() -> assertions.Template:
    return _template()


def _statements(template: assertions.Template) -> list[dict]:
    out: list[dict] = []
    for res in template.find_resources("AWS::IAM::Policy").values():
        out.extend(res["Properties"]["PolicyDocument"]["Statement"])
    return out


def _actions(statement: dict) -> set[str]:
    actions = statement["Action"]
    return {actions} if isinstance(actions, str) else set(actions)


def test_bucket_secure(t):
    t.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "VersioningConfiguration": {"Status": "Enabled"},
            "PublicAccessBlockConfiguration": Match.object_like(
                {"BlockPublicAcls": True, "RestrictPublicBuckets": True}
            ),
            "BucketEncryption": Match.object_like({}),
        },
    )
    buckets = t.find_resources("AWS::S3::Bucket")
    assert len(buckets) == 1
    (bucket,) = buckets.values()
    assert bucket["DeletionPolicy"] == "Retain"
    assert bucket["UpdateReplacePolicy"] == "Retain"


def test_bucket_encrypted_with_sse_s3(t):
    (bucket,) = t.find_resources("AWS::S3::Bucket").values()
    rules = bucket["Properties"]["BucketEncryption"]["ServerSideEncryptionConfiguration"]
    assert rules[0]["ServerSideEncryptionByDefault"]["SSEAlgorithm"] == "AES256"


def test_bucket_lifecycle(t):
    t.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "LifecycleConfiguration": {
                "Rules": Match.array_with(
                    [
                        Match.object_like(
                            {"NoncurrentVersionExpiration": {"NoncurrentDays": 90}, "Status": "Enabled"}
                        ),
                        Match.object_like(
                            {"Prefix": "cache/", "ExpirationInDays": 180, "Status": "Enabled"}
                        ),
                    ]
                )
            }
        },
    )


def test_bucket_policy_denies_insecure_transport(t):
    policies = t.find_resources("AWS::S3::BucketPolicy")
    assert len(policies) == 1
    (policy,) = policies.values()
    statements = policy["Properties"]["PolicyDocument"]["Statement"]
    deny_insecure = [
        s
        for s in statements
        if s["Effect"] == "Deny"
        and s["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}
    ]
    assert deny_insecure, "bucket policy must deny requests without TLS"


def test_ecr_repositories(t):
    repos = t.find_resources("AWS::ECR::Repository")
    names = sorted(r["Properties"]["RepositoryName"] for r in repos.values())
    assert names == ["qshield-cpu", "qshield-gpu"]
    for repo in repos.values():
        props = repo["Properties"]
        assert props["ImageScanningConfiguration"] == {"ScanOnPush": True}
        policy = props["LifecyclePolicy"]["LifecyclePolicyText"]
        assert '"countNumber":30' in policy.replace(" ", "")
        assert repo["DeletionPolicy"] == "Retain"


def test_secret_has_no_value(t):
    secrets = t.find_resources("AWS::SecretsManager::Secret")
    assert len(secrets) == 1
    (secret,) = secrets.values()
    assert secret["Properties"]["Name"] == "qshield/hf-token"
    assert "SecretString" not in secret["Properties"]
    assert "GenerateSecretString" not in secret["Properties"]


def test_role_trusted_by_sagemaker(t):
    t.has_resource_properties(
        "AWS::IAM::Role",
        {
            "RoleName": "QShieldSageMakerRole",
            "AssumeRolePolicyDocument": Match.object_like(
                {
                    "Statement": Match.array_with(
                        [
                            Match.object_like(
                                {
                                    "Action": "sts:AssumeRole",
                                    "Principal": {"Service": "sagemaker.amazonaws.com"},
                                }
                            )
                        ]
                    )
                }
            ),
        },
    )


def test_role_bedrock_scoped_to_eu_anthropic(t):
    bedrock = [s for s in _statements(t) if _actions(s) & {"bedrock:InvokeModel"}]
    assert bedrock, "role needs bedrock:InvokeModel"
    actions = set().union(*(_actions(s) for s in bedrock))
    assert actions == {"bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"}
    resources = str([s["Resource"] for s in bedrock])
    assert "inference-profile/eu.anthropic.*" in resources
    assert "foundation-model/anthropic.*" in resources
    assert "arn:aws:bedrock:eu-*:" in resources
    assert "'*'" not in resources


def test_role_bedrock_allows_global_ergo_profile(t):
    bedrock = [s for s in _statements(t) if _actions(s) & {"bedrock:InvokeModel"}]
    actions = set().union(*(_actions(s) for s in bedrock))
    assert actions == {"bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"}
    resources = str([s["Resource"] for s in bedrock])
    # Global cross-region inference needs the profile and the foundation model, including the region-less ARN.
    assert "inference-profile/global.amazon.ergo-*" in resources
    assert "arn:aws:bedrock:*:" in resources
    assert "arn:aws:bedrock:::foundation-model/amazon.ergo-*" in resources
    assert "arn:aws:bedrock:*::foundation-model/amazon.ergo-*" in resources
    assert "::foundation-model/zai.glm-*" in resources
    assert "'*'" not in resources


def test_role_secret_access_limited_to_hf_secret(t):
    secret_ids = list(t.find_resources("AWS::SecretsManager::Secret").keys())
    assert len(secret_ids) == 1
    gets = [s for s in _statements(t) if "secretsmanager:GetSecretValue" in _actions(s)]
    assert gets
    for statement in gets:
        assert statement["Resource"] == {"Ref": secret_ids[0]}


def test_role_logs_scoped_to_sagemaker_log_groups(t):
    logs = [s for s in _statements(t) if any(a.startswith("logs:") for a in _actions(s))]
    assert logs
    assert "log-group:/aws/sagemaker/*" in str([s["Resource"] for s in logs])


def test_role_ecr_pull_on_both_repositories(t):
    repo_ids = list(t.find_resources("AWS::ECR::Repository").keys())
    pulls = [s for s in _statements(t) if "ecr:BatchGetImage" in _actions(s)]
    assert pulls
    refs = str([s["Resource"] for s in pulls])
    for repo_id in repo_ids:
        assert repo_id in refs


def test_role_mlflow_tracking_server_access(t):
    mlflow = [s for s in _statements(t) if any(a.startswith("sagemaker-mlflow:") for a in _actions(s))]
    assert len(mlflow) == 1
    assert _actions(mlflow[0]) == {"sagemaker-mlflow:*"}
    (server_id,) = t.find_resources("AWS::SageMaker::MlflowTrackingServer").keys()
    resource = mlflow[0]["Resource"]
    resources = [resource] if isinstance(resource, dict) else resource
    assert {"Fn::GetAtt": [server_id, "TrackingServerArn"]} in resources


def test_role_describes_mlflow_tracking_server(t):
    describe = [s for s in _statements(t) if "sagemaker:DescribeMlflowTrackingServer" in _actions(s)]
    assert len(describe) == 1
    assert describe[0]["Effect"] == "Allow"
    (server_id,) = t.find_resources("AWS::SageMaker::MlflowTrackingServer").keys()
    resource = describe[0]["Resource"]
    resources = [resource] if isinstance(resource, dict) else resource
    assert resources == [{"Fn::GetAtt": [server_id, "TrackingServerArn"]}]


def test_outputs_named(t):
    assert {"BucketName", "RoleArn", "EcrCpuUri", "EcrGpuUri", "MlflowArn"} <= set(t.find_outputs("*"))


def test_budget_created_with_email(t):
    t.resource_count_is("AWS::Budgets::Budget", 1)
    t.has_resource_properties(
        "AWS::Budgets::Budget",
        {
            "Budget": Match.object_like(
                {
                    "BudgetType": "COST",
                    "TimeUnit": "MONTHLY",
                    "BudgetLimit": {"Amount": 300, "Unit": "USD"},
                }
            ),
            "NotificationsWithSubscribers": Match.array_with(
                [
                    Match.object_like(
                        {
                            "Notification": Match.object_like(
                                {
                                    "NotificationType": "ACTUAL",
                                    "ThresholdType": "PERCENTAGE",
                                    "Threshold": 80,
                                }
                            ),
                            "Subscribers": [
                                Match.object_like({"SubscriptionType": "EMAIL", "Address": PLACEHOLDER_EMAIL})
                            ],
                        }
                    ),
                    Match.object_like(
                        {
                            "Notification": Match.object_like(
                                {
                                    "NotificationType": "FORECASTED",
                                    "ThresholdType": "PERCENTAGE",
                                    "Threshold": 100,
                                }
                            ),
                        }
                    ),
                ]
            ),
        },
    )


def test_no_budget_without_email():
    t = _template(budget_email=None)
    t.resource_count_is("AWS::Budgets::Budget", 0)


def test_mlflow_server_configured(t):
    t.resource_count_is("AWS::SageMaker::MlflowTrackingServer", 1)
    t.has_resource_properties(
        "AWS::SageMaker::MlflowTrackingServer",
        {"TrackingServerSize": "Small", "MlflowVersion": "3.0"},
    )
    servers = t.find_resources("AWS::SageMaker::MlflowTrackingServer")
    (server,) = servers.values()
    artifact = server["Properties"]["ArtifactStoreUri"]
    assert "/mlflow/" in str(artifact)


def test_mlflow_disabled():
    t = _template(mlflow_enabled=False)
    t.resource_count_is("AWS::SageMaker::MlflowTrackingServer", 0)
    assert "MlflowArn" not in t.find_outputs("*")


def _policy_statements_for_role(template, role_prefix: str) -> list[dict]:
    """Statements of every AWS::IAM::Policy attached to the role whose logical id starts with role_prefix."""
    (role_id,) = [k for k in template.find_resources("AWS::IAM::Role") if k.startswith(role_prefix)]
    out: list[dict] = []
    for res in template.find_resources("AWS::IAM::Policy").values():
        if {"Ref": role_id} in res["Properties"]["Roles"]:
            out.extend(res["Properties"]["PolicyDocument"]["Statement"])
    return out


def test_sagemaker_role_puts_metrics_only_in_sagemaker_namespace(t):
    metrics = [s for s in _statements(t) if "cloudwatch:PutMetricData" in _actions(s)]
    assert len(metrics) == 1
    assert metrics[0]["Resource"] == "*"
    assert metrics[0]["Condition"] == {"StringLike": {"cloudwatch:namespace": "/aws/sagemaker/*"}}


def test_sagemaker_role_denies_dataset_deletes_but_keeps_overwrites(t):
    denies = [
        s for s in _statements(t) if s["Effect"] == "Deny" and _actions(s) == {"s3:DeleteObject*"}
    ]
    assert len(denies) == 1
    assert "datasets/*" in str(denies[0]["Resource"])
    # Overwrites stay allowed: the read/write grant is still in place and no Deny covers PutObject.
    assert not any("s3:PutObject" in _actions(s) for s in _statements(t) if s["Effect"] == "Deny")
    assert any("s3:PutObject" in _actions(s) for s in _statements(t) if s["Effect"] == "Allow")


def test_bucket_aborts_incomplete_multipart_uploads_after_7_days(t):
    t.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "LifecycleConfiguration": {
                "Rules": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7},
                                "Status": "Enabled",
                            }
                        )
                    ]
                )
            }
        },
    )


def test_mlflow_role_s3_limited_to_mlflow_prefix(t):
    statements = _policy_statements_for_role(t, "MlflowRole")
    s3_statements = [s for s in statements if any(a.startswith("s3:") for a in _actions(s))]
    assert s3_statements, "mlflow role needs S3 access for the artifact store"
    object_resources = []
    for statement in s3_statements:
        resources = statement["Resource"]
        for res in [resources] if isinstance(resources, dict) else resources:
            if isinstance(res, dict) and "Fn::Join" in res:
                object_resources.append(res["Fn::Join"][1][-1])
    assert object_resources, "expected object-level resources"
    assert set(object_resources) == {"/mlflow/*"}


def test_everything_tagged(t):
    taggable = [
        "AWS::S3::Bucket",
        "AWS::ECR::Repository",
        "AWS::SecretsManager::Secret",
        "AWS::IAM::Role",
        "AWS::SageMaker::MlflowTrackingServer",
    ]
    for resource_type in taggable:
        resources = t.find_resources(resource_type)
        assert resources, resource_type
        for resource in resources.values():
            tags = resource["Properties"].get("Tags", [])
            assert {"Key": "project", "Value": "qshield"} in tags, resource_type
