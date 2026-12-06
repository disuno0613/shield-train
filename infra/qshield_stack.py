"""QShield AWS stack: S3 bucket, ECR repositories, SageMaker role, HF secret, MLflow server and budget.

The stack is environment-agnostic: no account or region lookups. ARNs use ``Aws.ACCOUNT_ID`` and
``Aws.REGION``, so ``cdk synth`` needs no credentials. The region comes only from the CDK context.
"""

from __future__ import annotations

from aws_cdk import (
    Aws,
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    Tags,
    aws_budgets as budgets,
    aws_ecr as ecr,
    aws_iam as iam,
    aws_s3 as s3,
    aws_sagemaker as sagemaker,
    aws_secretsmanager as secretsmanager,
)
from constructs import Construct

HF_SECRET_NAME = "qshield/hf-token"
MLFLOW_VERSION = "3.0"  # newest MLflow listed for SageMaker managed tracking servers (see task-3-report.md)
MLFLOW_SERVER_NAME = "qshield-mlflow"
SAGEMAKER_ROLE_NAME = "QShieldSageMakerRole"
BEDROCK_RESOURCES = [
    # EU Anthropic profiles, kept so the model can be switched back.
    f"arn:aws:bedrock:eu-*:{Aws.ACCOUNT_ID}:inference-profile/eu.anthropic.*",
    "arn:aws:bedrock:eu-*::foundation-model/anthropic.*",
    # Global Amazon Ergo profile. Global cross-region inference needs the profile and the foundation model,
    # including the region-less foundation-model ARN.
    f"arn:aws:bedrock:*:{Aws.ACCOUNT_ID}:inference-profile/global.amazon.ergo-*",
    "arn:aws:bedrock:::foundation-model/amazon.ergo-*",
    "arn:aws:bedrock:*::foundation-model/amazon.ergo-*",
    # Z.ai GLM on-demand in the stack's own region (no cross-region profile).
    f"arn:aws:bedrock:{Aws.REGION}::foundation-model/zai.glm-*",
]


class QShieldStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        budget_usd: int,
        budget_email: str | None,
        mlflow_enabled: bool,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        bucket = self._bucket()
        cpu_repo = self._repository("qshield-cpu")
        gpu_repo = self._repository("qshield-gpu")
        secret = self._hf_secret()
        role = self._sagemaker_role(bucket, [cpu_repo, gpu_repo], secret)

        outputs: dict[str, str] = {
            "BucketName": bucket.bucket_name,
            "RoleArn": role.role_arn,
            "EcrCpuUri": cpu_repo.repository_uri,
            "EcrGpuUri": gpu_repo.repository_uri,
        }

        if mlflow_enabled:
            server_arn = self._mlflow(bucket, role)
            outputs["MlflowArn"] = server_arn

        if budget_email:
            self._budget(budget_usd, budget_email)

        for key, value in outputs.items():
            CfnOutput(self, key, value=value)

        Tags.of(self).add("project", "qshield")

    def _bucket(self) -> s3.Bucket:
        return s3.Bucket(
            self,
            "Bucket",
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(
                    noncurrent_version_expiration=Duration.days(90),
                    enabled=True,
                ),
                s3.LifecycleRule(
                    prefix="cache/",
                    expiration=Duration.days(180),
                    enabled=True,
                ),
                s3.LifecycleRule(
                    abort_incomplete_multipart_upload_after=Duration.days(7),
                    enabled=True,
                ),
            ],
        )

    def _repository(self, name: str) -> ecr.Repository:
        return ecr.Repository(
            self,
            name,
            repository_name=name,
            image_scan_on_push=True,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[ecr.LifecycleRule(max_image_count=30)],
        )

    def _hf_secret(self) -> secretsmanager.CfnSecret:
        # No SecretString or GenerateSecretString: CDK never writes a value. The user sets it.
        secret = secretsmanager.CfnSecret(self, "HfToken", name=HF_SECRET_NAME)
        secret.apply_removal_policy(RemovalPolicy.RETAIN)
        return secret

    def _sagemaker_role(
        self,
        bucket: s3.Bucket,
        repos: list[ecr.Repository],
        secret: secretsmanager.CfnSecret,
    ) -> iam.Role:
        role = iam.Role(
            self,
            "SageMakerRole",
            role_name=SAGEMAKER_ROLE_NAME,
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
        )
        bucket.grant_read_write(role)
        for repo in repos:
            repo.grant_pull(role)
        role.add_to_principal_policy(
            iam.PolicyStatement(
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "logs:DescribeLogStreams",
                ],
                resources=[f"arn:aws:logs:{Aws.REGION}:{Aws.ACCOUNT_ID}:log-group:/aws/sagemaker/*"],
            )
        )
        role.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],
                conditions={"StringLike": {"cloudwatch:namespace": "/aws/sagemaker/*"}},
            )
        )
        # P2-R9: the role keeps read/write on the bucket; datasets are immutable, so deletes are denied.
        role.add_to_principal_policy(
            iam.PolicyStatement(
                effect=iam.Effect.DENY,
                actions=["s3:DeleteObject*"],
                resources=[bucket.arn_for_objects("datasets/*")],
            )
        )
        role.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["secretsmanager:GetSecretValue"],
                resources=[secret.ref],
            )
        )
        role.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                resources=BEDROCK_RESOURCES,
            )
        )
        return role

    def _mlflow(self, bucket: s3.Bucket, sagemaker_role: iam.Role) -> str:
        """Tracking server with its own role, plus MLflow API access for the SageMaker role."""
        mlflow_role = iam.Role(
            self,
            "MlflowRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
        )
        bucket.grant_read_write(mlflow_role, "mlflow/*")
        server = sagemaker.CfnMlflowTrackingServer(
            self,
            "MlflowServer",
            tracking_server_name=MLFLOW_SERVER_NAME,
            artifact_store_uri=bucket.s3_url_for_object("mlflow/"),
            role_arn=mlflow_role.role_arn,
            tracking_server_size="Small",
            mlflow_version=MLFLOW_VERSION,
        )
        sagemaker_role.add_to_principal_policy(
            iam.PolicyStatement(actions=["sagemaker-mlflow:*"], resources=[server.attr_tracking_server_arn])
        )
        # tracking.unready_status describes the server before logging (a job must not fail silently on AccessDenied).
        sagemaker_role.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["sagemaker:DescribeMlflowTrackingServer"],
                resources=[server.attr_tracking_server_arn],
            )
        )
        return server.attr_tracking_server_arn

    def _budget(self, budget_usd: int, email: str) -> None:
        def threshold(kind: str, pct: int) -> budgets.CfnBudget.NotificationWithSubscribersProperty:
            return budgets.CfnBudget.NotificationWithSubscribersProperty(
                notification=budgets.CfnBudget.NotificationProperty(
                    comparison_operator="GREATER_THAN",
                    notification_type=kind,
                    threshold=pct,
                    threshold_type="PERCENTAGE",
                ),
                subscribers=[
                    budgets.CfnBudget.SubscriberProperty(subscription_type="EMAIL", address=email)
                ],
            )

        budgets.CfnBudget(
            self,
            "MonthlyBudget",
            budget=budgets.CfnBudget.BudgetDataProperty(
                budget_type="COST",
                time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(amount=budget_usd, unit="USD"),
            ),
            notifications_with_subscribers=[
                threshold("ACTUAL", 80),
                threshold("FORECASTED", 100),
            ],
        )
