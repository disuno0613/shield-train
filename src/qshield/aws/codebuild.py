"""Build a job image inside AWS CodeBuild and push it to ECR, so no image is uploaded from this machine.

The source sent to S3 is the Docker build context: files git tracks or would track, minus ``.dockerignore``. The IAM
role and the CodeBuild project (one per image kind) are created on first use and refreshed on every build.
"""

from __future__ import annotations

import json
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from qshield.aws import image
from qshield.aws.settings import AwsSettings, SettingsError

BUILD_IMAGE = "aws/codebuild/standard:7.0"
# The GPU image needs about 25 GB of disk to build; LARGE has 128 GB.
COMPUTE_TYPE = "BUILD_GENERAL1_LARGE"
TIMEOUT_MINUTES = 60
POLL_S = 20
ROLE_WAIT_S = 10
ROLE_ATTEMPTS = 6


class RemoteBuildError(RuntimeError):
    """The CodeBuild build did not succeed."""


def _name(kind: str) -> str:
    return f"qshield-image-{kind}"


def _zip_context(path: Path) -> None:
    patterns = image.read_dockerignore() if image.DOCKERIGNORE.is_file() else []
    listed = image._git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in listed.split("\0"):
            if name and Path(name).is_file() and not image._is_ignored(name, patterns):
                archive.write(name, name)


def _ensure_role(iam: Any, kind: str, s: AwsSettings, account: str, repo: str) -> str:
    name = _name(kind)
    try:
        iam.get_role(RoleName=name)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "NoSuchEntity":
            raise
        trust = {
            "Effect": "Allow",
            "Principal": {"Service": "codebuild.amazonaws.com"},
            "Action": "sts:AssumeRole",
            "Condition": {"StringEquals": {"aws:SourceAccount": account}},
        }
        iam.create_role(
            RoleName=name, AssumeRolePolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [trust]})
        )
    statements = [
        (["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
         f"arn:aws:logs:{s.region}:{account}:log-group:/aws/codebuild/{name}*"),
        (["s3:GetObject", "s3:GetObjectVersion"], f"arn:aws:s3:::{s.bucket}/codebuild/*"),
        (["s3:GetBucketLocation"], f"arn:aws:s3:::{s.bucket}"),
        (["ecr:GetAuthorizationToken"], "*"),
        (["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
          "ecr:InitiateLayerUpload", "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage"],
         f"arn:aws:ecr:{s.region}:{account}:repository/{repo}"),
    ]
    policy = [{"Effect": "Allow", "Action": actions, "Resource": resource} for actions, resource in statements]
    iam.put_role_policy(
        RoleName=name, PolicyName="build",
        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": policy}),
    )
    return f"arn:aws:iam::{account}:role/{name}"


def _buildspec(kind: str, uri: str) -> str:
    registry = uri.split("/", 1)[0]
    commands = [
        f"aws ecr get-login-password | docker login --username AWS --password-stdin {registry}",
        f"docker build -f docker/Dockerfile.{kind} -t {uri}:$IMAGE_TAG .",
        f"docker push {uri}:$IMAGE_TAG",
    ]
    return json.dumps({"version": 0.2, "phases": {"build": {"commands": commands}}})


def _ensure_project(codebuild: Any, project: dict[str, Any], sleep: Callable[[float], Any]) -> None:
    exists = bool(codebuild.batch_get_projects(names=[project["name"]])["projects"])
    call = codebuild.update_project if exists else codebuild.create_project
    for attempt in range(1, ROLE_ATTEMPTS + 1):
        try:
            call(**project)
            return
        except ClientError as exc:
            # A new role takes a few seconds to become assumable.
            if exc.response.get("Error", {}).get("Code") != "InvalidInputException" or attempt == ROLE_ATTEMPTS:
                raise
            sleep(ROLE_WAIT_S)


def build_remote(
    kind: str,
    tag: str,
    s: AwsSettings,
    *,
    iam: Any = None,
    codebuild: Any = None,
    s3: Any = None,
    account: str | None = None,
    sleep: Callable[[float], Any] = time.sleep,
    echo: Callable[[str], Any] = print,
) -> str:
    """Build ``docker/Dockerfile.<kind>`` in CodeBuild, push it as ``tag`` and return the ECR URI with the tag."""
    uri = image._repo_uri(s, kind)
    if not s.bucket:
        raise SettingsError("bucket is not set: run qshield aws sync-outputs")
    if iam is None or codebuild is None or s3 is None or account is None:
        session = s.session()
        iam = iam or session.client("iam")
        codebuild = codebuild or session.client("codebuild", region_name=s.region)
        s3 = s3 or session.client("s3", region_name=s.region)
        account = account or session.client("sts", region_name=s.region).get_caller_identity()["Account"]

    key = f"codebuild/src-{kind}-{tag}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "src.zip"
        _zip_context(archive)
        s3.upload_file(str(archive), s.bucket, key)

    role = _ensure_role(iam, kind, s, account, image._repo_name(uri))
    _ensure_project(
        codebuild,
        {
            "name": _name(kind),
            "serviceRole": role,
            "timeoutInMinutes": TIMEOUT_MINUTES,
            "source": {"type": "S3", "location": f"{s.bucket}/{key}", "buildspec": _buildspec(kind, uri)},
            "artifacts": {"type": "NO_ARTIFACTS"},
            "environment": {
                "type": "LINUX_CONTAINER",
                "image": BUILD_IMAGE,
                "computeType": COMPUTE_TYPE,
                "privilegedMode": True,
            },
        },
        sleep,
    )
    build_id = codebuild.start_build(
        projectName=_name(kind),
        sourceLocationOverride=f"{s.bucket}/{key}",
        environmentVariablesOverride=[{"name": "IMAGE_TAG", "value": tag, "type": "PLAINTEXT"}],
    )["build"]["id"]
    echo(f"started CodeBuild {build_id}")
    while True:
        status = codebuild.batch_get_builds(ids=[build_id])["builds"][0]["buildStatus"]
        if status != "IN_PROGRESS":
            break
        sleep(POLL_S)
    if status != "SUCCEEDED":
        raise RemoteBuildError(f"CodeBuild {build_id} ended {status}; see log group /aws/codebuild/{_name(kind)}")
    return f"{uri}:{tag}"
