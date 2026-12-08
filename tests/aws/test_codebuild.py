import json
import zipfile

import pytest
from botocore.exceptions import ClientError
from typer.testing import CliRunner

from qshield import cli
from qshield.aws import codebuild, image
from qshield.aws.settings import AwsSettings, SettingsError

URI = "123456789012.dkr.ecr.eu-central-1.amazonaws.com/qshield-gpu"
SETTINGS = AwsSettings(region="eu-central-1", bucket="b", ecr_gpu=URI)


class FakeIam:
    def __init__(self, exists=False):
        self.exists, self.created, self.policy = exists, None, None

    def get_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity"}}, "GetRole")

    def create_role(self, **kwargs):
        self.created = kwargs

    def put_role_policy(self, **kwargs):
        self.policy = json.loads(kwargs["PolicyDocument"])


class FakeCodeBuild:
    def __init__(self, statuses=("IN_PROGRESS", "SUCCEEDED"), exists=False):
        self.statuses, self.exists = list(statuses), exists
        self.created = self.updated = self.started = None

    def batch_get_projects(self, names):
        return {"projects": [{}] if self.exists else []}

    def create_project(self, **kwargs):
        self.created = kwargs

    def update_project(self, **kwargs):
        self.updated = kwargs

    def start_build(self, **kwargs):
        self.started = kwargs
        return {"build": {"id": "p:1"}}

    def batch_get_builds(self, ids):
        return {"builds": [{"buildStatus": self.statuses.pop(0)}]}


class FakeS3:
    def __init__(self):
        self.names = None

    def upload_file(self, path, bucket, key):
        self.bucket, self.key = bucket, key
        with zipfile.ZipFile(path) as z:
            self.names = sorted(z.namelist())


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for name in ("src/a.py", "docker/Dockerfile.gpu", "notes.ipynb", "data/x.jsonl"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    (tmp_path / ".dockerignore").write_text("data/\n*.ipynb\n")
    monkeypatch.chdir(tmp_path)
    listed = "src/a.py\0docker/Dockerfile.gpu\0notes.ipynb\0data/x.jsonl\0deleted.py\0"
    monkeypatch.setattr(image, "_git", lambda *args: listed)


def build(cb, iam, s3, **kwargs):
    return codebuild.build_remote(
        "gpu", "abc", SETTINGS, iam=iam, codebuild=cb, s3=s3, account="123456789012",
        sleep=lambda _: None, echo=lambda _: None, **kwargs,
    )


def test_first_build_creates_role_and_project_and_returns_uri(repo):
    cb, iam, s3 = FakeCodeBuild(), FakeIam(), FakeS3()
    assert build(cb, iam, s3) == f"{URI}:abc"
    assert iam.created["RoleName"] == "qshield-image-gpu"
    assert cb.created["environment"]["privilegedMode"] is True
    assert "docker/Dockerfile.gpu" in cb.created["source"]["buildspec"]
    assert cb.started["environmentVariablesOverride"][0]["value"] == "abc"


def test_source_zip_follows_dockerignore_and_skips_deleted_files(repo):
    s3 = FakeS3()
    build(FakeCodeBuild(), FakeIam(), s3)
    assert (s3.bucket, s3.key) == ("b", "codebuild/src-gpu-abc.zip")
    assert s3.names == ["docker/Dockerfile.gpu", "src/a.py"]


def test_existing_project_is_updated_and_role_can_push_only_its_repo(repo):
    cb, iam = FakeCodeBuild(exists=True), FakeIam(exists=True)
    build(cb, iam, FakeS3())
    assert iam.created is None and cb.created is None and cb.updated is not None
    push = next(s for s in iam.policy["Statement"] if "ecr:PutImage" in s["Action"])
    assert push["Resource"] == "arn:aws:ecr:eu-central-1:123456789012:repository/qshield-gpu"


def test_failed_build_raises(repo):
    with pytest.raises(codebuild.RemoteBuildError, match="FAILED"):
        build(FakeCodeBuild(statuses=["FAILED"]), FakeIam(), FakeS3())


def test_missing_bucket_is_refused(repo):
    with pytest.raises(SettingsError):
        codebuild.build_remote("gpu", "abc", AwsSettings(region="eu-central-1", ecr_gpu=URI))


def test_cli_build_runs_in_aws_by_default(monkeypatch):
    monkeypatch.setattr(image, "image_tag", lambda allow_dirty: "abc")
    monkeypatch.setattr(image, "build_image", lambda *a, **k: pytest.fail("docker must not run"))
    monkeypatch.setattr(cli.AwsSettings, "load", lambda *a, **k: SETTINGS)
    monkeypatch.setattr(codebuild, "build_remote", lambda kind, tag, s, **k: f"{URI}:{tag}")
    result = CliRunner().invoke(cli.app, ["image", "build", "gpu"])
    assert result.exit_code == 0, result.output
    assert f"pushed {URI}:abc" in result.output


def test_cli_build_local_uses_docker(monkeypatch):
    monkeypatch.setattr(image, "image_tag", lambda allow_dirty: "abc")
    monkeypatch.setattr(image, "build_image", lambda kind, tag: f"qshield-{kind}:{tag}")
    monkeypatch.setattr(codebuild, "build_remote", lambda *a, **k: pytest.fail("AWS must not run"))
    result = CliRunner().invoke(cli.app, ["image", "build", "gpu", "--local"])
    assert "built qshield-gpu:abc" in result.output
