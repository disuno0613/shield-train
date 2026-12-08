import base64
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import boto3
import pytest
import yaml
from botocore.stub import Stubber
from typer.testing import CliRunner

from qshield import cli
from qshield.aws import image
from qshield.aws.image import DirtyTreeError, image_tag, read_dockerignore
from qshield.aws.settings import AwsSettings, SettingsError

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_URI = "123456789012.dkr.ecr.eu-central-1.amazonaws.com/qshield-cpu"
GPU_URI = "123456789012.dkr.ecr.eu-central-1.amazonaws.com/qshield-gpu"
SHA = "0123456789abcdef0123456789abcdef01234567"
runner = CliRunner()


class FakeRun:
    """Records every argv (and the input=) passed to the fake subprocess.run."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, argv, **kwargs):
        self.calls.append({"argv": list(argv), **kwargs})
        return subprocess.CompletedProcess(argv, 0)


@pytest.fixture
def settings():
    return AwsSettings(region="eu-central-1", ecr_cpu=REPO_URI)


@pytest.fixture
def fake_git(monkeypatch):
    """Replace the git helper. ``state['status']`` is the porcelain output."""
    state = {"status": ""}

    def git(*args):
        if args[:1] == ("rev-parse",):
            return SHA + "\n"
        if args[:1] == ("status",):
            return state["status"]
        raise AssertionError(args)

    monkeypatch.setattr(image, "_git", git)
    return state


def test_git_sha_is_12_characters(fake_git):
    assert image.git_sha() == SHA[:12]
    assert len(image.git_sha()) == 12


def test_build_command_platform_and_tag():
    run = FakeRun()
    ref = image.build_image("cpu", "abc123", run=run)

    assert ref == "qshield-cpu:abc123"
    argv = run.calls[0]["argv"]
    assert argv[:2] == ["docker", "build"]
    assert argv[argv.index("--platform") + 1] == "linux/amd64"
    assert argv[argv.index("-f") + 1] == "docker/Dockerfile.cpu"
    assert argv[argv.index("-t") + 1] == "qshield-cpu:abc123"
    assert argv[-1] == "."


def test_gpu_kind_accepted():
    run = FakeRun()
    ref = image.build_image("gpu", "abc123", run=run)

    assert ref == "qshield-gpu:abc123"
    argv = run.calls[0]["argv"]
    assert argv[argv.index("-f") + 1] == "docker/Dockerfile.gpu"
    assert argv[argv.index("-t") + 1] == "qshield-gpu:abc123"


def test_build_rejects_unknown_kind():
    with pytest.raises(ValueError):
        image.build_image("tpu", "abc123", run=FakeRun())


def test_clean_tree_gives_plain_sha(fake_git):
    assert image_tag(allow_dirty=False) == SHA[:12]


def test_dirty_tree_refused(fake_git):
    fake_git["status"] = " M src/qshield/cli.py\n"
    with pytest.raises(DirtyTreeError):
        image_tag(allow_dirty=False)


def test_dirty_tree_allowed_with_suffix(fake_git):
    fake_git["status"] = " M src/qshield/cli.py\n"
    assert image_tag(allow_dirty=True) == f"{SHA[:12]}-dirty"


def test_ignored_paths_do_not_dirty_the_tree(fake_git):
    # .dockerignore covers *.ipynb, .env and data/, so these changes do not count.
    fake_git["status"] = " M test_kz_gliner.ipynb\n M data/dev/notes.txt\n M .env\n"
    assert image_tag(allow_dirty=False) == SHA[:12]


def test_login_password_not_in_argv(settings):
    token_password = "s3cr3t-ecr-password"
    token = base64.b64encode(f"AWS:{token_password}".encode()).decode()
    ecr = boto3.Session(region_name="eu-central-1").client("ecr")
    stubber = Stubber(ecr)
    stubber.add_response(
        "get_authorization_token",
        {
            "authorizationData": [
                {
                    "authorizationToken": token,
                    "proxyEndpoint": "https://123456789012.dkr.ecr.eu-central-1.amazonaws.com",
                    "expiresAt": datetime(2027, 1, 1, tzinfo=UTC),
                }
            ]
        },
        {},
    )
    run = FakeRun()
    with stubber:
        uri = image.push_image("cpu", "abc123", settings, run=run, ecr=ecr)
        stubber.assert_no_pending_responses()

    assert uri == f"{REPO_URI}:abc123"
    for call in run.calls:
        assert token not in " ".join(call["argv"])
        assert token_password not in " ".join(call["argv"])

    login = next(c for c in run.calls if c["argv"][:2] == ["docker", "login"])
    assert "--password-stdin" in login["argv"]
    assert login["input"] == token_password
    tags = [c["argv"] for c in run.calls if c["argv"][:2] == ["docker", "tag"]]
    assert tags == [["docker", "tag", "qshield-cpu:abc123", f"{REPO_URI}:abc123"]]


def test_gpu_push_targets_gpu_repo():
    settings = AwsSettings(region="eu-central-1", ecr_cpu=REPO_URI, ecr_gpu=GPU_URI)
    token = base64.b64encode(b"AWS:pw").decode()
    ecr = boto3.Session(region_name="eu-central-1").client("ecr")
    stubber = Stubber(ecr)
    stubber.add_response(
        "get_authorization_token",
        {
            "authorizationData": [
                {
                    "authorizationToken": token,
                    "proxyEndpoint": "https://123456789012.dkr.ecr.eu-central-1.amazonaws.com",
                    "expiresAt": datetime(2027, 1, 1, tzinfo=UTC),
                }
            ]
        },
        {},
    )
    run = FakeRun()
    with stubber:
        uri = image.push_image("gpu", "abc123", settings, run=run, ecr=ecr)
        stubber.assert_no_pending_responses()

    assert uri == f"{GPU_URI}:abc123"
    tags = [c["argv"] for c in run.calls if c["argv"][:2] == ["docker", "tag"]]
    assert tags == [["docker", "tag", "qshield-gpu:abc123", f"{GPU_URI}:abc123"]]


def test_gpu_image_exists_checks_gpu_repo():
    settings = AwsSettings(region="eu-central-1", ecr_cpu=REPO_URI, ecr_gpu=GPU_URI)
    ecr = boto3.Session(region_name="eu-central-1").client("ecr")
    stubber = Stubber(ecr)
    stubber.add_response(
        "describe_images",
        {"imageDetails": [{"repositoryName": "qshield-gpu", "imageTags": ["abc123"]}]},
        {"repositoryName": "qshield-gpu", "imageIds": [{"imageTag": "abc123"}]},
    )
    with stubber:
        assert image.image_exists(settings, "gpu", "abc123", ecr=ecr) is True


def test_gpu_repo_not_set_is_refused():
    settings = AwsSettings(region="eu-central-1", ecr_cpu=REPO_URI)
    with pytest.raises(SettingsError):
        image._repo_uri(settings, "gpu")


def test_image_exists(settings):
    ecr = boto3.Session(region_name="eu-central-1").client("ecr")
    stubber = Stubber(ecr)
    stubber.add_response(
        "describe_images",
        {"imageDetails": [{"repositoryName": "qshield-cpu", "imageTags": ["abc123"]}]},
        {"repositoryName": "qshield-cpu", "imageIds": [{"imageTag": "abc123"}]},
    )
    stubber.add_client_error(
        "describe_images",
        service_error_code="ImageNotFoundException",
        http_status_code=400,
        expected_params={
            "repositoryName": "qshield-cpu",
            "imageIds": [{"imageTag": "missing"}],
        },
    )
    with stubber:
        assert image.image_exists(settings, "cpu", "abc123", ecr=ecr) is True
        assert image.image_exists(settings, "cpu", "missing", ecr=ecr) is False


def test_dockerignore_excludes_secrets():
    assert {".env", "data/"} <= set(read_dockerignore())


def test_dockerfile_has_no_entrypoint_and_pins_base():
    text = (REPO_ROOT / "docker" / "Dockerfile.cpu").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in text
    assert "COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv" in text
    assert "ENTRYPOINT" not in text
    assert "uv sync --frozen --no-dev --no-install-project" in text


def test_cli_build_refuses_dirty_tree(fake_git, monkeypatch):
    fake_git["status"] = " M src/qshield/cli.py\n"
    monkeypatch.setattr(
        image.subprocess, "run", lambda *a, **k: pytest.fail("docker must not run")
    )
    result = runner.invoke(cli.app, ["image", "build", "cpu", "--local"])
    assert result.exit_code == 1
    assert "uncommitted" in result.output.lower() or "dirty" in result.output.lower()


def test_cli_rejects_unknown_kind():
    result = runner.invoke(cli.app, ["image", "build", "tpu"])
    assert result.exit_code == 2


@pytest.mark.docker
def test_image_runs_smoke_build(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    ref = image.build_image("cpu", image_tag(allow_dirty=True))

    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "dataset" / "smoke.yaml").read_text(encoding="utf-8")
    )
    config["out_root"] = "/out"
    (tmp_path / "smoke.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{tmp_path.resolve()}:/out",
            ref,
            "qshield",
            "build-dataset",
            "/out/smoke.yaml",
            "--no-llm",
        ],
        check=True,
    )
    assert list(tmp_path.rglob("train.jsonl")), "train.jsonl was not written"
