"""CPU container image for SageMaker Processing jobs: build locally, push to ECR.

Tags come from the git commit (12 characters). A tree with uncommitted changes to tracked files is refused unless
``allow_dirty`` is set, in which case the tag gets a ``-dirty`` suffix. Changes that ``.dockerignore`` excludes do
not count. Docker login passes the ECR password on stdin, so it never appears in argv or logs.
"""

from __future__ import annotations

import base64
import fnmatch
import subprocess
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from botocore.exceptions import ClientError

from qshield.aws.settings import AwsSettings, SettingsError

KINDS = ("cpu", "gpu")
PLATFORM = "linux/amd64"
DOCKERIGNORE = Path(".dockerignore")
_NOT_FOUND = "ImageNotFoundException"


class DirtyTreeError(RuntimeError):
    """Raised when tracked files have uncommitted changes and ``allow_dirty`` is not set."""


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True
    ).stdout


def git_sha() -> str:
    return _git("rev-parse", "HEAD").strip()[:12]


def read_dockerignore(path: Path = DOCKERIGNORE) -> list[str]:
    """Patterns from ``.dockerignore``: non-empty, non-comment lines, stripped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith("#")
    ]


def _is_ignored(path: str, patterns: list[str]) -> bool:
    rel = path.replace("\\", "/")
    name = PurePosixPath(rel).name
    for pattern in patterns:
        pat = pattern.rstrip("/")
        if (
            fnmatch.fnmatch(rel, pat)
            or rel.startswith(pat + "/")
            or fnmatch.fnmatch(name, pat)
        ):
            return True
    return False


def _dirty_paths() -> list[str]:
    """Tracked files with uncommitted changes, minus those excluded by ``.dockerignore``."""
    patterns = read_dockerignore() if DOCKERIGNORE.is_file() else []
    paths: list[str] = []
    for line in _git("status", "--porcelain", "--untracked-files=no").splitlines():
        if not line.strip():
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if not _is_ignored(path.strip('"'), patterns):
            paths.append(path)
    return paths


def image_tag(allow_dirty: bool) -> str:
    sha = git_sha()
    dirty = _dirty_paths()
    if dirty and not allow_dirty:
        raise DirtyTreeError(
            "uncommitted changes to tracked files ("
            + ", ".join(dirty)
            + "); commit them or pass --allow-dirty"
        )
    return f"{sha}-dirty" if dirty else sha


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown image kind {kind!r}; choose from {', '.join(KINDS)}")


def _local_name(kind: str) -> str:
    return f"qshield-{kind}"


def build_image(kind: str, tag: str, run: Callable[..., Any] = subprocess.run) -> str:
    """Build ``docker/Dockerfile.<kind>`` for linux/amd64 and return ``qshield-<kind>:<tag>``."""
    _check_kind(kind)
    ref = f"{_local_name(kind)}:{tag}"
    run(
        [
            "docker",
            "build",
            "--platform",
            PLATFORM,
            "-f",
            f"docker/Dockerfile.{kind}",
            "-t",
            ref,
            ".",
        ],
        check=True,
    )
    return ref


def _repo_uri(s: AwsSettings, kind: str) -> str:
    """ECR repository for ``kind``: ``ecr_gpu`` for gpu, ``ecr_cpu`` for cpu."""
    _check_kind(kind)
    uri = s.ecr_gpu if kind == "gpu" else s.ecr_cpu
    if not uri:
        raise SettingsError(f"ecr_{kind} is not set: run qshield aws sync-outputs")
    return uri


def _repo_name(uri: str) -> str:
    return uri.split("/", 1)[1]


def push_image(
    kind: str,
    tag: str,
    s: AwsSettings,
    run: Callable[..., Any] = subprocess.run,
    ecr: Any = None,
) -> str:
    """Log in to ECR, tag the local image and push it. Returns the remote URI with the tag."""
    uri = _repo_uri(s, kind)
    ecr = ecr if ecr is not None else s.session().client("ecr")
    auth = ecr.get_authorization_token()["authorizationData"][0]
    endpoint = auth["proxyEndpoint"]
    password = (
        base64.b64decode(auth["authorizationToken"]).decode("utf-8").split(":", 1)[1]
    )

    run(
        ["docker", "login", "--username", "AWS", "--password-stdin", endpoint],
        input=password,
        text=True,
        check=True,
    )
    remote = f"{uri}:{tag}"
    run(["docker", "tag", f"{_local_name(kind)}:{tag}", remote], check=True)
    run(["docker", "push", remote], check=True)
    return remote


def image_exists(s: AwsSettings, kind: str, tag: str, ecr: Any = None) -> bool:
    """True if ECR already holds ``tag`` in the repository for ``kind``."""
    repo = _repo_name(_repo_uri(s, kind))
    ecr = ecr if ecr is not None else s.session().client("ecr")
    try:
        ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == _NOT_FOUND:
            return False
        raise
    return True
