"""Immutable S3 dataset versions and the raw-data sync.

Dataset versions live at ``s3://<bucket>/<dataset_prefix>/<version>/``. ``stats.json`` is uploaded last, so its
presence marks a version complete. ``list_datasets`` only reports versions that have it. A version that exists
is never overwritten. Raw data is synced by size and by the ``sha256`` object metadata.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from botocore.exceptions import ClientError

from qshield.aws.settings import AwsSettings, SettingsError
from qshield.data.raw_manifest import MANIFEST_NAME, build_manifest, load_manifest, manifest_bytes, write_manifest

STATS_NAME = "stats.json"
CARD_NAME = "README.md"
OPTIONAL_NAME = "unlabeled.jsonl"
_EXTRA_ALLOWED = {STATS_NAME, CARD_NAME, OPTIONAL_NAME}
_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_NOT_FOUND = {"404", "NoSuchKey", "NotFound"}
log = logging.getLogger(__name__)


class VersionExistsError(RuntimeError):
    """Raised when a complete dataset version (one with stats.json) already exists in S3."""


class InvalidVersionError(ValueError):
    """Raised when a dataset version string is not a safe single path segment."""


class RawPushError(RuntimeError):
    """Raised by ``push_raw`` when the local tree lacks files that the remote manifest lists. Pass ``force`` to keep them."""


class ManifestError(RuntimeError):
    """Raised when local or remote files do not match the sha256 values in ``stats.json``."""


@dataclass
class SyncReport:
    transferred: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _bucket(s: AwsSettings) -> str:
    if not s.bucket:
        raise SettingsError("bucket is not set: run qshield aws sync-outputs")
    return s.bucket


def _check_version(version: str) -> None:
    if not _VERSION_RE.fullmatch(version):
        raise InvalidVersionError(f"invalid dataset version {version!r}: use letters, digits, '.', '_' or '-'")


def _client(s: AwsSettings, s3: Any) -> Any:
    return s3 if s3 is not None else s.session().client("s3")


def _version_prefix(s: AwsSettings, version: str) -> str:
    return f"{s.dataset_prefix}/{version}/"


def _safe_rel(rel: str) -> PurePosixPath:
    """A relative POSIX path that cannot leave its root: no drive, anchor, backslash, empty, '.', '..' or ':' part."""
    if not rel or "\\" in rel or rel.startswith("/"):
        raise ManifestError(f"unsafe file name {rel!r}")
    windows = PureWindowsPath(rel)
    if windows.drive or windows.root:
        raise ManifestError(f"unsafe file name {rel!r}")
    path = PurePosixPath(rel)
    if any(part in ("", ".", "..") or ":" in part for part in path.parts):
        raise ManifestError(f"unsafe file name {rel!r}")
    return path


def _confined_target(dest: Path, rel: PurePosixPath) -> Path:
    """``dest / rel``, refused if it resolves anywhere outside ``dest``."""
    target = dest / rel.as_posix()
    if not target.resolve().is_relative_to(dest.resolve()):
        raise ManifestError(f"{rel.as_posix()} would be written outside {dest}")
    return target


def _plan_downloads(keys: list[str], root: str, dest: Path) -> list[tuple[str, Path]]:
    """Validate every key under ``root`` before any download. Folder markers (keys ending in '/') are skipped."""
    plan = []
    for key in keys:
        rel_text = key[len(root) :]
        if not rel_text or rel_text.endswith("/"):
            continue
        plan.append((key, _confined_target(dest, _safe_rel(rel_text))))
    return plan


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_not_found(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") in _NOT_FOUND


def dataset_uri(s: AwsSettings, version: str) -> str:
    _check_version(version)
    return f"s3://{_bucket(s)}/{_version_prefix(s, version)}"


def version_exists(s: AwsSettings, version: str, s3: Any = None) -> bool:
    """True only if the version is complete, i.e. ``stats.json`` exists. Partial versions do not count."""
    _check_version(version)
    client = _client(s, s3)
    key = f"{_version_prefix(s, version)}{STATS_NAME}"
    try:
        client.head_object(Bucket=_bucket(s), Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            return False
        raise
    return True


def _manifest_files(stats_path: Path) -> dict[str, dict[str, Any]]:
    """The ``files`` mapping of a ``stats.json``, with every name checked by ``_safe_rel``."""
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        files = stats["files"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ManifestError(f"{stats_path} has no usable 'files' mapping: {type(exc).__name__}") from None
    if not isinstance(files, dict) or not files:
        raise ManifestError(f"{stats_path} lists no files")
    for rel in files:
        _safe_rel(rel)
    return files


def _read_manifest(local_dir: Path) -> dict[str, dict[str, Any]]:
    """The ``files`` mapping of the local ``stats.json``, after checking each listed file."""
    stats_path = local_dir / STATS_NAME
    if not stats_path.is_file():
        raise ManifestError(f"{local_dir} has no {STATS_NAME}")
    files = _manifest_files(stats_path)
    for rel, info in files.items():
        _safe_rel(rel)
        path = local_dir / rel
        if not path.is_file():
            raise ManifestError(f"listed file {rel} is missing from {local_dir}")
        if _sha256(path) != info.get("sha256"):
            raise ManifestError(f"sha256 mismatch for {rel}: local file differs from {STATS_NAME}")
    return files


def _local_files(local_dir: Path) -> list[str]:
    return sorted(p.relative_to(local_dir).as_posix() for p in local_dir.rglob("*") if p.is_file())


def push_dataset(local_dir: Path, s: AwsSettings, version: str, s3: Any = None) -> str:
    """Upload ``local_dir`` as dataset ``version`` and return its ``s3://`` URI.

    Every listed file is verified first. Unlisted files are refused, except the dataset card and the
    optional unlabeled corpus. ``stats.json`` is uploaded last.

    Immutability applies to complete versions only (those with ``stats.json``). A version with objects but
    no ``stats.json`` is the leftover of a failed push. That push is resumed, and its objects are overwritten.
    """
    _check_version(version)
    local_dir = Path(local_dir)
    files = _read_manifest(local_dir)
    for rel in _local_files(local_dir):
        if rel not in files and rel not in _EXTRA_ALLOWED:
            raise ManifestError(f"unlisted file {rel} in {local_dir}: it is not in {STATS_NAME}")
    if version_exists(s, version, s3):
        raise VersionExistsError(f"dataset version {version} already exists; versions are immutable")

    client = _client(s, s3)
    bucket = _bucket(s)
    partial = _list_keys(client, bucket, _version_prefix(s, version))
    if partial:
        log.warning(
            "dataset %s has %d partial object(s) and no %s: resuming the push and overwriting them",
            version,
            len(partial),
            STATS_NAME,
        )

    # Data files first, then the card and optional corpus, then stats.json so its presence marks completion.
    uploads = [rel for rel in _local_files(local_dir) if rel != STATS_NAME]
    uploads.append(STATS_NAME)
    for rel in uploads:
        path = local_dir / rel
        key = (PurePosixPath(_version_prefix(s, version)) / rel).as_posix()
        client.upload_file(str(path), bucket, key, ExtraArgs={"Metadata": {"sha256": _sha256(path)}})
    return dataset_uri(s, version)


def pull_dataset(s: AwsSettings, version: str, dest: Path, s3: Any = None) -> Path:
    """Download dataset ``version`` into ``dest`` and verify it against its ``stats.json``.

    Only ``stats.json`` and the files it lists are downloaded, plus the dataset card and the optional
    unlabeled corpus when present. Any other object under the version prefix is logged and skipped.
    """
    _check_version(version)
    client = _client(s, s3)
    bucket = _bucket(s)
    prefix = _version_prefix(s, version)
    dest = Path(dest)
    keys = _list_keys(client, bucket, prefix)
    stats_key = f"{prefix}{STATS_NAME}"
    if stats_key not in keys:
        raise ManifestError(f"no complete dataset {version} in S3 (no {STATS_NAME})")

    stats_target = _confined_target(dest, PurePosixPath(STATS_NAME))
    stats_target.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, stats_key, str(stats_target))
    listed = _manifest_files(stats_target)

    missing = [rel for rel in listed if f"{prefix}{rel}" not in keys]
    if missing:
        raise ManifestError(f"dataset {version} lists {missing} but S3 does not hold them")
    wanted = set(listed) | {CARD_NAME, OPTIONAL_NAME}
    selected = []
    for key in keys:
        rel_text = key[len(prefix) :]
        if key == stats_key or not rel_text or rel_text.endswith("/"):
            continue
        if rel_text in wanted:
            selected.append(key)
        else:
            log.warning("skipping unlisted object %s in dataset %s", key, version)
    for key, target in _plan_downloads(selected, prefix, dest):
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(target))
    _read_manifest(dest)
    return dest


def _list_objects(client: Any, bucket: str, prefix: str) -> dict[str, int]:
    """Every object under ``prefix`` with its size in bytes."""
    sizes: dict[str, int] = {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            sizes[obj["Key"]] = obj["Size"]
    return sizes


def _list_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    return sorted(_list_objects(client, bucket, prefix))


def verify_dataset(s: AwsSettings, version: str, *, deep: bool = False, s3: Any = None) -> list[str]:
    """Check complete dataset ``version`` in S3 against its ``stats.json``. Return the problems; [] means sound.

    Only ``stats.json`` is downloaded. Every listed file must exist with the listed ``size``, and no object other
    than the listed files, the dataset card and the unlabeled corpus may sit under the version. With ``deep``
    every listed file is also downloaded and its sha256 compared with the manifest.
    """
    _check_version(version)
    client = _client(s, s3)
    bucket = _bucket(s)
    prefix = _version_prefix(s, version)
    objects = _list_objects(client, bucket, prefix)
    stats_key = f"{prefix}{STATS_NAME}"
    if stats_key not in objects:
        return [f"dataset {version} is incomplete: no {STATS_NAME} under {prefix}"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stats_path = root / STATS_NAME
        client.download_file(bucket, stats_key, str(stats_path))
        try:
            files = _manifest_files(stats_path)
        except ManifestError as exc:
            return [str(exc)]

        problems: list[str] = []
        for rel, info in files.items():
            key = f"{prefix}{rel}"
            if key not in objects:
                problems.append(f"{rel}: listed in {STATS_NAME} but missing from S3")
                continue
            size = info.get("size")
            if not isinstance(size, int):
                problems.append(f"{rel}: {STATS_NAME} lists no size")
            elif objects[key] != size:
                problems.append(f"{rel}: {objects[key]} bytes in S3, {size} in {STATS_NAME}")
        for key in sorted(objects):
            rel = key[len(prefix) :]
            if key == stats_key or not rel or rel.endswith("/") or rel in files or rel in _EXTRA_ALLOWED:
                continue
            problems.append(f"{rel}: unlisted object in dataset {version}")

        if deep:
            for rel, info in files.items():
                key = f"{prefix}{rel}"
                if key not in objects:
                    continue
                target = _confined_target(root, _safe_rel(rel))
                target.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(target))
                if _sha256(target) != info.get("sha256"):
                    problems.append(f"{rel}: sha256 differs from {STATS_NAME}")
                target.unlink()
        return problems


def list_datasets(s: AwsSettings, s3: Any = None) -> list[str]:
    """Versions that contain ``stats.json``. Incomplete versions are not listed."""
    client = _client(s, s3)
    root = f"{s.dataset_prefix}/"
    versions = set()
    for key in _list_keys(client, _bucket(s), root):
        parts = key[len(root) :].split("/")
        if len(parts) == 2 and parts[1] == STATS_NAME:
            versions.add(parts[0])
    return sorted(versions)


def _remote_raw_manifest(client: Any, bucket: str, key: str) -> dict[str, dict[str, Any]] | None:
    """The remote manifest at ``key``, or None when there is none."""
    try:
        client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            return None
        raise
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / MANIFEST_NAME
        client.download_file(bucket, key, str(target))
        return _raw_manifest(target)


def _examples(names: list[str], limit: int = 5) -> str:
    shown = ", ".join(names[:limit])
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return shown + more


def push_raw(local: Path, s: AwsSettings, s3: Any = None, force: bool = False) -> SyncReport:
    """Upload ``local/**`` to ``<raw_prefix>/``, skipping files whose size and sha256 already match.

    The manifest at ``<raw_prefix>/_manifest.json`` is updated, and it is not counted in the report. If the remote
    manifest lists files that ``local`` lacks, the push is refused with ``RawPushError`` unless ``force`` is set.
    With ``force`` the uploaded manifest is the union: remote entries for files that are not local, and local entries.
    The local directory's own ``_manifest.json`` always describes the local files only.
    """
    client = _client(s, s3)
    bucket = _bucket(s)
    report = SyncReport()
    local = Path(local)
    manifest_key = f"{s.raw_prefix}/{MANIFEST_NAME}"
    remote = _remote_raw_manifest(client, bucket, manifest_key)
    local_manifest = build_manifest(local)
    if remote is not None:
        lacking = sorted(set(remote) - set(local_manifest))
        if lacking and not force:
            raise RawPushError(
                f"{len(lacking)} file(s) listed in {manifest_key} are missing locally, for example "
                f"{_examples(lacking)}: refusing to overwrite the job's manifest; pass --force to keep them"
            )
        union = {**{rel: info for rel, info in remote.items() if rel not in local_manifest}, **local_manifest}
    else:
        union = local_manifest
    write_manifest(local)
    for path in sorted(p for p in local.rglob("*") if p.is_file()):
        rel = path.relative_to(local).as_posix()
        if rel == MANIFEST_NAME:
            continue
        key = (PurePosixPath(s.raw_prefix) / rel).as_posix()
        digest = _sha256(path)
        if _remote_matches(client, bucket, key, path.stat().st_size, digest):
            report.skipped.append(key)
            continue
        client.upload_file(str(path), bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
        report.transferred.append(key)
    body = manifest_bytes(union)
    manifest_digest = hashlib.sha256(body).hexdigest()
    if not _remote_matches(client, bucket, manifest_key, len(body), manifest_digest):
        client.put_object(Bucket=bucket, Key=manifest_key, Body=body, Metadata={"sha256": manifest_digest})
    return report


def pull_raw(s: AwsSettings, dest: Path, s3: Any = None) -> SyncReport:
    """Download ``<raw_prefix>/**`` into ``dest``, skipping files that already match.

    When ``<raw_prefix>/_manifest.json`` exists it is the reference: every file must be listed in it, every listed file
    must be present, and each downloaded file must match its size and sha256. Without a manifest, each object's sha256
    metadata is checked instead, as before.
    """
    client = _client(s, s3)
    bucket = _bucket(s)
    root = f"{s.raw_prefix}/"
    dest = Path(dest)
    report = SyncReport()
    keys = _list_keys(client, bucket, root)
    manifest_key = f"{root}{MANIFEST_NAME}"
    manifest: dict[str, dict[str, Any]] | None = None
    if manifest_key in keys:
        manifest_target = _confined_target(dest, PurePosixPath(MANIFEST_NAME))
        manifest_target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, manifest_key, str(manifest_target))
        manifest = _raw_manifest(manifest_target)
        keys = [key for key in keys if key != manifest_key]
    plan = _plan_downloads(keys, root, dest)
    if manifest is not None:
        _check_against_manifest(manifest, {key[len(root) :] for key, _ in plan})
        unlisted = [key for key, _ in plan if key[len(root) :] not in manifest]
        if unlisted:
            log.warning(
                "skipping %d unlisted object(s) under %s, not in %s, for example %s",
                len(unlisted),
                root,
                MANIFEST_NAME,
                ", ".join(unlisted[:5]),
            )
        plan = [(key, target) for key, target in plan if key[len(root) :] in manifest]
    for key, target in plan:
        if manifest is not None:
            rel = key[len(root) :]
            _pull_listed(client, bucket, key, target, rel, manifest[rel], report)
            continue
        head = client.head_object(Bucket=bucket, Key=key)
        digest = head.get("Metadata", {}).get("sha256")
        if target.is_file() and digest and _sha256(target) == digest and target.stat().st_size == head["ContentLength"]:
            report.skipped.append(key)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(target))
        if digest and _sha256(target) != digest:
            target.unlink()
            raise ManifestError(f"sha256 mismatch for {key}: downloaded body differs from object metadata")
        report.transferred.append(key)
    return report


def _raw_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """The manifest at ``path``, with every listed name checked by ``_safe_rel``."""
    try:
        manifest = load_manifest(path)
    except ValueError as exc:
        raise ManifestError(str(exc)) from None
    for rel in manifest:
        _safe_rel(rel)
    return manifest


def _check_against_manifest(manifest: dict[str, dict[str, Any]], present: set[str]) -> None:
    """Every listed file must be in S3. Raises ``ManifestError`` otherwise."""
    missing = sorted(set(manifest) - present)
    if missing:
        raise ManifestError(f"{MANIFEST_NAME} lists {missing} but S3 does not hold them")


def _pull_listed(
    client: Any, bucket: str, key: str, target: Path, rel: str, info: dict[str, Any], report: SyncReport
) -> None:
    """Download ``key`` unless ``target`` already matches ``info``; verify the download against ``info``."""
    if target.is_file() and target.stat().st_size == info["size"] and _sha256(target) == info["sha256"]:
        report.skipped.append(key)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(target))
    if target.stat().st_size != info["size"] or _sha256(target) != info["sha256"]:
        target.unlink()
        raise ManifestError(f"{rel} does not match {MANIFEST_NAME}: the object body differs from the manifest")
    report.transferred.append(key)


def _remote_matches(client: Any, bucket: str, key: str, size: int, digest: str) -> bool:
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            return False
        raise
    return head["ContentLength"] == size and head.get("Metadata", {}).get("sha256") == digest


CACHE_MARKER = ".keep"


def init_cache(s: AwsSettings, s3: Any = None) -> bool:
    """Create an empty ``<cache_prefix>/.keep`` so the first ``build-dataset`` has a non-empty cache input.

    SageMaker fails a Processing job whose S3Prefix input matches no objects, and the LLM cache is empty on
    the first run. Returns True if the marker was written, False if it already exists. Re-running is safe.
    """
    client = _client(s, s3)
    bucket = _bucket(s)
    key = f"{s.cache_prefix}/{CACHE_MARKER}"
    try:
        client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if not _is_not_found(exc):
            raise
    else:
        return False
    client.put_object(Bucket=bucket, Key=key, Body=b"")
    return True
