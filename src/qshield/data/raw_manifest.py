"""The raw-corpus manifest ``_manifest.json``, written at the root of a raw directory.

It maps every file's relative POSIX path to ``{"sha256": ..., "size": ...}``. The manifest itself is not listed. Both
``fetch`` (inside a job) and ``qshield raw push`` write it, so the S3 layout is the same either way. ``pull_raw``
verifies each file against it. Loaders read only the per-source subdirectories, so the manifest is never read as data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST_NAME = "_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path) -> dict[str, dict[str, Any]]:
    """``{relative path: {"sha256", "size"}}`` for every file under ``root``, except the manifest at its top level."""
    root = Path(root)
    manifest: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel == MANIFEST_NAME:
            continue
        manifest[rel] = {"sha256": _sha256(path), "size": path.stat().st_size}
    return manifest


def manifest_bytes(manifest: dict[str, dict[str, Any]]) -> bytes:
    """The manifest as the bytes written to disk and uploaded to S3."""
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_manifest(root: Path) -> Path:
    """Write ``root/_manifest.json`` from the files under ``root`` and return its path."""
    root = Path(root)
    target = root / MANIFEST_NAME
    target.write_bytes(manifest_bytes(build_manifest(root)))
    return target


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Parse a manifest file. Raises ``ValueError`` if it is not a mapping of ``{"sha256": str, "size": int}``."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} is not a readable manifest: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    for rel, info in data.items():
        if not isinstance(info, dict) or not isinstance(info.get("sha256"), str) or not isinstance(info.get("size"), int):
            raise ValueError(f"{path}: entry {rel!r} needs a sha256 string and an integer size")
    return data
