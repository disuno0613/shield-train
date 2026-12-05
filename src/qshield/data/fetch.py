"""Download raw NER corpora and normalise them into the layouts the loaders read.

``fetch`` downloads a source into ``raw_root/_staging/<source>``, writes the loader layout to
``raw_root/<source>`` and then removes the staging copy:

- conll2003: ``<split>/*.parquet`` (copied as-is)
- fewnerd: ``<split>.txt`` with ``token<TAB>coarse-fine`` lines (fine label names
  come from the parquet schema metadata)
- collection3: ``<split>.txt`` with ``token<TAB>TAG`` lines, UTF-8, ``<DOCSTART>`` removed
- kaznerd: ``<split>.txt`` with ``token TAG`` lines (IOB2), from the Hub arrow files
- nerel: ``<dir>/<doc>.txt`` and ``<doc>.ann`` (brat), from the GitHub release zip

Downloaded files are data only: they are read with pyarrow, gzip or zipfile and
never executed. No HF loading scripts are used.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from qshield.data.raw_manifest import write_manifest

_SPLITS = ("train", "validation", "test")


@dataclass
class SourceSpec:
    """Where a source lives. An empty ``allow_patterns`` means the Hub repo has no raw
    files and ``fallback_url`` (a GitHub release asset) is downloaded instead.

    ``sha256`` pins downloaded files: keys are paths relative to the staging directory, values
    are the expected hex digests. Each one is checked after download, and a mismatch raises
    ``ValueError``. An empty dict means no pin."""

    repo_id: str
    repo_type: str = "dataset"
    revision: str = "main"
    allow_patterns: list[str] = field(default_factory=list)
    gated: bool = False
    fallback_url: str | None = None
    sha256: dict[str, str] = field(default_factory=dict)


SOURCES: dict[str, SourceSpec] = {
    "conll2003": SourceSpec(
        repo_id="eriktks/conll2003",
        revision="refs/convert/parquet",
        allow_patterns=["conll2003/*/*.parquet"],
    ),
    "fewnerd": SourceSpec(
        repo_id="DFKI-SLT/few-nerd",
        revision="refs/convert/parquet",
        allow_patterns=["supervised/*/*.parquet"],
    ),
    "collection3": SourceSpec(
        repo_id="RCC-MSU/collection3",
        revision="main",
        allow_patterns=["data/*.txt.gz"],
        sha256={
            "data/train.txt.gz": "864f3286fe014d15df7932e47e28a1c866c9e772f9acedcbd87b3f26fda10484",
            "data/valid.txt.gz": "f0a59b427ea8d37745975b3ee3c1e5a3a4535125f62cd1fdc04c3f99d9e2695f",
            "data/test.txt.gz": "b9f53319ee71b7e8e1be03804dc2632cb81dba9c3e9cf0206e09ba5bde36fd76",
        },
    ),
    "kaznerd": SourceSpec(
        repo_id="issai/kaznerd",
        revision="main",
        allow_patterns=["*.arrow"],
        gated=True,
        fallback_url="https://github.com/IS2AI/KazNERD",
    ),
    # iluvvatar/NEREL on the Hub ships jsonl only, so the brat files come from the release.
    "nerel": SourceSpec(
        repo_id="iluvvatar/NEREL",
        revision="main",
        allow_patterns=[],
        fallback_url="https://github.com/nerel-ds/NEREL/releases/download/1.1/NEREL-v1.1.zip",
        sha256={"NEREL-v1.1.zip": "8760f9fb11d1cf4f18bdd479898ae40cf049cce7d44d7d652994e775df92aef8"},
    ),
}

_NEREL_DIRS = {"train": "train", "dev": "dev", "test": "test"}


def fetch(source: str, raw_root: Path, token: str | None) -> Path:
    """Download ``source`` and normalise it under ``raw_root``; return ``raw_root/source``."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}")
    spec = SOURCES[source]
    if spec.gated and not token:
        raise ValueError(f"{source} is gated: HF token required")

    raw_root = Path(raw_root)
    staging = raw_root / "_staging" / source
    out_dir = raw_root / source
    if spec.allow_patterns:
        snapshot_download(
            repo_id=spec.repo_id,
            repo_type=spec.repo_type,
            revision=spec.revision,
            allow_patterns=spec.allow_patterns,
            token=token,
            local_dir=staging,
        )
    else:
        assert spec.fallback_url is not None
        _download_url(spec.fallback_url, staging)

    _verify_sha256(source, staging, spec.sha256)
    _NORMALIZERS[source](staging, out_dir)
    # The staging copy is not part of the loader layout, and a fetch job uploads everything under raw_root.
    shutil.rmtree(staging)
    if not any(staging.parent.iterdir()):
        staging.parent.rmdir()
    write_manifest(raw_root)
    return out_dir


def _verify_sha256(source: str, staging: Path, expected: dict[str, str]) -> None:
    """Raise ``ValueError`` if a pinned file under ``staging`` does not have its expected digest."""
    for rel_path, digest in expected.items():
        path = staging / rel_path
        actual = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError(
                f"{source}: sha256 mismatch for {rel_path}: expected {digest}, got {actual.hexdigest()}"
            )


def _download_url(url: str, dest_dir: Path) -> Path:
    """Download ``url`` into ``dest_dir`` under its file name."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / url.rsplit("/", 1)[-1]
    with urllib.request.urlopen(url, timeout=300) as resp, target.open("wb") as out:
        shutil.copyfileobj(resp, out)
    return target


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def _check_token(token: str, source: str) -> None:
    if not token or any(ch.isspace() for ch in token):
        raise ValueError(f"{source}: token {token!r} is empty or contains whitespace")


def _hf_classlabel_names(metadata: dict | None, column: str) -> list[str]:
    """ClassLabel names of ``column`` from the Hugging Face schema metadata."""
    if not metadata or b"huggingface" not in metadata:
        raise ValueError(f"no Hugging Face feature metadata for column {column!r}")
    info = json.loads(metadata[b"huggingface"])
    return info["info"]["features"][column]["feature"]["names"]


def _read_arrow(path: Path) -> pa.Table:
    try:
        with pa.OSFile(str(path), "rb") as src, pa.ipc.open_stream(src) as reader:
            return reader.read_all()
    except pa.ArrowInvalid:
        with pa.OSFile(str(path), "rb") as src, pa.ipc.open_file(src) as reader:
            return reader.read_all()


def normalize_conll2003(staging: Path, out_dir: Path) -> None:
    for split in _SPLITS:
        files = sorted((staging / "conll2003" / split).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"conll2003: no parquet files for {split!r} in {staging}")
        dest = out_dir / split
        dest.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy2(path, dest / path.name)


def normalize_fewnerd(staging: Path, out_dir: Path) -> None:
    for split in _SPLITS:
        files = sorted((staging / "supervised" / split).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"fewnerd: no parquet files for {split!r} in {staging}")
        lines: list[str] = []
        for path in files:
            names = _hf_classlabel_names(pq.read_schema(path).metadata, "fine_ner_tags")
            table = pq.read_table(path, columns=["tokens", "fine_ner_tags"])
            for tokens, tags in zip(
                table.column("tokens").to_pylist(), table.column("fine_ner_tags").to_pylist()
            ):
                if not tokens:
                    continue
                for tok, tag in zip(tokens, tags):
                    _check_token(tok, "fewnerd")
                    lines.append(f"{tok}\t{names[tag]}")
                lines.append("")
        _write_lines(out_dir / f"{split}.txt", lines)


# Collection3 archive name -> loader split file.
_COLLECTION3_FILES = {"train.txt.gz": "train.txt", "valid.txt.gz": "validation.txt", "test.txt.gz": "test.txt"}


def normalize_collection3(staging: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in _COLLECTION3_FILES.items():
        lines: list[str] = []
        with gzip.open(staging / "data" / src_name, "rt", encoding="utf-8", newline="") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                if line.strip() == "<DOCSTART>":
                    continue
                if not line.strip():
                    lines.append("")
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    raise ValueError(f"collection3: expected 'token<TAB>TAG', got {line!r}")
                _check_token(parts[0], "collection3")
                lines.append(line)
        _write_lines(out_dir / dst_name, lines)


# KazNERD arrow file -> loader split file.
_KAZNERD_FILES = {"train.arrow": "train.txt", "valid.arrow": "validation.txt", "test.arrow": "test.txt"}


def normalize_kaznerd(staging: Path, out_dir: Path) -> None:
    for src_name, dst_name in _KAZNERD_FILES.items():
        table = _read_arrow(staging / src_name)
        names = _hf_classlabel_names(table.schema.metadata, "ner_tags")
        lines: list[str] = []
        for tokens, tags in zip(
            table.column("tokens").to_pylist(), table.column("ner_tags").to_pylist()
        ):
            if not tokens:
                continue
            for tok, tag in zip(tokens, tags):
                _check_token(tok, "kaznerd")
                lines.append(f"{tok} {names[tag]}")
            lines.append("")
        _write_lines(out_dir / dst_name, lines)


def normalize_nerel(staging: Path, out_dir: Path) -> None:
    zips = sorted(staging.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"nerel: no zip archive in {staging}")
    out_root = out_dir.resolve()
    with zipfile.ZipFile(zips[0]) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir():
                continue
            parts = name.split("/")
            if name.startswith("/") or "\\" in name or ":" in parts[0] or ".." in parts:
                raise ValueError(f"unsafe path in NEREL archive: {name!r}")
            if len(parts) < 2 or parts[-2] not in _NEREL_DIRS:
                continue
            if not parts[-1].endswith((".txt", ".ann")):
                continue
            target = (out_root / _NEREL_DIRS[parts[-2]] / parts[-1]).resolve()
            if out_root not in target.parents:
                raise ValueError(f"unsafe path in NEREL archive: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


_NORMALIZERS = {
    "conll2003": normalize_conll2003,
    "fewnerd": normalize_fewnerd,
    "collection3": normalize_collection3,
    "kaznerd": normalize_kaznerd,
    "nerel": normalize_nerel,
}
