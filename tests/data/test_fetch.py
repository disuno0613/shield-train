"""Tests for the raw dataset fetcher. No test touches the network: the Hub
download and the GitHub download are monkeypatched and write tiny synthetic files."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc
import pyarrow.parquet as pq
import pytest

from qshield.data import fetch as fetch_mod
from qshield.data.fetch import SOURCES, SourceSpec, fetch
from qshield.data.sources.collection3 import load_collection3
from qshield.data.sources.common import LoadStats
from qshield.data.sources.conll2003 import load_conll2003
from qshield.data.sources.fewnerd import load_fewnerd


def _hf_meta(column: str, names: list[str]) -> dict[bytes, bytes]:
    """Schema metadata in the shape the Hub parquet conversion and `datasets` write."""
    info = {"info": {"features": {column: {"feature": {"dtype": "int64", "_type": "ClassLabel", "names": names}, "_type": "Sequence"}}}}
    return {b"huggingface": json.dumps(info).encode()}


def _write_conll_parquet(path: Path) -> None:
    pq.write_table(
        pa.table({"tokens": [["Ali", "lives", "in", "Astana", "."]], "ner_tags": [[1, 0, 0, 0, 0]]}),
        path,
    )


def _write_fewnerd_parquet(path: Path) -> None:
    table = pa.table(
        {"tokens": [["Ali", "lives", "in", "Astana", "."]], "fine_ner_tags": [[1, 0, 0, 0, 0]]}
    )
    table = table.replace_schema_metadata(_hf_meta("fine_ner_tags", ["O", "person-actor"]))
    pq.write_table(table, path)


def _gz(path: Path, text: str) -> None:
    # mtime=0 keeps the bytes deterministic, so a pinned digest can be computed from a probe build.
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(text.encode("utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeSnapshot:
    """Stands in for ``huggingface_hub.snapshot_download``; records kwargs and writes files."""

    def __init__(self, build) -> None:
        self.build = build
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        local = Path(kwargs["local_dir"])
        self.build(local)
        return str(local)


def _build_conll(local: Path) -> None:
    for split in ("train", "validation", "test"):
        (local / "conll2003" / split).mkdir(parents=True)
        _write_conll_parquet(local / "conll2003" / split / "0000.parquet")


def _build_fewnerd(local: Path) -> None:
    for split in ("train", "validation", "test"):
        (local / "supervised" / split).mkdir(parents=True)
        _write_fewnerd_parquet(local / "supervised" / split / "0000.parquet")


def _build_collection3(local: Path) -> None:
    (local / "data").mkdir(parents=True)
    body = "<DOCSTART>\n\nAli\tB-PER\nlives\tO\n\n"
    for name in ("train", "valid", "test"):
        _gz(local / "data" / f"{name}.txt.gz", body)


def test_sources_pin_repo_revision_and_patterns():
    assert SOURCES["conll2003"] == SourceSpec(
        repo_id="eriktks/conll2003",
        revision="refs/convert/parquet",
        allow_patterns=["conll2003/*/*.parquet"],
    )
    assert SOURCES["fewnerd"] == SourceSpec(
        repo_id="DFKI-SLT/few-nerd",
        revision="refs/convert/parquet",
        allow_patterns=["supervised/*/*.parquet"],
    )
    assert SOURCES["collection3"] == SourceSpec(
        repo_id="RCC-MSU/collection3",
        revision="main",
        allow_patterns=["data/*.txt.gz"],
        sha256={
            "data/train.txt.gz": "864f3286fe014d15df7932e47e28a1c866c9e772f9acedcbd87b3f26fda10484",
            "data/valid.txt.gz": "f0a59b427ea8d37745975b3ee3c1e5a3a4535125f62cd1fdc04c3f99d9e2695f",
            "data/test.txt.gz": "b9f53319ee71b7e8e1be03804dc2632cb81dba9c3e9cf0206e09ba5bde36fd76",
        },
    )
    assert SOURCES["kaznerd"].gated is True
    assert SOURCES["kaznerd"].fallback_url == "https://github.com/IS2AI/KazNERD"
    assert SOURCES["nerel"].fallback_url.startswith("https://github.com/nerel-ds/NEREL/")
    assert SOURCES["nerel"].sha256 == {
        "NEREL-v1.1.zip": "8760f9fb11d1cf4f18bdd479898ae40cf049cce7d44d7d652994e775df92aef8",
    }


@pytest.mark.parametrize(
    ("source", "build"),
    [("conll2003", _build_conll), ("fewnerd", _build_fewnerd), ("collection3", _build_collection3)],
)
def test_fetch_calls_snapshot_download_with_spec(monkeypatch, tmp_path, source, build):
    if source == "collection3":
        _pin_collection3(monkeypatch, tmp_path / "pin")
    snap = FakeSnapshot(build)
    monkeypatch.setattr(fetch_mod, "snapshot_download", snap)
    raw_root = tmp_path / "raw"

    out = fetch(source, raw_root, token=None)

    assert out == raw_root / source
    (call,) = snap.calls
    spec = SOURCES[source]
    assert call["repo_id"] == spec.repo_id
    assert call["repo_type"] == spec.repo_type
    assert call["revision"] == spec.revision
    assert call["allow_patterns"] == spec.allow_patterns
    assert call["token"] is None
    assert Path(call["local_dir"]) == raw_root / "_staging" / source


def test_conll_and_fewnerd_normalise_into_loader_layout(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_conll))
    conll_dir = fetch("conll2003", tmp_path, token=None)
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_fewnerd))
    fewnerd_dir = fetch("fewnerd", tmp_path, token=None)

    stats = LoadStats()
    (conll,) = list(load_conll2003(conll_dir, "validation", stats=stats))
    assert [sp.label for sp in conll.spans] == ["PERSON"]
    assert stats.kept == 1

    assert (fewnerd_dir / "train.txt").read_text(encoding="utf-8").startswith("Ali\tperson-actor\n")
    (fewnerd,) = list(load_fewnerd(fewnerd_dir, "train"))
    assert [sp.label for sp in fewnerd.spans] == ["PERSON"]


def test_collection3_drops_docstart_and_maps_split_names(monkeypatch, tmp_path):
    _pin_collection3(monkeypatch, tmp_path / "pin")
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_collection3))
    out = fetch("collection3", tmp_path, token=None)

    assert (out / "validation.txt").exists()
    assert "DOCSTART" not in (out / "train.txt").read_text(encoding="utf-8")
    (ex,) = list(load_collection3(out, "validation"))
    assert [sp.label for sp in ex.spans] == ["PERSON"]


def test_kaznerd_is_gated_without_token(monkeypatch, tmp_path):
    snap = FakeSnapshot(lambda local: None)
    monkeypatch.setattr(fetch_mod, "snapshot_download", snap)

    with pytest.raises(ValueError, match=re.escape("kaznerd is gated: HF token required")):
        fetch("kaznerd", tmp_path, token=None)
    assert snap.calls == []


def _build_kaznerd(local: Path) -> None:
    names = ["O", "B-PERSON", "I-PERSON", "B-MONEY"]
    schema = pa.schema(
        [("tokens", pa.list_(pa.string())), ("ner_tags", pa.list_(pa.int64()))],
        metadata=_hf_meta("ner_tags", names),
    )
    batch = pa.record_batch(
        [
            pa.array([["Ali", "paid", "500"], ["Ok"]], type=pa.list_(pa.string())),
            pa.array([[1, 0, 3], [0]], type=pa.list_(pa.int64())),
        ],
        schema=schema,
    )
    local.mkdir(parents=True, exist_ok=True)
    for name in ("train.arrow", "valid.arrow", "test.arrow"):
        with pa.OSFile(str(local / name), "wb") as sink:
            with pa.ipc.new_stream(sink, schema) as writer:
                writer.write_batch(batch)


def test_kaznerd_normalises_arrow_to_token_tag_lines(monkeypatch, tmp_path):
    snap = FakeSnapshot(_build_kaznerd)
    monkeypatch.setattr(fetch_mod, "snapshot_download", snap)

    out = fetch("kaznerd", tmp_path, token="hf_test_token")

    assert snap.calls[0]["token"] == "hf_test_token"
    assert snap.calls[0]["repo_id"] == "issai/kaznerd"
    assert (out / "train.txt").read_text(encoding="utf-8") == (
        "Ali B-PERSON\npaid O\n500 B-MONEY\n\nOk O\n\n"
    )
    assert (out / "validation.txt").exists()


def _nerel_zip(path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, body in members.items():
            zf.writestr(name, body)


def _nerel_bytes(tmp_path: Path, members: dict[str, str]) -> bytes:
    path = tmp_path / "built" / "NEREL-v1.1.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    _nerel_zip(path, members)
    return path.read_bytes()


def _fake_nerel_download(data: bytes, seen: list[str] | None = None):
    def fake_download(url: str, dest_dir: Path) -> Path:
        if seen is not None:
            seen.append(url)
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / "NEREL-v1.1.zip"
        target.write_bytes(data)
        return target

    return fake_download


def _pin_nerel(monkeypatch, data: bytes) -> None:
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(SOURCES, "nerel", dataclasses.replace(SOURCES["nerel"], sha256={"NEREL-v1.1.zip": digest}))


def test_nerel_extracts_only_txt_and_ann_from_github_zip(monkeypatch, tmp_path):
    members = {
        "train/": "",
        "train/001.txt": "Иван работает.",
        "train/001.ann": "T1\tPERSON 0 5\tИван\n",
        "dev/002.txt": "Текст.",
        "dev/002.ann": "",
        "test/README.md": "ignored",
    }
    seen: list[str] = []
    data = _nerel_bytes(tmp_path, members)
    _pin_nerel(monkeypatch, data)
    monkeypatch.setattr(fetch_mod, "_download_url", _fake_nerel_download(data, seen))
    out = fetch("nerel", tmp_path, token=None)

    assert seen == [SOURCES["nerel"].fallback_url]
    assert (out / "train" / "001.txt").read_text(encoding="utf-8") == "Иван работает."
    assert (out / "train" / "001.ann").exists()
    assert (out / "dev" / "002.txt").exists()
    assert not (out / "test").exists()


def test_nerel_rejects_path_traversal(monkeypatch, tmp_path):
    data = _nerel_bytes(tmp_path, {"train/../../evil.txt": "x"})
    _pin_nerel(monkeypatch, data)
    monkeypatch.setattr(fetch_mod, "_download_url", _fake_nerel_download(data))
    with pytest.raises(ValueError, match="unsafe path"):
        fetch("nerel", tmp_path, token=None)
    assert not (tmp_path / "evil.txt").exists()


def test_nerel_download_with_wrong_sha256_raises(monkeypatch, tmp_path):
    data = _nerel_bytes(tmp_path, {"train/001.txt": "Иван.", "train/001.ann": ""})
    wrong = dataclasses.replace(SOURCES["nerel"], sha256={"NEREL-v1.1.zip": "0" * 64})
    monkeypatch.setitem(SOURCES, "nerel", wrong)
    monkeypatch.setattr(fetch_mod, "_download_url", _fake_nerel_download(data))

    with pytest.raises(ValueError, match="nerel: sha256 mismatch for NEREL-v1.1.zip"):
        fetch("nerel", tmp_path / "raw", token=None)
    assert not (tmp_path / "raw" / "nerel").exists()


def test_collection3_download_with_wrong_sha256_raises(monkeypatch, tmp_path):
    # The built files do not match the digests pinned in SOURCES["collection3"].
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_collection3))

    with pytest.raises(ValueError, match="collection3: sha256 mismatch for data/"):
        fetch("collection3", tmp_path, token=None)
    assert not (tmp_path / "collection3").exists()


def _pin_collection3(monkeypatch, tmp_path: Path) -> None:
    """Pin SOURCES["collection3"] to the digests of the fake archives, for tests that run the whole fetch."""
    probe = tmp_path / "probe"
    _build_collection3(probe)
    names = ("train.txt.gz", "valid.txt.gz", "test.txt.gz")
    pins = {f"data/{name}": _sha256(probe / "data" / name) for name in names}
    monkeypatch.setitem(SOURCES, "collection3", dataclasses.replace(SOURCES["collection3"], sha256=pins))


def test_collection3_download_with_matching_sha256_is_accepted(monkeypatch, tmp_path):
    _pin_collection3(monkeypatch, tmp_path)
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_collection3))

    out = fetch("collection3", tmp_path / "raw", token=None)
    assert (out / "train.txt").exists()


def test_fetch_leaves_no_staging_under_raw_root(monkeypatch, tmp_path):
    """The staging copy is removed after normalising, so only the loader layout is under raw_root.

    A fetch job uploads everything under its output directory, so staging must not survive."""
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_fewnerd))
    raw_root = tmp_path / "raw"

    out = fetch("fewnerd", raw_root, token=None)

    assert out == raw_root / "fewnerd"
    assert (out / "train.txt").is_file()
    assert not (raw_root / "_staging").exists()


def test_fetch_writes_raw_manifest_for_every_file(monkeypatch, tmp_path):
    """_manifest.json at raw_root lists every file left under raw_root, with its sha256 and size."""
    monkeypatch.setattr(fetch_mod, "snapshot_download", FakeSnapshot(_build_fewnerd))
    raw_root = tmp_path / "raw"
    fetch("fewnerd", raw_root, token=None)

    manifest = json.loads((raw_root / "_manifest.json").read_text(encoding="utf-8"))
    on_disk = sorted(p.relative_to(raw_root).as_posix() for p in raw_root.rglob("*") if p.is_file())
    assert sorted(manifest) == [rel for rel in on_disk if rel != "_manifest.json"]
    for rel, info in manifest.items():
        path = raw_root / rel
        assert info == {"sha256": _sha256(path), "size": path.stat().st_size}
