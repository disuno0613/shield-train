"""Tests for the raw dataset fetcher. No test touches the network: the Hub
download and the GitHub download are monkeypatched and write tiny synthetic files."""

from __future__ import annotations

import gzip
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
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)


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
        repo_id="RCC-MSU/collection3", revision="main", allow_patterns=["data/*.txt.gz"]
    )
    assert SOURCES["kaznerd"].gated is True
    assert SOURCES["kaznerd"].fallback_url == "https://github.com/IS2AI/KazNERD"
    assert SOURCES["nerel"].fallback_url.startswith("https://github.com/nerel-ds/NEREL/")


@pytest.mark.parametrize(
    ("source", "build"),
    [("conll2003", _build_conll), ("fewnerd", _build_fewnerd), ("collection3", _build_collection3)],
)
def test_fetch_calls_snapshot_download_with_spec(monkeypatch, tmp_path, source, build):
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

    def fake_download(url: str, dest_dir: Path) -> Path:
        seen.append(url)
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / "NEREL-v1.1.zip"
        _nerel_zip(target, members)
        return target

    monkeypatch.setattr(fetch_mod, "_download_url", fake_download)
    out = fetch("nerel", tmp_path, token=None)

    assert seen == [SOURCES["nerel"].fallback_url]
    assert (out / "train" / "001.txt").read_text(encoding="utf-8") == "Иван работает."
    assert (out / "train" / "001.ann").exists()
    assert (out / "dev" / "002.txt").exists()
    assert not (out / "test").exists()


def test_nerel_rejects_path_traversal(monkeypatch, tmp_path):
    def fake_download(url: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / "NEREL-v1.1.zip"
        _nerel_zip(target, {"train/../../evil.txt": "x"})
        return target

    monkeypatch.setattr(fetch_mod, "_download_url", fake_download)
    with pytest.raises(ValueError, match="unsafe path"):
        fetch("nerel", tmp_path, token=None)
    assert not (tmp_path / "evil.txt").exists()
