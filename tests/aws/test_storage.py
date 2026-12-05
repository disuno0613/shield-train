"""S3 dataset store and raw-data sync, tested against moto. No real AWS."""

import hashlib
import json
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from qshield.aws.settings import AwsSettings

BUCKET = "qshield-test-bucket"
REGION = "eu-central-1"


@pytest.fixture
def settings():
    return AwsSettings(region=REGION, bucket=BUCKET, profile=None)


@pytest.fixture
def aws():
    with mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(
            Bucket=BUCKET,
            CreateBucketConfiguration={"LocationConstraint": REGION},
        )
        yield s3


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_dataset(root: Path, *, nested: bool = False) -> Path:
    """A tiny fake dataset with a valid stats.json listing every file it holds."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "train.jsonl").write_text('{"text": "a"}\n', encoding="utf-8")
    (root / "dev.jsonl").write_text('{"text": "b"}\n', encoding="utf-8")
    listed = ["train.jsonl", "dev.jsonl"]
    if nested:
        (root / "sub").mkdir(exist_ok=True)
        (root / "sub" / "extra.jsonl").write_text('{"text": "c"}\n', encoding="utf-8")
        listed.append("sub/extra.jsonl")
    (root / "README.md").write_text("# card\n", encoding="utf-8")
    stats = {
        "version": root.name,
        "files": {
            name: {"rows": 1, "sha256": _sha(root / name), "size": (root / name).stat().st_size} for name in listed
        },
    }
    (root / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return root


def keys(s3, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        out.update(obj["Key"] for obj in page.get("Contents", []))
    return out


def test_push_then_list_and_pull_roundtrip(tmp_path, settings, aws):
    from qshield.aws.storage import (
        dataset_uri,
        list_datasets,
        pull_dataset,
        push_dataset,
    )

    src = make_dataset(tmp_path / "v1")

    uri = push_dataset(src, settings, "v1")

    assert uri == f"s3://{BUCKET}/datasets/qshield-ner/v1/"
    assert list_datasets(settings) == ["v1"]
    dest = pull_dataset(settings, "v1", tmp_path / "pulled")
    assert (dest / "train.jsonl").read_bytes() == (src / "train.jsonl").read_bytes()
    assert (dest / "stats.json").read_bytes() == (src / "stats.json").read_bytes()
    assert dataset_uri(settings, "v1") == uri


def test_push_refuses_existing_version(tmp_path, settings, aws):
    from qshield.aws.storage import VersionExistsError, push_dataset

    d = make_dataset(tmp_path / "v1")
    push_dataset(d, settings, "v1")
    before = keys(aws)

    with pytest.raises(VersionExistsError):
        push_dataset(d, settings, "v1")

    assert keys(aws) == before


def test_push_rejects_tampered_file(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, push_dataset

    d = make_dataset(tmp_path / "v1")
    (d / "train.jsonl").write_text('{"text": "edited"}\n', encoding="utf-8")

    with pytest.raises(ManifestError):
        push_dataset(d, settings, "v1")

    assert keys(aws) == set()


def test_push_refuses_extra_unlisted_file(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, push_dataset

    d = make_dataset(tmp_path / "v1")
    (d / "secrets.txt").write_text("not part of the dataset", encoding="utf-8")

    with pytest.raises(ManifestError):
        push_dataset(d, settings, "v1")

    assert keys(aws) == set()


def test_push_accepts_unlabeled_and_uploads_stats_last(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset

    d = make_dataset(tmp_path / "v1")
    (d / "unlabeled.jsonl").write_text('{"text": "u"}\n', encoding="utf-8")
    order: list[str] = []
    aws.meta.events.register(
        "before-parameter-build.s3.PutObject",
        lambda params, **_: order.append(params["Key"]),
    )

    push_dataset(d, settings, "v1", s3=aws)

    assert order[-1] == "datasets/qshield-ner/v1/stats.json"
    assert "datasets/qshield-ner/v1/unlabeled.jsonl" in order


def test_keys_are_posix_on_windows_paths(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset

    d = make_dataset(tmp_path / "v1", nested=True)

    push_dataset(d, settings, "v1")

    found = keys(aws, "datasets/qshield-ner/v1/")
    assert "datasets/qshield-ner/v1/sub/extra.jsonl" in found
    assert all("\\" not in key for key in found)


def test_incomplete_version_not_listed(tmp_path, settings, aws):
    from qshield.aws.storage import list_datasets, push_dataset

    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v0/train.jsonl", Body=b"partial")
    d = make_dataset(tmp_path / "v1")
    push_dataset(d, settings, "v1")

    assert list_datasets(settings) == ["v1"]


@pytest.mark.parametrize("version", ["../escape", "", "a/b", ".hidden", "-lead", "x" * 65])
def test_bad_version_is_rejected(tmp_path, settings, aws, version):
    from qshield.aws.storage import push_dataset

    d = make_dataset(tmp_path / "v1")

    with pytest.raises(ValueError):
        push_dataset(d, settings, version)

    assert keys(aws) == set()


def test_raw_push_skips_unchanged(tmp_path, settings, aws):
    from qshield.aws.storage import push_raw

    raw = tmp_path / "raw"
    (raw / "conll").mkdir(parents=True)
    (raw / "conll" / "a.txt").write_text("alpha", encoding="utf-8")
    (raw / "b.txt").write_text("beta", encoding="utf-8")
    puts: list[str] = []
    aws.meta.events.register(
        "before-parameter-build.s3.PutObject",
        lambda params, **_: puts.append(params["Key"]),
    )

    first = push_raw(raw, settings, s3=aws)
    # Two data files and the manifest. The manifest is not counted in the report.
    assert len(puts) == 3 and len(first.transferred) == 2

    puts.clear()
    second = push_raw(raw, settings, s3=aws)
    assert puts == []
    assert second.transferred == [] and len(second.skipped) == 2


def test_raw_pull_downloads_then_skips(tmp_path, settings, aws):
    from qshield.aws.storage import pull_raw, push_raw

    raw = tmp_path / "raw"
    (raw / "conll").mkdir(parents=True)
    (raw / "conll" / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings)

    dest = tmp_path / "pulled"
    first = pull_raw(settings, dest)
    assert (dest / "conll" / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert len(first.transferred) == 1

    second = pull_raw(settings, dest)
    assert second.transferred == [] and len(second.skipped) == 1


def test_cli_version_exists_is_one_error_line(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from qshield import cli
    from qshield.aws.storage import VersionExistsError

    def fake_push(*args, **kwargs):
        raise VersionExistsError("dataset version v1 already exists; versions are immutable")

    monkeypatch.setattr(cli, "push_dataset", fake_push)
    monkeypatch.setattr(
        cli.AwsSettings,
        "load",
        lambda *a, **k: AwsSettings(region=REGION, bucket=BUCKET),
    )

    result = CliRunner().invoke(cli.app, ["dataset", "push", "v1", "--from", str(tmp_path)])

    assert result.exit_code == 1
    assert result.output.startswith("error: dataset version v1 already exists")
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1


def test_cli_bad_version_is_one_error_line(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from qshield import cli

    monkeypatch.setattr(
        cli.AwsSettings,
        "load",
        lambda *a, **k: AwsSettings(region=REGION, bucket=BUCKET),
    )

    result = CliRunner().invoke(cli.app, ["dataset", "push", "../escape", "--from", str(tmp_path)])

    assert result.exit_code == 1
    assert result.output.startswith("error: invalid dataset version")
    assert len(result.output.strip().splitlines()) == 1


def snapshot(s3) -> dict[str, str]:
    out: dict[str, str] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET):
        out.update({obj["Key"]: obj["ETag"] for obj in page.get("Contents", [])})
    return out


def test_repush_complete_version_leaves_objects_untouched(tmp_path, settings, aws):
    from qshield.aws.storage import VersionExistsError, push_dataset

    d = make_dataset(tmp_path / "v1")
    push_dataset(d, settings, "v1", s3=aws)
    before = snapshot(aws)

    with pytest.raises(VersionExistsError):
        push_dataset(d, settings, "v1", s3=aws)

    assert snapshot(aws) == before


def test_push_resumes_failed_push(tmp_path, settings, aws, caplog):
    import logging

    from qshield.aws.storage import list_datasets, push_dataset

    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/train.jsonl", Body=b"partial")
    d = make_dataset(tmp_path / "v1")

    with caplog.at_level(logging.WARNING, logger="qshield.aws.storage"):
        push_dataset(d, settings, "v1", s3=aws)

    assert list_datasets(settings, s3=aws) == ["v1"]
    assert "partial object" in caplog.text
    body = aws.get_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/train.jsonl")["Body"].read()
    assert body == (d / "train.jsonl").read_bytes()


def test_pull_incomplete_version_raises(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, pull_dataset

    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/train.jsonl", Body=b"partial")

    with pytest.raises(ManifestError):
        pull_dataset(settings, "v1", tmp_path / "pulled", s3=aws)


@pytest.mark.parametrize("bad_key", ["datasets/qshield-ner/v1/../x", "datasets/qshield-ner/v1/C:/x"])
def test_pull_dataset_skips_escaping_unlisted_keys(tmp_path, settings, aws, bad_key, caplog):
    import logging

    from qshield.aws.storage import pull_dataset, push_dataset

    push_dataset(make_dataset(tmp_path / "v1"), settings, "v1", s3=aws)
    aws.put_object(Bucket=BUCKET, Key=bad_key, Body=b"evil")
    assert bad_key in keys(aws)
    dest = tmp_path / "pulled"

    with caplog.at_level(logging.WARNING, logger="qshield.aws.storage"):
        pull_dataset(settings, "v1", dest, s3=aws)

    assert bad_key in caplog.text
    assert not (tmp_path / "x").exists()
    assert not (dest / "x").exists()
    assert not any(p.name == "x" for p in tmp_path.rglob("x"))


def test_pull_dataset_ignores_stale_object(tmp_path, settings, aws, caplog):
    import logging

    from qshield.aws.storage import pull_dataset, push_dataset

    src = make_dataset(tmp_path / "v1")
    push_dataset(src, settings, "v1", s3=aws)
    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/stale.bin", Body=b"stale")
    dest = tmp_path / "pulled"

    with caplog.at_level(logging.WARNING, logger="qshield.aws.storage"):
        pull_dataset(settings, "v1", dest, s3=aws)

    assert not (dest / "stale.bin").exists()
    assert "stale.bin" in caplog.text
    stats = json.loads((dest / "stats.json").read_text(encoding="utf-8"))
    for rel, info in stats["files"].items():
        assert _sha(dest / rel) == info["sha256"]
    assert (dest / "README.md").is_file()


@pytest.mark.parametrize("bad_key", ["raw/../x", "raw/C:/x"])
def test_pull_raw_refuses_escaping_keys(tmp_path, settings, aws, bad_key):
    from qshield.aws.storage import ManifestError, pull_raw

    aws.put_object(Bucket=BUCKET, Key=bad_key, Body=b"evil")
    assert bad_key in keys(aws)
    dest = tmp_path / "pulled"

    with pytest.raises(ManifestError):
        pull_raw(settings, dest, s3=aws)

    assert not dest.exists()
    assert not (tmp_path / "x").exists()


def test_pull_raw_detects_tampered_body(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, pull_raw, push_raw

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    original_sha = hashlib.sha256(b"alpha").hexdigest()
    aws.put_object(Bucket=BUCKET, Key="raw/a.txt", Body=b"tampered", Metadata={"sha256": original_sha})
    dest = tmp_path / "pulled"

    with pytest.raises(ManifestError):
        pull_raw(settings, dest, s3=aws)

    assert not (dest / "a.txt").exists()


def test_pull_raw_skips_folder_markers(tmp_path, settings, aws):
    from qshield.aws.storage import pull_raw, push_raw

    aws.put_object(Bucket=BUCKET, Key="raw/conll/", Body=b"")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    dest = tmp_path / "pulled"

    report = pull_raw(settings, dest, s3=aws)

    assert report.transferred == ["raw/a.txt"]
    assert (dest / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert not (dest / "conll").exists()


def test_pull_dataset_skips_folder_markers(tmp_path, settings, aws):
    from qshield.aws.storage import pull_dataset, push_dataset

    push_dataset(make_dataset(tmp_path / "v1"), settings, "v1", s3=aws)
    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/", Body=b"")
    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/sub/", Body=b"")

    dest = pull_dataset(settings, "v1", tmp_path / "pulled", s3=aws)

    assert (dest / "train.jsonl").is_file()
    assert not (dest / "sub").exists()


def test_verify_good_version_has_no_problems(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset, verify_dataset

    push_dataset(make_dataset(tmp_path / "v1", nested=True), settings, "v1")

    assert verify_dataset(settings, "v1") == []
    assert verify_dataset(settings, "v1", deep=True) == []


def test_verify_reports_missing_file(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset, verify_dataset

    push_dataset(make_dataset(tmp_path / "v1"), settings, "v1")
    aws.delete_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/dev.jsonl")

    problems = verify_dataset(settings, "v1")
    assert problems == ["dev.jsonl: listed in stats.json but missing from S3"]


def test_verify_reports_wrong_size(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset, verify_dataset

    push_dataset(make_dataset(tmp_path / "v1"), settings, "v1")
    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/train.jsonl", Body=b"short")

    problems = verify_dataset(settings, "v1")
    assert problems == ["train.jsonl: 5 bytes in S3, 15 in stats.json"]


def test_verify_deep_catches_same_size_corruption(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset, verify_dataset

    src = make_dataset(tmp_path / "v1")
    push_dataset(src, settings, "v1")
    same_size = (src / "train.jsonl").read_bytes().replace(b"a", b"z")
    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/train.jsonl", Body=same_size)

    assert verify_dataset(settings, "v1") == []
    assert verify_dataset(settings, "v1", deep=True) == ["train.jsonl: sha256 differs from stats.json"]


def test_verify_flags_incomplete_and_unlisted(tmp_path, settings, aws):
    from qshield.aws.storage import push_dataset, verify_dataset

    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v9/train.jsonl", Body=b"partial")
    assert verify_dataset(settings, "v9") == ["dataset v9 is incomplete: no stats.json under datasets/qshield-ner/v9/"]

    push_dataset(make_dataset(tmp_path / "v1"), settings, "v1")
    aws.put_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/leftover.jsonl", Body=b"x")
    assert verify_dataset(settings, "v1") == ["leftover.jsonl: unlisted object in dataset v1"]


def test_build_manifest_records_size(tmp_path):
    from qshield.data.build import build_dataset, load_build_config

    cfg = load_build_config("configs/dataset/smoke.yaml", out_root=tmp_path, version="sized")
    stats = json.loads((build_dataset(cfg) / "stats.json").read_text(encoding="utf-8"))
    for name, info in stats["files"].items():
        assert info["size"] == (tmp_path / "sized" / name).stat().st_size


def test_cli_dataset_verify_exit_codes(monkeypatch, tmp_path, settings, aws):
    from typer.testing import CliRunner

    from qshield import cli
    from qshield.aws.storage import push_dataset

    monkeypatch.setattr(cli.AwsSettings, "load", lambda *a, **k: settings)
    push_dataset(make_dataset(tmp_path / "v1"), settings, "v1")
    runner = CliRunner()

    good = runner.invoke(cli.app, ["dataset", "verify", "v1", "--deep"])
    assert good.exit_code == 0, good.output
    assert good.output.strip() == "verified v1 (sizes and sha256 checked)"

    aws.delete_object(Bucket=BUCKET, Key="datasets/qshield-ner/v1/dev.jsonl")
    bad = runner.invoke(cli.app, ["dataset", "verify", "v1"])
    assert bad.exit_code == 1
    assert "problem: dev.jsonl: listed in stats.json but missing from S3" in bad.output
    assert "do not reuse this version" in bad.output
    assert "Traceback" not in bad.output


def test_raw_push_writes_manifest_and_uploads_it(tmp_path, settings, aws):
    from qshield.aws.storage import push_raw

    raw = tmp_path / "raw"
    (raw / "conll").mkdir(parents=True)
    (raw / "conll" / "a.txt").write_text("alpha", encoding="utf-8")
    (raw / "b.txt").write_text("beta", encoding="utf-8")

    report = push_raw(raw, settings, s3=aws)

    expected = {
        "conll/a.txt": {"sha256": hashlib.sha256(b"alpha").hexdigest(), "size": 5},
        "b.txt": {"sha256": hashlib.sha256(b"beta").hexdigest(), "size": 4},
    }
    assert json.loads((raw / "_manifest.json").read_text(encoding="utf-8")) == expected
    assert "raw/_manifest.json" in keys(aws)
    assert sorted(report.transferred) == ["raw/b.txt", "raw/conll/a.txt"]


def test_raw_pull_verifies_against_manifest(tmp_path, settings, aws):
    from qshield.aws.storage import pull_raw, push_raw

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    dest = tmp_path / "pulled"

    report = pull_raw(settings, dest, s3=aws)

    assert (dest / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert json.loads((dest / "_manifest.json").read_text(encoding="utf-8"))["a.txt"]["size"] == 5
    assert report.transferred == ["raw/a.txt"]


def test_raw_pull_detects_body_corrupted_without_metadata(tmp_path, settings, aws):
    """Only the manifest can catch this: the object has no sha256 metadata, so the old check would pass it."""
    from qshield.aws.storage import ManifestError, pull_raw, push_raw

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    aws.put_object(Bucket=BUCKET, Key="raw/a.txt", Body=b"tampered")
    dest = tmp_path / "pulled"

    with pytest.raises(ManifestError, match="a.txt"):
        pull_raw(settings, dest, s3=aws)

    assert not (dest / "a.txt").exists()


def test_raw_pull_detects_manifest_disagreeing_with_body(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, pull_raw, push_raw

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    manifest = {"a.txt": {"sha256": hashlib.sha256(b"other").hexdigest(), "size": 5}}
    aws.put_object(Bucket=BUCKET, Key="raw/_manifest.json", Body=json.dumps(manifest).encode())

    with pytest.raises(ManifestError, match="a.txt"):
        pull_raw(settings, tmp_path / "pulled", s3=aws)


def test_raw_pull_skips_unlisted_remote_key_with_one_warning(tmp_path, settings, aws, caplog):
    import logging

    from qshield.aws.storage import pull_raw, push_raw

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    for i in range(7):
        aws.put_object(Bucket=BUCKET, Key=f"raw/_staging/extra{i}.txt", Body=b"x")
    dest = tmp_path / "pulled"

    with caplog.at_level(logging.WARNING):
        report = pull_raw(settings, dest, s3=aws)

    assert (dest / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert not (dest / "_staging").exists()
    assert report.transferred == ["raw/a.txt"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "7 unlisted" in warnings[0]
    assert warnings[0].count("raw/_staging/extra") == 5


def test_raw_pull_fails_when_listed_file_absent_in_s3(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, pull_raw, push_raw

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    push_raw(raw, settings, s3=aws)
    aws.delete_object(Bucket=BUCKET, Key="raw/a.txt")

    with pytest.raises(ManifestError, match="a.txt"):
        pull_raw(settings, tmp_path / "pulled", s3=aws)


def _remote_manifest(aws) -> dict:
    body = aws.get_object(Bucket=BUCKET, Key="raw/_manifest.json")["Body"].read()
    return json.loads(body)


def _job_manifest_with(aws, files: dict[str, bytes]) -> None:
    """Put objects and a manifest listing them, as a fetch job would leave them."""
    manifest = {}
    for rel, body in files.items():
        aws.put_object(Bucket=BUCKET, Key=f"raw/{rel}", Body=body)
        manifest[rel] = {"sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}
    aws.put_object(Bucket=BUCKET, Key="raw/_manifest.json", Body=json.dumps(manifest).encode())


def test_raw_push_refuses_when_local_lacks_remote_files(tmp_path, settings, aws):
    from qshield.aws.storage import RawPushError, push_raw

    _job_manifest_with(aws, {"a.txt": b"alpha", "b.txt": b"beta"})
    before = _remote_manifest(aws)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "b.txt").write_text("beta", encoding="utf-8")

    with pytest.raises(RawPushError, match="1 file") as excinfo:
        push_raw(raw, settings, s3=aws)

    assert "a.txt" in str(excinfo.value)
    assert _remote_manifest(aws) == before


def test_raw_push_force_keeps_remote_only_entries(tmp_path, settings, aws):
    from qshield.aws.storage import push_raw

    _job_manifest_with(aws, {"a.txt": b"alpha", "b.txt": b"old"})
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "b.txt").write_text("beta", encoding="utf-8")

    push_raw(raw, settings, s3=aws, force=True)

    assert _remote_manifest(aws) == {
        "a.txt": {"sha256": hashlib.sha256(b"alpha").hexdigest(), "size": 5},
        "b.txt": {"sha256": hashlib.sha256(b"beta").hexdigest(), "size": 4},
    }
    assert aws.get_object(Bucket=BUCKET, Key="raw/a.txt")["Body"].read() == b"alpha"


def test_raw_push_local_superset_updates_manifest_without_refusing(tmp_path, settings, aws):
    from qshield.aws.storage import push_raw

    _job_manifest_with(aws, {"b.txt": b"beta"})
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha", encoding="utf-8")
    (raw / "b.txt").write_text("beta", encoding="utf-8")

    push_raw(raw, settings, s3=aws)

    assert _remote_manifest(aws) == json.loads((raw / "_manifest.json").read_text(encoding="utf-8"))
    assert sorted(_remote_manifest(aws)) == ["a.txt", "b.txt"]


def test_raw_pull_without_manifest_falls_back_to_metadata(tmp_path, settings, aws):
    from qshield.aws.storage import ManifestError, pull_raw

    aws.put_object(Bucket=BUCKET, Key="raw/a.txt", Body=b"alpha", Metadata={"sha256": "0" * 64})

    with pytest.raises(ManifestError):
        pull_raw(settings, tmp_path / "pulled", s3=aws)
