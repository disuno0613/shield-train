"""``init_cache``: the empty LLM cache marker that keeps a first build's S3Prefix input non-empty. Uses moto."""

from __future__ import annotations


import boto3
import pytest
from moto import mock_aws

from qshield.aws.settings import AwsSettings
from qshield.aws.storage import init_cache
from qshield.data.llm_cache import CachingClient

REGION = "eu-central-1"
BUCKET = "qs-test-bucket"
KEEP = "cache/llm/.keep"


@pytest.fixture
def s3():
    with mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
        yield client


@pytest.fixture
def s() -> AwsSettings:
    return AwsSettings(region=REGION, bucket=BUCKET)


def _keys(client) -> list[str]:
    return sorted(obj["Key"] for obj in client.list_objects_v2(Bucket=BUCKET).get("Contents", []))


def test_init_cache_writes_marker_once(s, s3):
    assert init_cache(s, s3=s3) is True
    assert _keys(s3) == [KEEP]
    assert s3.get_object(Bucket=BUCKET, Key=KEEP)["Body"].read() == b""


def test_init_cache_is_idempotent(s, s3):
    init_cache(s, s3=s3)
    marker = s3.head_object(Bucket=BUCKET, Key=KEEP)["LastModified"]

    assert init_cache(s, s3=s3) is False
    assert _keys(s3) == [KEEP]
    assert s3.head_object(Bucket=BUCKET, Key=KEEP)["LastModified"] == marker


def test_init_cache_leaves_existing_cache_objects_alone(s, s3):
    s3.put_object(Bucket=BUCKET, Key="cache/llm/ab/abcdef.json", Body=b"{}")

    assert init_cache(s, s3=s3) is True
    assert _keys(s3) == ["cache/llm/.keep", "cache/llm/ab/abcdef.json"]


def test_seed_reader_ignores_keep_marker(tmp_path):
    """The seed is read only at <key[:2]>/<key>.json, so a .keep file in the seed dir is never a hit."""
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / ".keep").write_bytes(b"")

    class Inner:
        calls = 0

        def complete(self, system: str, user: str) -> str:
            Inner.calls += 1
            return "fresh"

    client = CachingClient(Inner(), tmp_path / "cache", "m", seed_dir=seed)
    assert client.complete("s", "u") == "fresh"
    assert Inner.calls == 1
    assert client.hits == 0
