import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

spec = importlib.util.spec_from_file_location("watch_bench", Path(__file__).parents[1] / "scripts" / "watch_bench.py")
watch_bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch_bench)


def test_mirror_copies_a_job_output_between_buckets():
    source, target = MagicMock(), MagicMock()
    source.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "runs/j/j/output/model.tar.gz"}]}
    ]

    watch_bench.mirror(source, "north", target, "central", "j")

    source.get_paginator.return_value.paginate.assert_called_once_with(Bucket="north", Prefix="runs/j/j/output/")
    key = "runs/j/j/output/model.tar.gz"
    target.copy.assert_called_once_with({"Bucket": "north", "Key": key}, "central", key, SourceClient=source)


def test_out_dir_is_per_round():
    assert watch_bench.out_dir(1) == Path("data/report-round1")
    assert watch_bench.out_dir(2) == Path("data/report-round2")


def _bench_json(job: str, round_tag: str, head: str, f1: float) -> dict:
    prefix = "bench/torch/"
    return {
        "train_job": job,
        "tags": {"family": "hf", "head": head, "round": round_tag, "model_name": "xlmr"},
        "params": {},
        "metrics": {
            prefix + "size_mb": 100.0,
            prefix + "test_realistic/f1_cyrl": f1,
            prefix + "test_realistic/pipe_f1_micro": f1 - 0.02,
            prefix + "t4/len128/p95_ms": 120.0,
            prefix + "t4/rss_mb": 900.0,
        },
    }


def test_leaderboard_round2_writes_report_with_baseline_row(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    payloads = {
        "benchmarks/job-r1.json": _bench_json("job-r1", "1", "softmax", 0.90),
        "benchmarks/job-r2.json": _bench_json("job-r2", "2", "crf", 0.92),
    }

    def download(bucket, key, path):
        Path(path).write_text(json.dumps(payloads[key]), encoding="utf-8")

    s3 = MagicMock()
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": key} for key in payloads]}
    ]
    s3.download_file.side_effect = download

    watch_bench.leaderboard(s3, "bucket", 2)

    md = tmp_path / "data" / "report-round2" / "report.md"
    assert md.is_file()
    text = md.read_text(encoding="utf-8")
    assert "job-r2" in text
    assert "job-r1" in text  # the round-1 softmax baseline is kept beside the round-2 CRF rows
    assert not (tmp_path / "data" / "report-round1").exists()


def test_empty_or_dash_tag_means_no_tag_and_round_from_the_next_argument():
    # PowerShell 5.1 drops an empty "" argument, so "-" stands for it too.
    assert watch_bench.parse_args(["-", "2"]) == (None, 2)
    assert watch_bench.parse_args(["", "2"]) == (None, 2)


def test_a_tag_alone_means_round_1():
    assert watch_bench.parse_args(["abc123"]) == ("abc123", 1)


def test_no_arguments_means_no_tag_and_round_1():
    assert watch_bench.parse_args([]) == (None, 1)


def test_an_all_digit_tag_is_rejected_before_any_aws_call():
    # With the "" dropped by PowerShell, "2" lands in the tag slot; it is the round, not a tag.
    with pytest.raises(SystemExit, match="round"):
        watch_bench.parse_args(["2"])
