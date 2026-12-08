import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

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
