"""The CPU benchmark: per-variant metrics on a tiny CRF and a tiny hf model, the archive discovery and the CLI.

Everything runs on CPU in ``tmp_path``. Benchmark subprocesses are real; MLflow is off (no URI is set).
"""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qshield import cli
from qshield.bench import run as bench_run
from qshield.train import runner
from tests.train.conftest import tiny_dataset  # noqa: F401
from tests.train.hf_helpers import tiny_backbone

REPO = Path(__file__).resolve().parents[2]
RESOURCES = REPO / "resources"


@pytest.fixture(autouse=True)
def no_mlflow(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def _crf_config(tmp_path: Path) -> Path:
    data = {
        "name": "bench-crf",
        "family": "crfsuite",
        "dataset_version": "tiny",
        "head": "crf",
        "model": {
            "name": "lbfgs",
            "algorithm": "lbfgs",
            "resources_dir": str(RESOURCES),
            "c1_grid": [0.1],
            "c2_grid": [0.05],
            "max_iterations": 50,
        },
        "train": {},
        "job": {"instance_types": ["ml.c7i.4xlarge"]},
    }
    path = tmp_path / "crf.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def crf_model(tiny_dataset, tmp_path) -> Path:
    model_dir = tmp_path / "crf-model"
    runner.run_training(_crf_config(tmp_path), tiny_dataset, model_dir, tmp_path / "crf-ckpt")
    return model_dir


@pytest.fixture
def hf_model(tiny_dataset, tmp_path) -> Path:
    backbone = tiny_backbone(tmp_path)
    data = {
        "name": "bench-hf",
        "family": "hf",
        "dataset_version": "tiny",
        "head": "softmax",
        "round": 1,
        "seed": 13,
        "model": {"name": backbone},
        "train": {"epochs": 1, "batch_size": 8, "encoder_lr": 3e-5, "head_lr": 1e-3},
        "job": {"instance_types": ["ml.g6.xlarge"]},
    }
    cfg = tmp_path / "hf.yaml"
    cfg.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    model_dir = tmp_path / "hf-model"
    runner.run_training(cfg, tiny_dataset, model_dir, tmp_path / "hf-ckpt")
    return model_dir


def _archive(model_dir: Path, dest: Path, job_name: str | None = None) -> Path:
    """Tar a copy of ``model_dir`` to ``dest``. With ``job_name`` the copy's meta names that training job."""
    src = dest.parent / "src"
    shutil.copytree(model_dir, src)
    if job_name is not None:
        meta_path = src / "qshield_model.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["job_name"] = job_name
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with tarfile.open(dest, "w:gz") as tar:
        for path in src.iterdir():
            tar.add(path, arcname=path.name)
    shutil.rmtree(src)
    return dest


def test_bench_crf_tiny(crf_model, tiny_dataset):
    metrics = bench_run.bench_model(crf_model, tiny_dataset, [1], [32], warmup=1, iters=5)

    assert "bench/native/t1/len32/p95_ms" in metrics
    assert "bench/native/test_realistic/f1_micro" in metrics
    assert "bench/native/test_realistic/pipe_f1_micro" in metrics
    assert any(key.startswith("bench/native/test_realistic/f1/") for key in metrics)
    assert "bench/native/size_mb" in metrics
    assert metrics["bench/native/t1/len32/p95_ms"] > 0
    assert metrics["bench/native/t1/rss_mb"] > 0
    assert not any(key.startswith(("bench/torch/", "bench/int8/", "bench/fp32/")) for key in metrics)


def test_native_runs_once_as_t1(crf_model, tiny_dataset):
    metrics = bench_run.bench_model(crf_model, tiny_dataset, [1, 4], [32], warmup=1, iters=2)

    assert "bench/native/t1/len32/p50_ms" in metrics
    assert not any(key.startswith("bench/native/t4/") for key in metrics)


def test_bench_hf_compares_variants_on_same_data(hf_model, tiny_dataset):
    metrics = bench_run.bench_model(hf_model, tiny_dataset, [1], [32], warmup=1, iters=3)

    for variant in ("torch", "fp32", "int8"):
        assert f"bench/{variant}/test_realistic/f1_micro" in metrics, variant
        assert f"bench/{variant}/t1/len32/p50_ms" in metrics, variant
        assert f"bench/{variant}/size_mb" in metrics, variant
    assert metrics["bench/int8/size_mb"] < metrics["bench/fp32/size_mb"]


@pytest.mark.parametrize("threads", [[0], [-1], [1, 0]])
def test_bench_rejects_threads_below_one(crf_model, tiny_dataset, threads):
    with pytest.raises(ValueError, match="threads"):
        bench_run.bench_model(crf_model, tiny_dataset, threads, [32], warmup=1, iters=2)


def test_find_archives_is_recursive_and_sorted(tmp_path):
    for rel in ("b/output/model.tar.gz", "a/output/model.tar.gz", "a/other.txt"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")

    found = bench_run.find_archives(tmp_path)

    assert [p.relative_to(tmp_path).as_posix() for p in found] == [
        "a/output/model.tar.gz",
        "b/output/model.tar.gz",
    ]


def test_extract_refuses_path_traversal(tmp_path):
    evil = tmp_path / "evil.tar.gz"
    payload = tmp_path / "payload.txt"
    payload.write_text("x", encoding="utf-8")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(payload, arcname="../escape.txt")

    with pytest.raises(ValueError, match="unsafe"):
        bench_run.extract(evil, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


def test_report_is_named_by_meta_job_name_not_channel(crf_model, tiny_dataset, tmp_path):
    """A bench processing job mounts each model as a channel (m0), so the path says nothing about the job."""
    job = "qs-train-crf-20261205-093015"
    _archive(crf_model, tmp_path / "models" / "m0" / "model.tar.gz", job_name=job)

    written = bench_run.run_bench([tmp_path / "models"], tiny_dataset, tmp_path / "out", [1], [32], warmup=1, iters=2)

    assert [p.name for p in written] == [f"{job}.json"]
    report = json.loads(written[0].read_text(encoding="utf-8"))
    assert report["train_job"] == job


def test_path_fallback_when_meta_has_no_job_name(crf_model, tiny_dataset, tmp_path):
    _archive(crf_model, tmp_path / "models" / "m1" / "model.tar.gz")

    written = bench_run.run_bench([tmp_path / "models"], tiny_dataset, tmp_path / "out", [1], [32], warmup=1, iters=2)

    assert [p.name for p in written] == ["m1.json"]


def test_same_meta_job_name_in_two_archives_collides(crf_model, tmp_path):
    job = "qs-train-crf-20261205-093015"
    _archive(crf_model, tmp_path / "models" / "m0" / "model.tar.gz", job_name=job)
    _archive(crf_model, tmp_path / "models" / "m1" / "model.tar.gz", job_name=job)

    with pytest.raises(ValueError, match="share the report name"):
        bench_run.run_bench([tmp_path / "models"], tmp_path, tmp_path / "out", [1], [32], warmup=1, iters=2)


def test_cli_bench_writes_one_json_per_model(crf_model, tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_optional_settings", lambda: None)
    models = tmp_path / "models" / "qs-train-crf-20261205-093015" / "output"
    models.mkdir(parents=True)
    with tarfile.open(models / "model.tar.gz", "w:gz") as tar:
        for path in crf_model.iterdir():
            tar.add(path, arcname=path.name)
    out = tmp_path / "out"

    result = CliRunner().invoke(
        cli.app,
        [
            "bench",
            "--models", str(tmp_path / "models"),
            "--data", str(tiny_dataset),
            "--out", str(out),
            "--threads", "1",
            "--lengths", "32",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads((out / "qs-train-crf-20261205-093015.json").read_text(encoding="utf-8"))
    assert "bench/native/t1/len32/p95_ms" in report["metrics"]
    assert report["train_job"] == "qs-train-crf-20261205-093015"
    assert report["tags"]["family"] == "crfsuite"


def test_cli_bench_accepts_two_models_dirs(crf_model, tiny_dataset, tmp_path, monkeypatch):
    """--models is repeatable (ruling R3): each directory is searched, and every model gets its own report."""
    monkeypatch.setattr(cli, "_optional_settings", lambda: None)
    _archive(crf_model, tmp_path / "m0-root" / "m0" / "model.tar.gz", job_name="qs-train-a-20261205-093015")
    _archive(crf_model, tmp_path / "m1-root" / "m1" / "model.tar.gz", job_name="qs-train-b-20261205-093015")
    out = tmp_path / "out"

    result = CliRunner().invoke(
        cli.app,
        [
            "bench",
            "--models", str(tmp_path / "m0-root"),
            "--models", str(tmp_path / "m1-root"),
            "--data", str(tiny_dataset),
            "--out", str(out),
            "--threads", "1",
            "--lengths", "32",
        ],
    )

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == [
        "qs-train-a-20261205-093015.json",
        "qs-train-b-20261205-093015.json",
    ]


def test_cli_bench_rejects_zero_threads(tmp_path):
    result = CliRunner().invoke(
        cli.app,
        ["bench", "--models", str(tmp_path), "--data", str(tmp_path), "--out", str(tmp_path), "--threads", "0"],
    )

    assert result.exit_code == 1
    assert "threads" in result.output


@pytest.mark.mlflow
def test_run_bench_logs_one_mlflow_run_per_model(crf_model, tiny_dataset, tmp_path, monkeypatch):
    from mlflow.tracking import MlflowClient

    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    job = "qs-train-crf-20261205-093015"
    _archive(crf_model, tmp_path / "models" / "m0" / "model.tar.gz", job_name=job)

    bench_run.run_bench([tmp_path / "models"], tiny_dataset, tmp_path / "out", [1], [32], warmup=1, iters=2)

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("qshield-bench")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.run_name == job
    assert runs[0].data.tags["train_job"] == job
    assert runs[0].data.tags["family"] == "crfsuite"
    assert runs[0].data.tags["dataset_version"] == "tiny"
    assert "bench/native/t1/len32/p95_ms" in runs[0].data.metrics


def test_write_model_meta_records_the_training_job(tmp_path, monkeypatch):
    from qshield.train import registry
    from qshield.train.config import load_experiment

    monkeypatch.setenv("QSHIELD_JOB_NAME", "qs-train-crf-20261205-093015")
    model_dir = tmp_path / "model"
    registry.write_model_meta(model_dir, load_experiment(_crf_config(tmp_path)))

    meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
    assert meta["job_name"] == "qs-train-crf-20261205-093015"
    assert bench_run.meta_job_name(meta) == "qs-train-crf-20261205-093015"


@pytest.mark.parametrize("job_name", [None, "", "local"])
def test_meta_job_name_ignores_local_and_empty(job_name):
    assert bench_run.meta_job_name({"job_name": job_name}) is None
    assert bench_run.meta_job_name({}) is None
