"""``run_training``, the predictor contract and MLflow run persistence. The family is ``tests.train.fake_family``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from qshield.train import registry, runner

FAMILY = "fake"
MODULE = "tests.train.fake_family"
EXPERIMENT_YAML = """\
name: fake-smoke
family: fake
dataset_version: tiny
model: {name: fake}
train: {epochs: 1}
job:
  instance_types: [ml.g6.xlarge]
"""


@pytest.fixture(autouse=True)
def fake_family(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setitem(registry.FAMILIES, FAMILY, MODULE)


@pytest.fixture
def config(tmp_path) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(EXPERIMENT_YAML, encoding="utf-8")
    return path


def test_run_training_writes_metrics(tiny_dataset, config, tmp_path):
    model_dir = tmp_path / "model"
    runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dev/f1_micro"] == 1.0
    assert "test_realistic/f1_micro" in metrics
    assert "dev/pipe_f1_micro_nounion" in metrics
    assert not any(key.startswith("train/") for key in metrics)
    confusion = json.loads((model_dir / "confusion.json").read_text(encoding="utf-8"))
    assert "dev" in confusion and "train" not in confusion


def test_load_predictor_rejects_other_tags(tiny_dataset, config, tmp_path):
    model_dir = tmp_path / "model"
    runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")
    meta_path = model_dir / "qshield_model.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["tags"] = meta["tags"][:-1]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError):
        registry.load_predictor(model_dir)


def test_predict_empty_tokens(tiny_dataset, config, tmp_path):
    model_dir = tmp_path / "model"
    runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    assert registry.load_predictor(model_dir).predict([[]]) == [[]]


@pytest.mark.mlflow
def test_resume_reuses_mlflow_run(tiny_dataset, config, tmp_path, monkeypatch):
    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"

    runner.run_training(config, tiny_dataset, model_dir, ckpt_dir)
    runner.run_training(config, tiny_dataset, model_dir, ckpt_dir)

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("qshield-ner")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert (ckpt_dir / "mlflow_run_id").read_text(encoding="utf-8").strip() == runs[0].info.run_id


@pytest.mark.mlflow
def test_mlflow_run_logs_metrics_without_train_keys(tiny_dataset, config, tmp_path, monkeypatch):
    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    runner.run_training(config, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")

    client = MlflowClient(tracking_uri=uri)
    run = client.search_runs([client.get_experiment_by_name("qshield-ner").experiment_id])[0]
    assert run.data.metrics["dev/f1_micro"] == 1.0
    assert not any(key.startswith("train/") for key in run.data.metrics)
    assert run.data.tags["family"] == FAMILY
    assert run.data.tags["dataset_version"] == "tiny"
    assert run.data.tags["round"] == "1"
    assert run.data.tags["head"] == "softmax"
    assert run.data.tags["model_name"] == "fake"
