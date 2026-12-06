"""``run_training``, the predictor contract and MLflow run persistence. The family is ``tests.train.fake_family``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from qshield import tracking
from qshield.train import registry, runner
from tests.train import fake_family as fake_module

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


def _experiment(client: MlflowClient, uri: str) -> list:
    experiment = client.get_experiment_by_name("qshield-ner")
    return [] if experiment is None else client.search_runs([experiment.experiment_id])


@pytest.mark.mlflow
def test_unready_server_trains_without_mlflow(tiny_dataset, config, tmp_path, monkeypatch):
    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(tracking, "unready_status", lambda uri, session: "Stopped")
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"

    metrics = runner.run_training(config, tiny_dataset, model_dir, ckpt_dir)

    assert metrics["dev/f1_micro"] == 1.0
    assert (model_dir / "metrics.json").is_file()
    assert (model_dir / "confusion.json").is_file()
    assert not (ckpt_dir / "mlflow_run_id").exists()
    assert _experiment(MlflowClient(tracking_uri=uri), uri) == []


@pytest.mark.mlflow
def test_metric_logging_failure_keeps_model_outputs(tiny_dataset, config, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")

    def unreachable(self, *args, **kwargs):
        raise ConnectionError("tracking server unreachable")

    monkeypatch.setattr(tracking.ActiveRun, "log_metrics", unreachable)
    model_dir = tmp_path / "model"

    metrics = runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    assert metrics["dev/f1_micro"] == 1.0
    assert (model_dir / "metrics.json").is_file()
    assert (model_dir / "confusion.json").is_file()


@pytest.mark.mlflow
def test_run_start_failure_still_trains(tiny_dataset, config, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")

    def unreachable(*args, **kwargs):
        raise ConnectionError("tracking server unreachable")

    monkeypatch.setattr(tracking, "start_run", unreachable)
    model_dir = tmp_path / "model"

    metrics = runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    assert metrics["dev/f1_micro"] == 1.0
    assert (model_dir / "metrics.json").is_file()


@pytest.mark.mlflow
def test_run_close_failure_keeps_metrics(tiny_dataset, config, tmp_path, monkeypatch):
    from mlflow.tracking import MlflowClient as Client

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")

    def unreachable(self, *args, **kwargs):
        raise ConnectionError("tracking server unreachable")

    monkeypatch.setattr(Client, "set_terminated", unreachable)
    model_dir = tmp_path / "model"

    metrics = runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    assert metrics["dev/f1_micro"] == 1.0
    assert (model_dir / "metrics.json").is_file()


@pytest.mark.mlflow
def test_training_failure_propagates_and_resume_reuses_run(tiny_dataset, config, tmp_path, monkeypatch):
    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    original_train = fake_module.train
    calls = {"n": 0}

    def interrupted_once(cfg, data_root, model_dir, ckpt_dir):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("spot interruption")
        original_train(cfg, data_root, model_dir, ckpt_dir)

    monkeypatch.setattr(fake_module, "train", interrupted_once)
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"

    with pytest.raises(RuntimeError, match="spot interruption"):
        runner.run_training(config, tiny_dataset, model_dir, ckpt_dir)
    first_id = (ckpt_dir / "mlflow_run_id").read_text(encoding="utf-8").strip()
    assert MlflowClient(tracking_uri=uri).get_run(first_id).info.status == "FAILED"

    runner.run_training(config, tiny_dataset, model_dir, ckpt_dir)

    runs = _experiment(MlflowClient(tracking_uri=uri), uri)
    assert [r.info.run_id for r in runs] == [first_id]
    assert runs[0].info.status == "FINISHED"


@pytest.mark.mlflow
def test_stale_stored_run_id_starts_a_fresh_run(tiny_dataset, config, tmp_path, monkeypatch):
    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "mlflow_run_id").write_text("0" * 32, encoding="utf-8")

    runner.run_training(config, tiny_dataset, tmp_path / "model", ckpt_dir)

    runs = _experiment(MlflowClient(tracking_uri=uri), uri)
    assert len(runs) == 1
    assert (ckpt_dir / "mlflow_run_id").read_text(encoding="utf-8").strip() == runs[0].info.run_id
