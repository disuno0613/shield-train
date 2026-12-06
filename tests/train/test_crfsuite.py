"""The ``crfsuite`` family (CRF with L-BFGS, and averaged perceptron with ``algorithm='ap'``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from qshield.train import registry, runner
from qshield.train.config import load_experiment
from qshield.train.data import load_split
from qshield.train.families import crfsuite
from qshield.train.features import Gazetteers, sentence_features

REPO = Path(__file__).resolve().parents[2]
RESOURCES = REPO / "resources"
FAMILY = "crfsuite"
MODULE = "qshield.train.families.crfsuite"


@pytest.fixture(autouse=True)
def crfsuite_family(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setitem(registry.FAMILIES, FAMILY, MODULE)


def _write_config(tmp_path: Path, kind: str, **model_overrides) -> Path:
    """A one-value-grid experiment for the tiny dataset, written as YAML. ``kind`` is ``lbfgs`` or ``ap``."""
    model = {"name": kind, "algorithm": kind, "resources_dir": str(RESOURCES)}
    if kind == "lbfgs":
        model.update(c1_grid=[0.1], c2_grid=[0.05], max_iterations=100)
    else:
        model.update(max_iterations=20)
    model.update(model_overrides)
    data = {
        "name": f"{kind}-smoke",
        "family": FAMILY,
        "dataset_version": "tiny",
        "head": "crf",
        "model": model,
        "train": {},
        "job": {"instance_types": ["ml.c7i.4xlarge"]},
    }
    path = tmp_path / f"{kind}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_crf_learns_tiny(tiny_dataset, tmp_path):
    config = _write_config(tmp_path, "lbfgs")

    metrics = runner.run_training(config, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")

    assert metrics["dev/f1_micro"] > 0
    assert (tmp_path / "model" / "crf.crfsuite").is_file()


def test_perceptron_learns_tiny(tiny_dataset, tmp_path):
    config = _write_config(tmp_path, "ap")

    metrics = runner.run_training(config, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")

    assert metrics["dev/f1_micro"] > 0


def test_crf_predictor_roundtrip(tiny_dataset, tmp_path):
    config = _write_config(tmp_path, "lbfgs")
    model_dir = tmp_path / "model"
    runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    cfg = load_experiment(config)
    in_memory = crfsuite.fit(cfg, tiny_dataset, tmp_path / "memory.crfsuite")
    gaz = Gazetteers.load(RESOURCES)
    dev_tokens = [ex.tokens for ex in load_split(tiny_dataset, "dev")]
    expected = [in_memory.predict_single(sentence_features(tokens, gaz)) for tokens in dev_tokens]

    assert registry.load_predictor(model_dir).predict(dev_tokens) == expected


def test_predict_empty_tokens(tiny_dataset, tmp_path):
    config = _write_config(tmp_path, "lbfgs")
    model_dir = tmp_path / "model"
    runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")

    predictor = registry.load_predictor(model_dir)

    assert predictor.predict([[]]) == [[]]
    assert predictor.predict([[], ["Иван"], []])[0] == []
    assert predictor.predict([]) == []


def test_unknown_algorithm_is_rejected(tiny_dataset, tmp_path):
    config = _write_config(tmp_path, "lbfgs", algorithm="l2sgd")

    with pytest.raises(ValueError, match="algorithm"):
        runner.run_training(config, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")


@pytest.mark.parametrize("name", ["crf", "perceptron"])
def test_shipped_configs_are_valid(name):
    cfg = load_experiment(REPO / "configs" / "experiments" / "round1" / f"{name}.yaml")

    assert cfg.family == FAMILY
    assert cfg.dataset_version == "v1"
    assert cfg.job.instance_types == ["ml.c7i.4xlarge"]
    if name == "crf":
        assert cfg.model["algorithm"] == "lbfgs"
    else:
        assert cfg.model["algorithm"] == "ap"
