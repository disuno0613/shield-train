"""The ``crfsuite`` family (CRF with L-BFGS, and averaged perceptron with ``algorithm='ap'``)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qshield.cli import app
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
    if name == "crf":
        assert cfg.job.instance_types == ["ml.c7i.8xlarge"]
        assert cfg.model["algorithm"] == "lbfgs"
        assert cfg.model["n_jobs"] == 9
    else:
        assert cfg.job.instance_types == ["ml.c7i.4xlarge"]
        assert cfg.model["algorithm"] == "ap"
        assert "n_jobs" not in cfg.model



def _write_grid(tmp_path: Path, name: str, model_overrides: dict) -> Path:
    """A two-point grid for the tiny dataset, so the parallel and resume paths see more than one fit."""
    model = {"name": "crf", "algorithm": "lbfgs", "resources_dir": str(RESOURCES),
             "c1_grid": [0.1, 0.5], "c2_grid": [0.05], "max_iterations": 100}
    model.update(model_overrides)
    data = {"name": name, "family": FAMILY, "dataset_version": "tiny", "head": "crf", "model": model,
            "train": {}, "job": {"instance_types": ["ml.c7i.4xlarge"]}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def fit_counter(monkeypatch):
    """Counts the CRF fits made in this process (grid points and refit)."""
    calls = []
    original = crfsuite._new_crf

    def counting(*args, **kwargs):
        crf = original(*args, **kwargs)
        if args[0] == "lbfgs":
            fitted = crf.fit

            def tracked(X, y, *a, **kw):
                calls.append(kwargs.get("c1"))
                return fitted(X, y, *a, **kw)

            crf.fit = tracked
        return crf

    monkeypatch.setattr(crfsuite, "_new_crf", counting)
    return calls


def test_parallel_grid_selects_same_pair_as_sequential(tiny_dataset, tmp_path):
    config = _write_grid(tmp_path, "par", {})
    cfg = load_experiment(config)
    seq_ckpt, par_ckpt = tmp_path / "seq", tmp_path / "par_ckpt"

    crfsuite.fit(cfg, tiny_dataset, tmp_path / "seq.crfsuite", ckpt_dir=seq_ckpt)
    par_cfg = load_experiment(_write_grid(tmp_path, "par2", {"n_jobs": 2}))
    crfsuite.fit(par_cfg, tiny_dataset, tmp_path / "par.crfsuite", ckpt_dir=par_ckpt)

    seq_best = json.loads((seq_ckpt / "grid" / "best.json").read_text(encoding="utf-8"))
    par_best = json.loads((par_ckpt / "grid" / "best.json").read_text(encoding="utf-8"))
    assert (par_best["c1"], par_best["c2"]) == (seq_best["c1"], seq_best["c2"])
    assert par_best["dev/f1_micro"] == seq_best["dev/f1_micro"]
    for c1 in (0.1, 0.5):
        seq = json.loads((seq_ckpt / "grid" / f"c1={c1}_c2=0.05" / "result.json").read_text(encoding="utf-8"))
        par = json.loads((par_ckpt / "grid" / f"c1={c1}_c2=0.05" / "result.json").read_text(encoding="utf-8"))
        assert par["dev/f1_micro"] == seq["dev/f1_micro"]


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "4"])
def test_n_jobs_must_be_positive_int(tiny_dataset, tmp_path, bad):
    cfg = load_experiment(_write_grid(tmp_path, "bad", {"n_jobs": bad}))

    with pytest.raises(ValueError, match="n_jobs"):
        crfsuite.fit(cfg, tiny_dataset, tmp_path / "m.crfsuite", ckpt_dir=tmp_path / "ckpt")


def test_resume_skips_completed_fits(tiny_dataset, tmp_path, fit_counter):
    config = _write_grid(tmp_path, "resume", {})
    cfg = load_experiment(config)
    ckpt = tmp_path / "ckpt"

    crfsuite.fit(cfg, tiny_dataset, tmp_path / "m1.crfsuite", ckpt_dir=ckpt)
    assert len(fit_counter) == 3  # two grid points and the refit

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "m2.crfsuite", ckpt_dir=ckpt)

    assert fit_counter == []
    assert (tmp_path / "m2.crfsuite").read_bytes() == (tmp_path / "m1.crfsuite").read_bytes()


def test_resume_refits_only_missing_grid_point(tiny_dataset, tmp_path, fit_counter):
    cfg = load_experiment(_write_grid(tmp_path, "partial", {}))
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "m1.crfsuite", ckpt_dir=ckpt)
    (ckpt / "grid" / "c1=0.5_c2=0.05" / "result.json").unlink()  # an unfinished fit has no marker

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "m2.crfsuite", ckpt_dir=ckpt)

    assert fit_counter == [0.5]


def test_changed_config_does_not_reuse_stale_results(tiny_dataset, tmp_path, fit_counter):
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(load_experiment(_write_grid(tmp_path, "a", {})), tiny_dataset, tmp_path / "a.crfsuite",
                 ckpt_dir=ckpt)

    fit_counter.clear()
    changed = load_experiment(_write_grid(tmp_path, "b", {"max_iterations": 90}))
    crfsuite.fit(changed, tiny_dataset, tmp_path / "b.crfsuite", ckpt_dir=ckpt)

    assert len(fit_counter) == 3


def test_progress_lines_are_logged(tiny_dataset, tmp_path, caplog):
    cfg = load_experiment(_write_grid(tmp_path, "log", {}))

    with caplog.at_level("INFO", logger="qshield.train.families.crfsuite"):
        crfsuite.fit(cfg, tiny_dataset, tmp_path / "m.crfsuite", ckpt_dir=tmp_path / "ckpt")

    text = caplog.text
    assert "[crf] fit 1/2 c1=0.1 c2=0.05" in text
    assert "[crf] fit 2/2 c1=0.5 c2=0.05" in text
    assert "[crf] refit start c1=" in text
    assert "[crf] refit done" in text


@pytest.fixture
def restore_qshield_logger():
    """``qshield train`` attaches a stdout handler to the ``qshield`` logger; remove it after the test."""
    logger = logging.getLogger("qshield")
    handlers, level = list(logger.handlers), logger.level
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)


def test_cli_train_prints_progress_lines(tiny_dataset, tmp_path, restore_qshield_logger):
    config = _write_grid(tmp_path, "cli", {})

    result = CliRunner().invoke(app, [
        "train", str(config), "--data", str(tiny_dataset), "--out", str(tmp_path / "model"),
        "--checkpoints", str(tmp_path / "ckpt"),
    ])

    assert result.exit_code == 0, result.output
    assert "[crf] fit 1/2 c1=0.1 c2=0.05" in result.output
    assert "[crf] fit 2/2 c1=0.5 c2=0.05" in result.output
    assert "[crf] refit done" in result.output
