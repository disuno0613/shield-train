"""The ``crfsuite`` family (CRF with L-BFGS, and averaged perceptron with ``algorithm='ap'``)."""

from __future__ import annotations

import json
import multiprocessing
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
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
        assert cfg.model["n_jobs"] == 3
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


def _grid_scores(ckpt: Path) -> dict[tuple[float, float], float]:
    """Every grid point's dev/f1_micro, read from its result.json."""
    scores = {}
    for path in (ckpt / "grid").glob("c1=*/result.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        scores[(record["c1"], record["c2"])] = record["dev/f1_micro"]
    return scores


def test_parallel_grid_matches_sequential(tiny_dataset, tmp_path):
    # Wide c1 spread so the dev scores differ between grid points; otherwise the comparison proves little.
    grid = {"c1_grid": [0.001, 1.0], "c2_grid": [0.05]}
    seq_ckpt, par_ckpt = tmp_path / "seq", tmp_path / "par_ckpt"

    crfsuite.fit(load_experiment(_write_grid(tmp_path, "seq", grid)), tiny_dataset, tmp_path / "seq.crfsuite",
                 ckpt_dir=seq_ckpt)
    crfsuite.fit(load_experiment(_write_grid(tmp_path, "par", {**grid, "n_jobs": 2})), tiny_dataset,
                 tmp_path / "par.crfsuite", ckpt_dir=par_ckpt)

    seq_scores, par_scores = _grid_scores(seq_ckpt), _grid_scores(par_ckpt)
    assert len(set(seq_scores.values())) > 1, "the grid must give different dev scores for this test to mean anything"
    assert par_scores == seq_scores
    seq_best = json.loads((seq_ckpt / "grid" / "best.json").read_text(encoding="utf-8"))
    par_best = json.loads((par_ckpt / "grid" / "best.json").read_text(encoding="utf-8"))
    assert (par_best["c1"], par_best["c2"]) == (seq_best["c1"], seq_best["c2"])
    assert par_best["dev/f1_micro"] == seq_best["dev/f1_micro"]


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


def test_killed_fit_without_marker_is_refit(tiny_dataset, tmp_path, fit_counter):
    cfg = load_experiment(_write_grid(tmp_path, "killed", {}))
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "m1.crfsuite", ckpt_dir=ckpt)
    point = ckpt / "grid" / "c1=0.5_c2=0.05"
    (point / "result.json").unlink()
    (point / "model.crfsuite").write_bytes(b"partial model, killed mid-write")

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "m2.crfsuite", ckpt_dir=ckpt)

    assert fit_counter == [0.5]


def test_worker_failure_cancels_queued_fits(tiny_dataset, tmp_path, monkeypatch):
    # Threads stand in for the worker processes, so the test can inject the failure in-process.
    cfg = load_experiment(_write_grid(tmp_path, "fail", {
        "c1_grid": [0.01, 0.1, 0.2, 0.3, 0.4, 0.5], "c2_grid": [0.05], "n_jobs": 2,
    }))
    calls = []

    def failing_point(point):
        calls.append(point.c1)
        if len(calls) == 1:
            raise RuntimeError("worker boom")
        time.sleep(0.3)
        return {}

    monkeypatch.setattr(crfsuite, "_fit_point", failing_point)
    monkeypatch.setattr(crfsuite, "ProcessPoolExecutor",
                        lambda max_workers, mp_context=None: ThreadPoolExecutor(max_workers=max_workers))

    with pytest.raises(RuntimeError, match="worker boom"):
        crfsuite.fit(cfg, tiny_dataset, tmp_path / "m.crfsuite", ckpt_dir=tmp_path / "ckpt")

    assert len(calls) < 6, "queued fits must not run after a worker failure"


def test_changed_train_data_refits(tiny_dataset, tmp_path, fit_counter):
    cfg = load_experiment(_write_grid(tmp_path, "fp_train", {}))
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "a.crfsuite", ckpt_dir=ckpt)
    train_path = tiny_dataset / "train.jsonl"
    original = train_path.read_bytes()
    assert b"joined" in original
    train_path.write_bytes(original.replace(b"joined", b"joins", 1))

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "b.crfsuite", ckpt_dir=ckpt)

    assert len(fit_counter) == 3


def test_changed_gazetteer_refits(tiny_dataset, tmp_path, fit_counter):
    resources = tmp_path / "res"
    shutil.copytree(RESOURCES, resources)
    cfg = load_experiment(_write_grid(tmp_path, "fp_gaz", {"resources_dir": str(resources)}))
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "a.crfsuite", ckpt_dir=ckpt)
    target = next(p for p in sorted(resources.rglob("*.txt")) if p.is_file())
    target.write_text(target.read_text(encoding="utf-8") + "\nзаглушка\n", encoding="utf-8")

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "b.crfsuite", ckpt_dir=ckpt)

    assert len(fit_counter) == 3


def test_features_version_change_refits(tiny_dataset, tmp_path, fit_counter, monkeypatch):
    cfg = load_experiment(_write_grid(tmp_path, "fp_feat", {}))
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "a.crfsuite", ckpt_dir=ckpt)
    monkeypatch.setattr(crfsuite, "FEATURES_VERSION", "2")

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "b.crfsuite", ckpt_dir=ckpt)

    assert len(fit_counter) == 3


def test_n_jobs_change_reuses_checkpoints(tiny_dataset, tmp_path, caplog):
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(load_experiment(_write_grid(tmp_path, "nj1", {})), tiny_dataset, tmp_path / "a.crfsuite",
                 ckpt_dir=ckpt)

    with caplog.at_level("INFO", logger="qshield.train.families.crfsuite"):
        crfsuite.fit(load_experiment(_write_grid(tmp_path, "nj2", {"n_jobs": 2})), tiny_dataset,
                     tmp_path / "b.crfsuite", ckpt_dir=ckpt)

    # Two grid lines and the refit line, all reused.
    assert caplog.text.count("reused") == 3
    assert "time=" not in caplog.text


def test_abort_terminates_real_worker_processes():
    from concurrent.futures import ProcessPoolExecutor

    from tests.train.pool_helpers import hold

    pool = ProcessPoolExecutor(max_workers=2, mp_context=crfsuite._mp_context())
    for _ in range(2):
        pool.submit(hold, 20)
    processes = list(pool._processes.values())
    assert processes, "the pool must have started worker processes for this test to mean anything"

    started = time.monotonic()
    crfsuite._abort_pool(pool)

    assert time.monotonic() - started < 10
    assert not any(proc.is_alive() for proc in processes)


def test_worker_failure_in_real_pool_aborts_promptly(tiny_dataset, tmp_path):
    cfg = load_experiment(_write_grid(tmp_path, "abort", {
        "c1_grid": [0.01, 0.1, 0.2, 0.3], "c2_grid": [0.05], "n_jobs": 2,
    }))
    ckpt = tmp_path / "ckpt"
    (ckpt / "grid").mkdir(parents=True)
    # A file where the first point's directory must go: that worker fails at mkdir, straight away.
    (ckpt / "grid" / "c1=0.01_c2=0.05").write_text("blocks the point's directory", encoding="utf-8")

    started = time.monotonic()
    with pytest.raises(OSError):
        crfsuite.fit(cfg, tiny_dataset, tmp_path / "m.crfsuite", ckpt_dir=ckpt)

    assert time.monotonic() - started < 30
    assert [proc for proc in multiprocessing.active_children() if proc.is_alive()] == []


def test_record_without_fingerprint_is_refit(tiny_dataset, tmp_path, fit_counter):
    cfg = load_experiment(_write_grid(tmp_path, "pre_fix", {}))
    ckpt = tmp_path / "ckpt"
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "a.crfsuite", ckpt_dir=ckpt)
    for path in list((ckpt / "grid").glob("c1=*/result.json")) + [ckpt / "refit" / "result.json"]:
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["fingerprint"]  # what a checkpoint written before fingerprints looks like
        path.write_text(json.dumps(record), encoding="utf-8")

    fit_counter.clear()
    crfsuite.fit(cfg, tiny_dataset, tmp_path / "b.crfsuite", ckpt_dir=ckpt)

    assert len(fit_counter) == 3
