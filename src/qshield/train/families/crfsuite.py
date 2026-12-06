"""The ``crfsuite`` family: a linear-chain CRF or an averaged perceptron, both from sklearn-crfsuite.

``model.algorithm`` is ``lbfgs`` (CRF) or ``ap`` (averaged perceptron). The CRF grid searches ``c1_grid`` x
``c2_grid`` and keeps the pair with the best ``dev/f1_micro`` (ties go to the earlier grid point), then refits on train
with that pair. The perceptron has no grid. The model is saved as ``model_dir/crf.crfsuite``.

``model.n_jobs`` (default 1) fits grid points in parallel worker processes (forkserver, else spawn). The selected pair
does not depend on it. On a worker failure, queued fits are cancelled and the error is re-raised.

Checkpoints (``ckpt_dir``, optional): every grid fit writes ``grid/c1=..._c2=.../model.crfsuite`` and then
``result.json``. The JSON is written last, so it marks a finished fit. A result is reused only when its fingerprint and
its c1, c2, max_iterations and seed match. The fingerprint covers every input the fit depends on (see ``_fingerprint``),
so a changed split, gazetteer, feature code or algorithm setting refits. ``n_jobs`` and the grid lists are not part of
it. The refit writes ``refit/`` the same way. ``model.resources_dir`` (default ``resources``, relative to the working
directory) holds the gazetteers.

Note (pre-existing, unchanged): CRF training uses only ``ex.tags`` and ignores ``annotated_labels`` partial sets. The
builder's prefilter (ruling R27) removes the sentences where this would matter.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn_crfsuite import CRF

from qshield.data.schema import Example
from qshield.eval.metrics import split_metrics
from qshield.train import features as features_module
from qshield.train import registry
from qshield.train.config import ExperimentConfig
from qshield.train.data import load_split
from qshield.train.features import Gazetteers, sentence_features

MODEL_FILE = "crf.crfsuite"
ALGORITHMS: tuple[str, ...] = ("lbfgs", "ap")
DEFAULT_C1: tuple[float, ...] = (0.05, 0.1, 0.25)
DEFAULT_C2: tuple[float, ...] = (0.01, 0.05, 0.1)
DEFAULT_ITERATIONS: dict[str, int] = {"lbfgs": 200, "ap": 50}
DEFAULT_RESOURCES = "resources"
DEV_SPLIT = "dev"
TRAIN_SPLIT = "train"
GRID_DIR = "grid"
REFIT_DIR = "refit"
GRID_MODEL = "model.crfsuite"
RESULT_FILE = "result.json"
BEST_FILE = "best.json"
# Bump when the meaning of the features changes without a change to features.py's bytes.
FEATURES_VERSION = "1"
# Model keys that only choose grid points or set parallelism; they do not change any single fit.
FINGERPRINT_EXCLUDED: frozenset[str] = frozenset({"n_jobs", "c1_grid", "c2_grid"})

logger = logging.getLogger(__name__)


def _say(message: str) -> None:
    """A progress line through the module logger. With no logging configured (a plain script or a test without a
    handler) it is also printed and flushed to stdout, so the line is never lost."""
    logger.info(message)
    if not logger.hasHandlers():
        print(message, flush=True)


def _algorithm(model: dict[str, Any]) -> str:
    algorithm = model.get("algorithm", "lbfgs")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"model.algorithm must be one of {list(ALGORITHMS)}, got {algorithm!r}")
    return algorithm


def _grid(model: dict[str, Any], key: str, default: tuple[float, ...]) -> list[float]:
    values = list(model.get(key, default))
    if not values:
        raise ValueError(f"model.{key} must not be empty")
    return values


def _n_jobs(model: dict[str, Any]) -> int:
    value = model.get("n_jobs", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"model.n_jobs must be an integer >= 1, got {value!r}")
    return value


def _new_crf(algorithm: str, max_iterations: int, c1: float | None = None, c2: float | None = None,
             model_filename: str | None = None) -> CRF:
    if algorithm == "lbfgs":
        return CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations, model_filename=model_filename)
    return CRF(algorithm="ap", max_iterations=max_iterations, model_filename=model_filename)


def _dev_f1(crf: CRF, dev: list[Example], dev_features: list[list[dict[str, object]]]) -> float:
    pred = [crf.predict_single(feats) if feats else [] for feats in dev_features]
    return split_metrics(DEV_SPLIT, dev, pred).get(f"{DEV_SPLIT}/f1_micro", 0.0)


def _fingerprint(model: dict[str, Any], data_root: Path, resources: str, algorithm: str,
                 max_iterations: int) -> str:
    """Hash of every input a grid fit depends on. A stored result is reused only when this matches.

    Covers: ``FEATURES_VERSION`` and the source bytes of ``features.py``; ``algorithm``, ``max_iterations`` and the
    model keys except ``FINGERPRINT_EXCLUDED``; for train and dev, the file bytes, the example count and the label set;
    every file under ``resources_dir`` (its relative path and bytes).
    """
    h = hashlib.sha256()
    h.update(f"features_version={FEATURES_VERSION}\n".encode())
    h.update(hashlib.sha256(Path(features_module.__file__).read_bytes()).digest())
    settings = {
        "algorithm": algorithm,
        "max_iterations": max_iterations,
        "model": {k: v for k, v in model.items() if k not in FINGERPRINT_EXCLUDED},
    }
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    for split in (TRAIN_SPLIT, DEV_SPLIT):
        examples = load_split(data_root, split)
        labels = sorted({tag for ex in examples for tag in ex.tags})
        h.update(f"{split} n={len(examples)} labels={labels}\n".encode())
        h.update(hashlib.sha256((data_root / f"{split}.jsonl").read_bytes()).digest())
    root = Path(resources)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _peak_rss_mb() -> float | None:
    """Peak resident memory of this process so far, in MB. None where the ``resource`` module is missing (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":  # macOS reports bytes; Linux reports kilobytes
        return round(peak / (1024 * 1024), 1)
    return round(peak / 1024, 1)


def _mp_context():
    """forkserver where available, else spawn. The parent runs MLflow threads, so a plain fork is unsafe."""
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")


ABORT_GRACE_S = 5.0


def _abort_pool(pool: ProcessPoolExecutor) -> None:
    """Stop the grid pool after a failure. Queued fits are cancelled. Running worker processes are terminated, and
    killed if they survive ``ABORT_GRACE_S``. Without this, the interpreter's exit hook joins the workers, so the
    process stays alive until every running fit finishes (hours, on a failed job).

    A terminated fit can leave a model file without ``result.json`` (the marker is written last, atomically). The next
    run refits that point. A half-written ``result.json.tmp`` is ignored and overwritten.
    """
    # Read the workers first: shutdown() clears the pool's process table.
    processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for proc in processes:
        if proc.is_alive():
            proc.terminate()
    for proc in processes:
        proc.join(ABORT_GRACE_S)
        if proc.is_alive():
            proc.kill()
            proc.join(ABORT_GRACE_S)


def _write_json_atomic(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _load_result(directory: Path, params: dict[str, Any]) -> dict[str, Any] | None:
    """The record in ``directory`` when it was fully written and its params equal ``params``, else None."""
    path = directory / RESULT_FILE
    if not path.is_file() or not (directory / GRID_MODEL).is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    for key, value in params.items():
        if record.get(key) != value:
            return None
    return record


@dataclass(frozen=True)
class _Point:
    """One grid fit. Plain fields, so it pickles for a worker process."""

    data_root: str
    resources_dir: str
    c1: float
    c2: float
    max_iterations: int
    seed: int
    fingerprint: str
    ckpt_dir: str | None


def _point_params(point: _Point) -> dict[str, Any]:
    return {
        "c1": point.c1,
        "c2": point.c2,
        "max_iterations": point.max_iterations,
        "seed": point.seed,
        "fingerprint": point.fingerprint,
    }


def _fit_point(point: _Point) -> dict[str, Any]:
    """Fit one grid point on train and score it on dev. Writes its checkpoint when ``ckpt_dir`` is set, and reuses
    a finished checkpoint. Runs in the parent or in a worker process."""
    directory = None
    if point.ckpt_dir is not None:
        directory = Path(point.ckpt_dir) / GRID_DIR / f"c1={point.c1}_c2={point.c2}"
        cached = _load_result(directory, _point_params(point))
        if cached is not None:
            return {**cached, "reused": True}

    data_root = Path(point.data_root)
    gaz = Gazetteers.load(Path(point.resources_dir))
    train = load_split(data_root, TRAIN_SPLIT)
    dev = load_split(data_root, DEV_SPLIT)
    x_train = [sentence_features(ex.tokens, gaz) for ex in train]
    x_dev = [sentence_features(ex.tokens, gaz) for ex in dev]

    started = time.monotonic()
    model_path = None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / GRID_MODEL
    crf = _new_crf("lbfgs", point.max_iterations, c1=point.c1, c2=point.c2,
                   model_filename=None if model_path is None else str(model_path))
    crf.fit(x_train, [ex.tags for ex in train])
    record = {
        **_point_params(point),
        "dev/f1_micro": _dev_f1(crf, dev, x_dev),
        "fit_seconds": round(time.monotonic() - started, 3),
        "iterations": len(crf.training_log_.iterations) if crf.training_log_ is not None else None,
        "peak_rss_mb": _peak_rss_mb(),
    }
    if directory is not None:
        # result.json is written last: it is the marker that the model file is complete.
        _write_json_atomic(directory / RESULT_FILE, record)
    return {**record, "reused": False}


def _progress(done: int, total: int, record: dict[str, Any]) -> None:
    tag = "reused" if record["reused"] else f"time={record['fit_seconds']:.0f}s"
    rss = record.get("peak_rss_mb")
    rss_text = "n/a" if rss is None else f"{rss:.0f}MB"
    _say(
        f"[crf] fit {done}/{total} c1={record['c1']} c2={record['c2']} "
        f"dev_f1={record['dev/f1_micro']:.4f} iters={record['iterations']} {tag} peak_rss={rss_text}"
    )


def fit(cfg: ExperimentConfig, data_root: Path, model_path: Path, ckpt_dir: Path | None = None) -> CRF:
    """Train on ``train``, choosing the CRF (c1, c2) pair on ``dev``, and save the model to ``model_path``.

    With ``ckpt_dir``, finished grid fits and the refit are checkpointed and reused on a rerun, when their fingerprint
    matches. Returns the fitted model in memory. Its saved file has the same weights, so ``load`` reproduces its
    predictions.
    """
    model = cfg.model
    algorithm = _algorithm(model)
    max_iterations = int(model.get("max_iterations", DEFAULT_ITERATIONS[algorithm]))
    resources = str(model.get("resources_dir", DEFAULT_RESOURCES))
    gaz = Gazetteers.load(Path(resources))
    data_root = Path(data_root)

    if algorithm == "ap":
        train = load_split(data_root, TRAIN_SPLIT)
        x_train = [sentence_features(ex.tokens, gaz) for ex in train]
        crf = _new_crf("ap", max_iterations, model_filename=str(model_path))
        return crf.fit(x_train, [ex.tags for ex in train])

    c1_grid = _grid(model, "c1_grid", DEFAULT_C1)
    c2_grid = _grid(model, "c2_grid", DEFAULT_C2)
    n_jobs = _n_jobs(model)
    fingerprint = _fingerprint(model, data_root, resources, algorithm, max_iterations)
    ckpt = None if ckpt_dir is None else str(ckpt_dir)
    points = [
        _Point(str(data_root), resources, c1, c2, max_iterations, cfg.seed, fingerprint, ckpt)
        for c1, c2 in itertools.product(c1_grid, c2_grid)
    ]
    total = len(points)

    records: list[dict[str, Any]] = [{}] * total
    if n_jobs == 1 or total == 1:
        for index, point in enumerate(points):
            records[index] = _fit_point(point)
            _progress(index + 1, total, records[index])
    else:
        pool = ProcessPoolExecutor(max_workers=min(n_jobs, total), mp_context=_mp_context())
        try:
            futures = {pool.submit(_fit_point, point): index for index, point in enumerate(points)}
            for done, future in enumerate(as_completed(futures), start=1):
                index = futures[future]
                records[index] = future.result()
                _progress(done, total, records[index])
        except BaseException:
            _abort_pool(pool)
            raise
        pool.shutdown(wait=True)

    # Ties keep the earlier grid point, whatever the completion order was.
    best = records[0]
    for record in records[1:]:
        if record["dev/f1_micro"] > best["dev/f1_micro"]:
            best = record
    c1, c2 = best["c1"], best["c2"]
    if ckpt is not None:
        _write_json_atomic(Path(ckpt) / GRID_DIR / BEST_FILE, {
            "c1": c1, "c2": c2, "dev/f1_micro": best["dev/f1_micro"],
            "max_iterations": max_iterations, "seed": cfg.seed, "fingerprint": fingerprint,
        })
    return _refit(cfg, data_root, model_path, gaz, c1, c2, max_iterations, fingerprint, ckpt)


def _refit(cfg: ExperimentConfig, data_root: Path, model_path: Path, gaz: Gazetteers, c1: float, c2: float,
           max_iterations: int, fingerprint: str, ckpt: str | None) -> CRF:
    params = {"c1": c1, "c2": c2, "max_iterations": max_iterations, "seed": cfg.seed, "fingerprint": fingerprint}
    refit_dir = None if ckpt is None else Path(ckpt) / REFIT_DIR
    _say(f"[crf] refit start c1={c1} c2={c2}")
    if refit_dir is not None:
        cached = _load_result(refit_dir, params)
        if cached is not None:
            _copy_atomic(refit_dir / GRID_MODEL, model_path)
            _say(f"[crf] refit reused from checkpoint c1={c1} c2={c2}")
            return CRF(model_filename=str(model_path))

    train = load_split(data_root, TRAIN_SPLIT)
    x_train = [sentence_features(ex.tokens, gaz) for ex in train]
    started = time.monotonic()
    fit_path = model_path if refit_dir is None else _prepare(refit_dir) / GRID_MODEL
    crf = _new_crf("lbfgs", max_iterations, c1=c1, c2=c2, model_filename=str(fit_path))
    crf.fit(x_train, [ex.tags for ex in train])
    seconds = time.monotonic() - started
    if refit_dir is not None:
        _write_json_atomic(refit_dir / RESULT_FILE, {**params, "fit_seconds": round(seconds, 3)})
        _copy_atomic(refit_dir / GRID_MODEL, model_path)
    _say(f"[crf] refit done c1={c1} c2={c2} time={seconds:.0f}s")
    return crf


def _prepare(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def train(cfg: ExperimentConfig, data_root: Path, model_dir: Path, ckpt_dir: Path) -> None:
    """Train and save ``model_dir/crf.crfsuite``. Grid fits and the refit are checkpointed in ``ckpt_dir``."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fit(cfg, Path(data_root), model_dir / MODEL_FILE, ckpt_dir=Path(ckpt_dir))


class CrfPredictor:
    """Tags pre-tokenised sentences with a saved model. Empty token lists give ``[]``."""

    def __init__(self, crf: CRF, gaz: Gazetteers) -> None:
        self._crf = crf
        self._gaz = gaz

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        return [
            self._crf.predict_single(sentence_features(tokens, self._gaz)) if tokens else []
            for tokens in batch
        ]


def load(model_dir: Path) -> CrfPredictor:
    """Open ``model_dir/crf.crfsuite``. Gazetteers come from the ``resources_dir`` recorded in the model meta."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
    resources = Path(meta["config"]["model"].get("resources_dir", DEFAULT_RESOURCES))
    crf = CRF(model_filename=str(model_dir / MODEL_FILE))
    return CrfPredictor(crf, Gazetteers.load(resources))
