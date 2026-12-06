"""The ``crfsuite`` family: a linear-chain CRF or an averaged perceptron, both from sklearn-crfsuite.

``model.algorithm`` is ``lbfgs`` (CRF) or ``ap`` (averaged perceptron). The CRF grid searches ``c1_grid`` x
``c2_grid`` and keeps the pair with the best ``dev/f1_micro``, then refits on train with that pair. The perceptron has
no grid. The model is saved as ``model_dir/crf.crfsuite``.

``model.resources_dir`` (default ``resources``, relative to the working directory) holds the gazetteers.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

from sklearn_crfsuite import CRF

from qshield.data.schema import Example
from qshield.eval.metrics import split_metrics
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

logger = logging.getLogger(__name__)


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


def _new_crf(algorithm: str, max_iterations: int, c1: float | None = None, c2: float | None = None,
             model_filename: str | None = None) -> CRF:
    if algorithm == "lbfgs":
        return CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations, model_filename=model_filename)
    return CRF(algorithm="ap", max_iterations=max_iterations, model_filename=model_filename)


def _dev_f1(crf: CRF, dev: list[Example], dev_features: list[list[dict[str, object]]]) -> float:
    pred = [crf.predict_single(feats) if feats else [] for feats in dev_features]
    return split_metrics(DEV_SPLIT, dev, pred).get(f"{DEV_SPLIT}/f1_micro", 0.0)


def fit(cfg: ExperimentConfig, data_root: Path, model_path: Path) -> CRF:
    """Train on ``train``, choosing the CRF (c1, c2) pair on ``dev``, and save the model to ``model_path``.

    Returns the fitted model in memory. Its saved file has the same weights, so ``load`` reproduces its predictions.
    """
    model = cfg.model
    algorithm = _algorithm(model)
    max_iterations = int(model.get("max_iterations", DEFAULT_ITERATIONS[algorithm]))
    gaz = Gazetteers.load(Path(model.get("resources_dir", DEFAULT_RESOURCES)))

    train = load_split(data_root, TRAIN_SPLIT)
    x_train = [sentence_features(ex.tokens, gaz) for ex in train]
    y_train = [ex.tags for ex in train]

    if algorithm == "ap":
        crf = _new_crf("ap", max_iterations, model_filename=str(model_path))
        return crf.fit(x_train, y_train)

    dev = load_split(data_root, DEV_SPLIT)
    x_dev = [sentence_features(ex.tokens, gaz) for ex in dev]
    c1_grid = _grid(model, "c1_grid", DEFAULT_C1)
    c2_grid = _grid(model, "c2_grid", DEFAULT_C2)

    best: tuple[float, float, float] | None = None
    for c1, c2 in itertools.product(c1_grid, c2_grid):
        crf = _new_crf("lbfgs", max_iterations, c1=c1, c2=c2).fit(x_train, y_train)
        f1 = _dev_f1(crf, dev, x_dev)
        logger.info("crf grid c1=%s c2=%s dev/f1_micro=%.4f", c1, c2, f1)
        if best is None or f1 > best[0]:
            best = (f1, c1, c2)

    assert best is not None  # the grids are non-empty
    _, c1, c2 = best
    logger.info("crf refit on train with c1=%s c2=%s", c1, c2)
    return _new_crf("lbfgs", max_iterations, c1=c1, c2=c2, model_filename=str(model_path)).fit(x_train, y_train)


def train(cfg: ExperimentConfig, data_root: Path, model_dir: Path, ckpt_dir: Path) -> None:
    """Train and save ``model_dir/crf.crfsuite``. A CRF run is short, so it has no step checkpoints in ``ckpt_dir``."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fit(cfg, Path(data_root), model_dir / MODEL_FILE)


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
