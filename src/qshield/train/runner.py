"""Train one experiment, predict its splits, score them and log the run to MLflow.

The MLflow run id is stored in ``ckpt_dir/mlflow_run_id`` before training starts, so a restarted job (a spot
interruption) resumes from the checkpoints and logs into the same run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from qshield import tracking
from qshield.aws.settings import AwsSettings
from qshield.data.schema import Example
from qshield.eval.metrics import split_metrics
from qshield.eval.pipeline import pipeline_metrics
from qshield.train import registry
from qshield.train.config import ExperimentConfig, apply_overrides, load_experiment
from qshield.train.data import list_splits, load_split

EXPERIMENT = "qshield-ner"
BATCH_SIZE = 64
TRAIN_SPLIT = "train"
RUN_ID_FILE = "mlflow_run_id"
METRICS_FILE = "metrics.json"
CONFUSION_FILE = "confusion.json"

logger = logging.getLogger(__name__)


def run_training(
    cfg_path: str | Path,
    data_root: str | Path,
    model_dir: str | Path,
    ckpt_dir: str | Path,
    *,
    settings: AwsSettings | None = None,
    dataset_version: str | None = None,
    epochs: int | None = None,
) -> dict[str, float]:
    """Train the experiment in ``cfg_path`` and return the metrics written to ``model_dir/metrics.json``.

    ``dataset_version`` and ``epochs`` replace the config's values. The launcher passes them as flags, because the
    image holds its own copy of the config. ``train/`` metrics are never computed or logged: the train split is not
    scored. The MLflow URI comes from ``tracking.tracking_uri(settings)``; with no URI nothing is logged.
    """
    cfg = apply_overrides(load_experiment(cfg_path), dataset_version=dataset_version, epochs=epochs)
    data_root, model_dir, ckpt_dir = Path(data_root), Path(model_dir), Path(ckpt_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_id_path = ckpt_dir / RUN_ID_FILE
    stored = run_id_path.read_text(encoding="utf-8").strip() if run_id_path.is_file() else None

    # Tracking is best effort: an unready or failing MLflow server never stops training or loses its outputs.
    # Errors from training itself propagate, and the MLflow run is then marked FAILED.
    run_cm, run = _open_run(cfg, _usable_uri(settings), stored)
    try:
        if run is not None and run.run_id != stored:
            run_id_path.write_text(run.run_id, encoding="utf-8")

        registry.family_module(cfg.family).train(cfg, data_root, model_dir, ckpt_dir)
        registry.write_model_meta(model_dir, cfg)
        metrics, confusion = _evaluate(data_root, registry.load_predictor(model_dir))
        extra_path = model_dir / registry.TRAIN_METRICS_FILE
        if extra_path.is_file():
            metrics.update(json.loads(extra_path.read_text(encoding="utf-8")))

        (model_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        (model_dir / CONFUSION_FILE).write_text(json.dumps(confusion, indent=2, sort_keys=True), encoding="utf-8")
        if run is not None:
            _log_outputs(run, metrics, model_dir / CONFUSION_FILE)
    except BaseException as exc:
        _close_run(run_cm, exc)
        raise
    _close_run(run_cm, None)
    return metrics


def _usable_uri(settings: AwsSettings | None) -> str | None:
    """The MLflow URI, or None when the managed server is not ``Started`` or cannot be checked. Mirrors
    ``qshield.data.build._log_run``: it never starts or changes a server."""
    uri = tracking.tracking_uri(settings)
    if uri is None:
        return None
    try:
        status = tracking.unready_status(uri, settings.session() if settings is not None else None)
    except Exception as exc:  # noqa: BLE001 - a failed check must not stop training
        logger.warning("MLflow server check failed; training without run logging: %s", exc)
        return None
    if status is not None:
        logger.warning("MLflow server %s; training without run logging", status)
        return None
    return uri


def _open_run(cfg: ExperimentConfig, uri: str | None, stored: str | None) -> tuple[Any, Any]:
    """Enter the MLflow run context. Returns ``(context, run)``; ``(None, None)`` when there is no URI or the run
    cannot start."""
    if uri is None:
        return None, None
    try:
        cm = tracking.start_run(
            EXPERIMENT,
            cfg.name,
            params=_params(cfg),
            tags=_tags(cfg),
            uri=uri,
            run_id=stored,
        )
        return cm, cm.__enter__()
    except Exception as exc:  # noqa: BLE001 - tracking must not stop training
        logger.warning("MLflow run could not start; training without run logging: %s", exc)
        return None, None


def _close_run(cm: Any, exc: BaseException | None) -> None:
    """Exit the run context. With ``exc`` (a training error) the run is marked FAILED and ``exc`` is re-raised by the
    caller. A tracking error here is logged, never raised, because the model outputs are already written."""
    if cm is None:
        return
    try:
        if exc is None:
            cm.__exit__(None, None, None)
        else:
            cm.__exit__(type(exc), exc, exc.__traceback__)
    except Exception as tracking_exc:  # noqa: BLE001
        if tracking_exc is not exc:
            logger.warning("MLflow run could not be closed: %s", tracking_exc)


def _log_outputs(run: Any, metrics: dict[str, float], confusion_path: Path) -> None:
    try:
        run.log_metrics(metrics)
        run.log_artifact(confusion_path)
    except Exception as exc:  # noqa: BLE001 - the model outputs are already on disk
        logger.warning("MLflow logging failed; outputs are complete in %s: %s", confusion_path.parent, exc)


def _params(cfg: ExperimentConfig) -> dict[str, Any]:
    return {
        "family": cfg.family,
        "head": cfg.head,
        "seed": cfg.seed,
        "round": cfg.round,
        "dataset_version": cfg.dataset_version,
        "model": json.dumps(cfg.model, sort_keys=True),
        "train": json.dumps(cfg.train, sort_keys=True),
    }


def _tags(cfg: ExperimentConfig) -> dict[str, str]:
    return {
        "family": cfg.family,
        "head": cfg.head,
        "model_name": str(cfg.model.get("name", cfg.family)),
        "round": str(cfg.round),
        "dataset_version": cfg.dataset_version,
    }


def _evaluate(data_root: Path, predictor: registry.Predictor) -> tuple[dict[str, float], dict[str, Any]]:
    """Metrics and confusion matrices for every split except train."""
    metrics: dict[str, float] = {}
    confusion: dict[str, Any] = {}
    for split in list_splits(data_root):
        if split == TRAIN_SPLIT:
            continue
        examples = load_split(data_root, split)
        logger.info("evaluating %s (%d examples)", split, len(examples))
        pred = _predict(predictor, examples)
        metrics.update(split_metrics(split, examples, pred))
        split_pipe, split_confusion = pipeline_metrics(split, examples, pred)
        metrics.update(split_pipe)
        confusion[split] = split_confusion
        if split == "dev":
            # Evidence for spec 12: the dev pipeline F1 with candidate union off.
            nounion, _ = pipeline_metrics(split, examples, pred, candidate_union=False)
            if f"{split}/pipe_f1_micro" in nounion:
                metrics[f"{split}/pipe_f1_micro_nounion"] = nounion[f"{split}/pipe_f1_micro"]
    return metrics, confusion


def _predict(predictor: registry.Predictor, examples: list[Example]) -> list[list[str]]:
    tags: list[list[str]] = []
    for start in range(0, len(examples), BATCH_SIZE):
        batch = [ex.tokens for ex in examples[start:start + BATCH_SIZE]]
        out = predictor.predict(batch)
        if len(out) != len(batch):
            raise ValueError(f"predictor returned {len(out)} rows for a batch of {len(batch)}")
        tags.extend(out)
    return tags
