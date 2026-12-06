"""Train one experiment, predict its splits, score them and log the run to MLflow.

The MLflow run id is stored in ``ckpt_dir/mlflow_run_id`` before training starts, so a restarted job (a spot
interruption) resumes from the checkpoints and logs into the same run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qshield import tracking
from qshield.aws.settings import AwsSettings
from qshield.data.schema import Example
from qshield.eval.metrics import split_metrics
from qshield.eval.pipeline import pipeline_metrics
from qshield.train import registry
from qshield.train.config import ExperimentConfig, load_experiment
from qshield.train.data import list_splits, load_split

EXPERIMENT = "qshield-ner"
BATCH_SIZE = 64
TRAIN_SPLIT = "train"
RUN_ID_FILE = "mlflow_run_id"
METRICS_FILE = "metrics.json"
CONFUSION_FILE = "confusion.json"


def run_training(
    cfg_path: str | Path,
    data_root: str | Path,
    model_dir: str | Path,
    ckpt_dir: str | Path,
    *,
    settings: AwsSettings | None = None,
) -> dict[str, float]:
    """Train the experiment in ``cfg_path`` and return the metrics written to ``model_dir/metrics.json``.

    ``train/`` metrics are never computed or logged: the train split is not scored. The MLflow URI comes from
    ``tracking.tracking_uri(settings)``; with no URI nothing is logged.
    """
    cfg = load_experiment(cfg_path)
    data_root, model_dir, ckpt_dir = Path(data_root), Path(model_dir), Path(ckpt_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_id_path = ckpt_dir / RUN_ID_FILE
    stored = run_id_path.read_text(encoding="utf-8").strip() if run_id_path.is_file() else None
    with tracking.start_run(
        EXPERIMENT,
        cfg.name,
        params=_params(cfg),
        tags=_tags(cfg),
        uri=tracking.tracking_uri(settings),
        run_id=stored,
    ) as run:
        if run is not None and not stored:
            run_id_path.write_text(run.run_id, encoding="utf-8")

        registry.family_module(cfg.family).train(cfg, data_root, model_dir, ckpt_dir)
        registry.write_model_meta(model_dir, cfg)
        metrics, confusion = _evaluate(data_root, registry.load_predictor(model_dir))

        (model_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        (model_dir / CONFUSION_FILE).write_text(json.dumps(confusion, indent=2, sort_keys=True), encoding="utf-8")
        if run is not None:
            run.log_metrics(metrics)
            run.log_artifact(model_dir / CONFUSION_FILE)
    return metrics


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
