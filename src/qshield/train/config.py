"""Experiment configuration: one YAML file per training run, validated on load."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

HEADS: tuple[str, ...] = ("softmax", "crf")
EPOCH_FAMILIES: tuple[str, ...] = ("hf", "rnn")


@dataclass(frozen=True)
class JobConfig:
    instance_types: list[str]
    max_runtime_s: int = 43200
    volume_gb: int = 100
    spot: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    family: str
    dataset_version: str
    model: dict[str, Any]
    train: dict[str, Any]
    job: JobConfig
    seed: int = 13
    head: str = "softmax"
    round: int = 1


def _mapping(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a mapping, got {type(value).__name__}")
    return value


def _reject_unknown(data: dict[str, Any], allowed: set[str], what: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown {what} key(s): {', '.join(unknown)}")


def _build(cls: type, data: dict[str, Any], what: str) -> Any:
    _reject_unknown(data, {f.name for f in dataclasses.fields(cls)}, what)
    try:
        return cls(**data)
    except TypeError as exc:  # a required field is missing
        raise ValueError(f"{what}: {exc}") from None


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Read an experiment YAML file. Unknown keys and a ``head`` outside ``HEADS`` raise ``ValueError``."""
    with Path(path).open(encoding="utf-8") as fh:
        data = _mapping(yaml.safe_load(fh) or {}, "experiment config")
    fields = {f.name for f in dataclasses.fields(ExperimentConfig)}
    _reject_unknown(data, fields, "experiment")

    kwargs = dict(data)
    kwargs["model"] = _mapping(kwargs.get("model", {}), "model")
    kwargs["train"] = _mapping(kwargs.get("train", {}), "train")
    kwargs["job"] = _build(JobConfig, _mapping(kwargs.get("job", {}), "job"), "job")
    cfg = _build(ExperimentConfig, kwargs, "experiment")
    if cfg.head not in HEADS:
        raise ValueError(f"head must be one of {list(HEADS)}, got {cfg.head!r}")
    return cfg


def apply_overrides(
    cfg: ExperimentConfig, *, dataset_version: str | None = None, epochs: int | None = None
) -> ExperimentConfig:
    """``cfg`` with ``dataset_version`` and/or ``train.epochs`` replaced. ``epochs`` is only meaningful for the hf family,
    whose trainer reads ``train.epochs`` (the hf and rnn families); it raises ``ValueError`` for any other family."""
    changes: dict[str, Any] = {}
    if dataset_version is not None:
        changes["dataset_version"] = dataset_version
    if epochs is not None:
        if cfg.family not in EPOCH_FAMILIES:
            raise ValueError(f"epochs applies to the hf and rnn families only, not {cfg.family!r}")
        if epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {epochs}")
        changes["train"] = {**cfg.train, "epochs": epochs}
    return dataclasses.replace(cfg, **changes) if changes else cfg
