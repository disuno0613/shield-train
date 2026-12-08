"""The predictor contract, the family registry and the model directory format.

Family modules are loaded by dotted path from ``FAMILIES``. This module imports nothing from ``qshield.eval`` and no
family module, so ``qshield.eval.regression`` can import ``Predictor`` from here without a cycle.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

from qshield.labels import BIO_TAGS

if TYPE_CHECKING:
    from qshield.train.config import ExperimentConfig

META_NAME = "qshield_model.json"
# Optional metrics a family computes during training (for example hf's dev/kk_unk_rate). The runner merges them into
# metrics.json. A family that writes nothing contributes nothing.
TRAIN_METRICS_FILE = "train_metrics.json"

# family name -> module path. Each module provides ``train(cfg, data_root, model_dir, ckpt_dir)`` and
# ``load(model_dir) -> Predictor``.
FAMILIES: dict[str, str] = {
    "crfsuite": "qshield.train.families.crfsuite",
    "hf": "qshield.train.families.hf",
    "rnn": "qshield.train.families.rnn",
}


class Predictor(Protocol):
    """Tags a batch of pre-tokenised texts. Returns one BIO tag per token, and ``[]`` for an empty token list."""

    def predict(self, batch: list[list[str]]) -> list[list[str]]: ...


class Family(Protocol):
    """Shape of a family module. The functions are module-level, so they take no ``self``."""

    def train(self, cfg: ExperimentConfig, data_root: Path, model_dir: Path, ckpt_dir: Path) -> None: ...

    def load(self, model_dir: Path) -> Predictor: ...


def family_module(name: str) -> ModuleType:
    """The module registered for ``name``. Raises ``ValueError`` for an unknown family."""
    module_path = FAMILIES.get(name)
    if module_path is None:
        raise ValueError(f"unknown family {name!r}; registered: {sorted(FAMILIES)}")
    return importlib.import_module(module_path)


def write_model_meta(model_dir: Path, cfg: ExperimentConfig) -> None:
    """Write ``qshield_model.json`` with the family, head, the BIO tag list and the full config."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "family": cfg.family,
        "head": cfg.head,
        "tags": list(BIO_TAGS),
        "config": dataclasses.asdict(cfg),
        # The SageMaker training job that wrote this model (set by the launcher). Absent or null when trained locally.
        "job_name": os.environ.get("QSHIELD_JOB_NAME") or None,
    }
    (model_dir / META_NAME).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


VARIANTS: tuple[str, ...] = ("torch", "fp32", "int8")


def load_predictor(model_dir: Path, variant: str = "torch", threads: int = 4) -> Predictor:
    """Read the model directory's meta, refuse a tag list that differs from ``BIO_TAGS``, then load the predictor.

    ``variant="torch"`` dispatches to the family's ``load``; ``threads`` is ignored there (the caller sets torch's
    thread count). ``"fp32"`` and ``"int8"`` load the exported ONNX files with ``threads`` intra-op threads; they exist
    only for the ``hf`` family.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}, got {variant!r}")
    model_dir = Path(model_dir)
    meta_path = model_dir / META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"no {META_NAME} in {model_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("tags") != list(BIO_TAGS):
        raise ValueError(f"{meta_path} tags differ from qshield.labels.BIO_TAGS")
    family = meta["family"]
    if variant == "torch":
        return family_module(family).load(model_dir)
    if family == "rnn":
        from qshield.export.rnn_onnx import RnnOnnxPredictor

        return RnnOnnxPredictor(model_dir, variant=variant, threads=threads)
    if family != "hf":
        raise ValueError(f"variant {variant!r} exists only for the hf and rnn families, not {family!r}")
    from qshield.export.onnx import OnnxPredictor

    return OnnxPredictor(model_dir, variant=variant, threads=threads)
