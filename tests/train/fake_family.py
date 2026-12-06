"""Test-only model family. ``train`` stores the gold tags of ``dev``; the predictor returns them for ``dev``
sentences and all-O for everything else. Registered in tests through ``registry.FAMILIES``."""

from __future__ import annotations

import json
from pathlib import Path

from qshield.train.data import load_split

GOLD_FILE = "fake_gold.json"


def train(cfg, data_root: Path, model_dir: Path, ckpt_dir: Path) -> None:
    gold = [[ex.tokens, ex.tags] for ex in load_split(data_root, "dev")]
    (model_dir / GOLD_FILE).write_text(json.dumps(gold), encoding="utf-8")


class _GoldPredictor:
    def __init__(self, gold: list) -> None:
        self._gold = {tuple(tokens): tags for tokens, tags in gold}

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        out = []
        for tokens in batch:
            if not tokens:
                out.append([])
            else:
                out.append(list(self._gold.get(tuple(tokens), ["O"] * len(tokens))))
        return out


def load(model_dir: Path) -> _GoldPredictor:
    return _GoldPredictor(json.loads((model_dir / GOLD_FILE).read_text(encoding="utf-8")))
