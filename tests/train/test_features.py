"""Gazetteers and per-token CRF features (spec 6.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from qshield.train.features import Gazetteers, sentence_features

RESOURCES = Path(__file__).resolve().parents[2] / "resources"


@pytest.fixture(scope="module")
def gaz() -> Gazetteers:
    return Gazetteers.load(RESOURCES)


def test_shape_and_script(gaz):
    feats = sentence_features(["Иван", "87781278397"], gaz)

    assert feats[0]["shape"] == "Xxxx"
    assert feats[0]["script"] == "cyrl"
    assert feats[1]["shape"] == "dddd"


def test_window_features(gaz):
    feats = sentence_features(["Иван", "Петров"], gaz)

    assert not any(key.startswith("-1:") for key in feats[0])
    assert feats[0]["+1:lower"] == "петров"
    assert feats[0]["BOS"] is True
    assert "BOS" not in feats[1]
    assert feats[1]["-1:lower"] == "иван"
    assert not any(key.startswith("+1:") for key in feats[1])


def test_gazetteer_and_suffix_flags(gaz):
    feats = sentence_features(["Иван", "Петров", "ТОО", "Ромашка", "көшесі"], gaz)

    assert feats[0]["in_first_names"] is True
    assert feats[1]["in_surnames"] is True
    assert feats[2]["org_suffix"] is True
    assert feats[4]["street_marker"] is True
    assert "org_suffix" not in feats[3]


def test_affix_features_are_lower_cased(gaz):
    feats = sentence_features(["Астанада"], gaz)

    assert feats[0]["pre1"] == "а"
    assert feats[0]["pre4"] == "аста"
    assert feats[0]["suf3"] == "ада"


def test_empty_tokens_give_no_features(gaz):
    assert sentence_features([], gaz) == []
