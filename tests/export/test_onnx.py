"""ONNX fp32 and dynamic int8 export of the hf family, and the predictors that read them.

Everything runs on the tiny backbone built in ``tmp_path``; nothing is downloaded.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import yaml

from qshield.labels import BIO_TAGS
from qshield.train import registry, runner
from qshield.train.data import load_split
from qshield.train.decode import bio_transition_mask
from qshield.train.families import hf
from tests.train.hf_helpers import tiny_backbone

ONNX_MODULE = "qshield.export.onnx"
FP32_FILE = "model.onnx"
INT8_FILE = "model.int8.onnx"
CRF_FILE = "crf.npz"


@pytest.fixture(autouse=True)
def hf_family(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


@pytest.fixture
def backbone(tiny_dataset, tmp_path) -> str:
    return tiny_backbone(tmp_path)


def _onnx():
    return importlib.import_module(ONNX_MODULE)


def _write_config(tmp_path: Path, backbone: str, *, head: str, name: str, **train) -> Path:
    data = {
        "name": name,
        "family": "hf",
        "dataset_version": "tiny",
        "head": head,
        "round": 1,
        "seed": 13,
        "model": {"name": backbone},
        "train": {"epochs": 1, "batch_size": 8, "encoder_lr": 3e-5, "head_lr": 1e-3, **train},
        "job": {"instance_types": ["ml.g6.xlarge"]},
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _train(tmp_path: Path, data: Path, backbone: str, head: str, **train) -> Path:
    model_dir = tmp_path / f"{head}-model"
    cfg = _write_config(tmp_path, backbone, head=head, name=f"onnx-{head}", **train)
    runner.run_training(cfg, data, model_dir, tmp_path / f"{head}-ckpt")
    return model_dir


def _assert_valid_bio(tags: list[str]) -> None:
    mask = bio_transition_mask()
    prev = None
    for tag in tags:
        assert tag in BIO_TAGS
        if prev is not None:
            assert not np.isneginf(mask[BIO_TAGS.index(prev), BIO_TAGS.index(tag)]), (prev, tag)
        elif tag.startswith("I-"):
            raise AssertionError(f"sequence starts with {tag}")
        prev = tag


def _sentences(data: Path) -> list[list[str]]:
    dev = [ex.tokens for ex in load_split(data, "dev")]
    return dev + [["a"] * 60, ["a"]]


def test_onnx_matches_torch(tiny_dataset, backbone, tmp_path):
    """fp32 logits equal torch logits within 1e-4 for several batch and sequence lengths, with padding."""
    model_dir = _train(tmp_path, tiny_dataset, backbone, "softmax")
    tagger = _onnx().load_tagger(model_dir)
    session = ort.InferenceSession(str(model_dir / FP32_FILE), providers=["CPUExecutionProvider"])
    vocab = tagger.encoder.config.vocab_size
    rng = np.random.default_rng(0)

    for batch, seq in [(1, 5), (3, 12), (2, 40)]:
        ids = rng.integers(0, vocab, size=(batch, seq), dtype=np.int64)
        att = np.ones((batch, seq), dtype=np.int64)
        att[0, seq - 2:] = 0  # right padding on the first row
        with torch.no_grad():
            ref = tagger(torch.from_numpy(ids), torch.from_numpy(att)).numpy()
        (got,) = session.run(None, {"input_ids": ids, "attention_mask": att})
        assert got.shape == ref.shape == (batch, seq, len(BIO_TAGS))
        assert float(np.abs(got - ref).max()) < 1e-4


def test_export_writes_fp32_int8_and_crf(tiny_dataset, backbone, tmp_path):
    crf_dir = _train(tmp_path, tiny_dataset, backbone, "crf")
    assert (crf_dir / FP32_FILE).is_file()
    assert (crf_dir / INT8_FILE).is_file()
    with np.load(crf_dir / CRF_FILE) as npz:
        assert npz["transitions"].shape == (len(BIO_TAGS), len(BIO_TAGS))
        assert npz["start"].shape == npz["end"].shape == (len(BIO_TAGS),)
        assert float(np.abs(npz["transitions"]).max()) > 0.0  # trained, not the zero init

    soft_dir = _train(tmp_path, tiny_dataset, backbone, "softmax")
    assert (soft_dir / FP32_FILE).is_file() and (soft_dir / INT8_FILE).is_file()
    assert not (soft_dir / CRF_FILE).exists()
    assert not any(soft_dir.glob(".onnx-*"))


@pytest.mark.parametrize("threads", [0, -2])
def test_onnx_predictor_rejects_threads_below_one(tmp_path, threads):
    with pytest.raises(ValueError, match="threads"):
        _onnx().OnnxPredictor(tmp_path, variant="fp32", threads=threads)


@pytest.mark.parametrize("head", ["softmax", "crf"])
def test_int8_runs(tiny_dataset, backbone, tmp_path, head):
    """The int8 predictor returns one row per sentence of the right length. A CRF head decodes to valid BIO."""
    model_dir = _train(tmp_path, tiny_dataset, backbone, head)
    sentences = _sentences(tiny_dataset)
    out = registry.load_predictor(model_dir, variant="int8", threads=1).predict(sentences)
    assert [len(tags) for tags in out] == [len(s) for s in sentences]
    if head == "crf":
        for tags in out:
            _assert_valid_bio(tags)


def test_int8_close_to_fp32(tiny_dataset, backbone, tmp_path):
    """Dynamic int8 logits stay close to fp32 logits. Bounds come from the measured tiny model (hidden 32, random
    init: relative norm error 0.18, argmax agreement 0.875). Real-model fidelity is measured by the Task 10 bench."""
    model_dir = _train(tmp_path, tiny_dataset, backbone, "softmax")
    fp32 = ort.InferenceSession(str(model_dir / FP32_FILE), providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(str(model_dir / INT8_FILE), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    vocab = _onnx().load_tagger(model_dir).encoder.config.vocab_size
    ids = rng.integers(0, vocab, size=(4, 24), dtype=np.int64)
    att = np.ones_like(ids)
    feed = {"input_ids": ids, "attention_mask": att}
    (ref,) = fp32.run(None, feed)
    (got,) = int8.run(None, feed)
    rel_norm = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    agree = float((got.argmax(axis=-1) == ref.argmax(axis=-1)).mean())
    assert rel_norm < 0.25
    assert agree >= 0.8


def test_crf_onnx_decode_matches_torch(tiny_dataset, backbone, tmp_path):
    """For a CRF head, ONNX fp32 emissions decoded with viterbi_np give the tags of PartialCRF.decode on torch
    emissions. Input longer than max_length 32 is read in the same windows by both."""
    model_dir = _train(tmp_path, tiny_dataset, backbone, "crf", max_length=32)
    long_sentence = ["a"] * 60
    sentences = _sentences(tiny_dataset) + [long_sentence, []]
    torch_tags = registry.load_predictor(model_dir).predict(sentences)
    onnx_tags = registry.load_predictor(model_dir, variant="fp32", threads=1).predict(sentences)
    assert onnx_tags == torch_tags
    assert onnx_tags[-1] == []
    long_tags = onnx_tags[-2]
    assert len(long_tags) == 60


def test_crf_long_input_gets_one_tag_per_token(tiny_dataset, backbone, tmp_path, monkeypatch):
    """A 200-token sentence, far past max_length 32, gets one tag per token from the torch, fp32 and int8 predictors.

    Decoding is replaced by a fixed non-O tag, so a token that was dropped or left at its O default shows up.
    """
    from qshield.train import torch_crf

    model_dir = _train(tmp_path, tiny_dataset, backbone, "crf", max_length=32)
    target = next(i for i, tag in enumerate(BIO_TAGS) if tag != "O")

    def fixed_viterbi(emissions, transitions, start, end):
        return [target] * len(emissions)

    monkeypatch.setattr(torch_crf, "viterbi_np", fixed_viterbi)
    monkeypatch.setattr(_onnx(), "viterbi_np", fixed_viterbi)
    tokens = ["a"] * 200
    expected = [BIO_TAGS[target]] * 200
    for variant in ("torch", "fp32", "int8"):
        predictor = registry.load_predictor(model_dir, variant=variant, threads=1)
        assert predictor.predict([tokens]) == [expected], variant


def test_empty_and_long_input_fp32(tiny_dataset, backbone, tmp_path):
    model_dir = _train(tmp_path, tiny_dataset, backbone, "softmax", max_length=32)
    out = registry.load_predictor(model_dir, variant="fp32", threads=1).predict([["a"] * 400, []])
    assert len(out[0]) == 400
    assert out[1] == []


def test_export_skipped_when_disabled(tiny_dataset, backbone, tmp_path, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("export_onnx_false must not export")

    monkeypatch.setattr(_onnx(), "export_onnx", must_not_run)
    model_dir = _train(tmp_path, tiny_dataset, backbone, "softmax", export_onnx=False)
    assert (model_dir / "model.safetensors").is_file()
    assert not (model_dir / FP32_FILE).exists()
    assert not (model_dir / INT8_FILE).exists()


def test_export_failure_keeps_published_model(tiny_dataset, backbone, tmp_path, monkeypatch):
    """A failing export raises, but the published torch model stays loadable and no partial ONNX is left. A rerun
    from the checkpoint then publishes the ONNX files."""
    cfg = _write_config(tmp_path, backbone, head="softmax", name="onnx-fail")
    model_dir, ckpt_dir = tmp_path / "fail-model", tmp_path / "fail-ckpt"

    def broken(*args, **kwargs):
        raise RuntimeError("export broke")

    monkeypatch.setattr(torch.onnx, "export", broken)
    with pytest.raises(RuntimeError, match="export broke"):
        runner.run_training(cfg, tiny_dataset, model_dir, ckpt_dir)
    published = model_dir / "model.safetensors"
    assert published.is_file() and (model_dir / hf.TAGGER_FILE).is_file()
    assert published.read_bytes() == (ckpt_dir / hf.BEST_SUBDIR / "model.safetensors").read_bytes()
    assert not (model_dir / FP32_FILE).exists()
    assert not any(model_dir.glob(".onnx-*"))

    monkeypatch.undo()
    runner.run_training(cfg, tiny_dataset, model_dir, ckpt_dir)
    assert (model_dir / FP32_FILE).is_file() and (model_dir / INT8_FILE).is_file()


def test_load_predictor_rejects_unknown_variant(tiny_dataset, backbone, tmp_path):
    model_dir = _train(tmp_path, tiny_dataset, backbone, "softmax")
    with pytest.raises(ValueError, match="variant"):
        registry.load_predictor(model_dir, variant="fp16")
