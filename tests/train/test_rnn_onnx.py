"""ONNX fp32 and int8 export of the rnn family, the predictor that reads them, and the benchmark variants.

Everything runs on the tiny dataset from ``tests/train/conftest.py``; nothing is downloaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from qshield.bench import run as bench_run
from qshield.data.schema import write_jsonl
from qshield.export import rnn_onnx
from qshield.export.onnx import CRF_FILE, FP32_FILE, INT8_FILE
from qshield.labels import BIO_TAGS
from qshield.train import registry
from qshield.train.config import ExperimentConfig, JobConfig
from qshield.train.data import load_split
from qshield.train.families import rnn
from tests.train.conftest import _DEV, _TEST_CONLL2003, _TEST_REALISTIC, _TRAIN, _build

CASES = [("bilstm", "cnn"), ("bigru", "lstm"), ("idcnn", "cnn")]
SMALL = {"word_dim": 8, "char_dim": 4, "char_filters": 6, "char_hidden": 4, "hidden": 8, "filters": 8}


def _cfg(encoder: str, char_encoder: str, **train) -> ExperimentConfig:
    name = f"rnn-{encoder}-{char_encoder}"
    return ExperimentConfig(
        name=name,
        family="rnn",
        dataset_version="tiny",
        model={"name": name, "encoder": encoder, "char_encoder": char_encoder, **SMALL},
        train={"epochs": 2, "min_freq": 1, **train},
        job=JobConfig(instance_types=["ml.g4dn.xlarge"]),
        head="crf",
    )


@pytest.fixture(scope="module")
def data_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("rnn-onnx-data")
    write_jsonl(root / "train.jsonl", _build("train", _TRAIN))
    write_jsonl(root / "dev.jsonl", _build("dev", _DEV))
    write_jsonl(root / "test_realistic.jsonl", _build("test_realistic", _TEST_REALISTIC))
    write_jsonl(root / "test_conll2003.jsonl", _build("test_conll2003", _TEST_CONLL2003))
    return root


@pytest.fixture(scope="module", params=CASES, ids=lambda case: f"{case[0]}-{case[1]}")
def model_dir(request, data_root, tmp_path_factory) -> Path:
    """One trained, exported and meta-complete model per (encoder, char encoder) pair."""
    encoder, char_encoder = request.param
    root = tmp_path_factory.mktemp(f"rnn-{encoder}-{char_encoder}")
    cfg = _cfg(encoder, char_encoder, export_onnx=True)
    model = root / "model"
    rnn.train(cfg, data_root, model, root / "ckpt")
    registry.write_model_meta(model, cfg)
    return model


def test_train_exports_before_the_meta_exists(data_root, tmp_path):
    """The export runs inside ``train``, before the runner writes ``qshield_model.json``."""
    model_dir = tmp_path / "model"
    rnn.train(_cfg("bilstm", "cnn", export_onnx=True), data_root, model_dir, tmp_path / "ckpt")

    assert not (model_dir / registry.META_NAME).exists()
    for name in (FP32_FILE, INT8_FILE, CRF_FILE):
        assert (model_dir / name).is_file(), name
    assert not any(model_dir.glob(".onnx-*"))


def test_export_files_and_crf_keys(model_dir):
    with np.load(model_dir / CRF_FILE) as npz:
        assert set(npz.files) == {"transitions", "start", "end"}
        assert npz["transitions"].shape == (len(BIO_TAGS), len(BIO_TAGS))
        assert npz["start"].shape == npz["end"].shape == (len(BIO_TAGS),)
    assert not any(model_dir.glob(".onnx-*"))


def test_fp32_matches_torch_on_shapes_unlike_the_trace(model_dir):
    long = ["Иван", "Петров"] * 150  # 300 tokens: split into two windows of max_length 256
    batch = [["Иван", "Петров"] * 40, ["x" * 45], [], ["Acme", "Corp", "🙂"], long]
    onnx_tags = registry.load_predictor(model_dir, "fp32", 1).predict(batch)
    assert onnx_tags == registry.load_predictor(model_dir).predict(batch)
    assert [len(tags) for tags in onnx_tags] == [len(s) for s in batch]


def _unequal_sentences(data_root: Path, size: int) -> list[list[str]]:
    """``size`` sentences of different lengths, cut from the dev and realistic sentences."""
    pool = [ex.tokens for split in ("dev", "test_realistic") for ex in load_split(data_root, split)]
    pool = [tokens for tokens in pool if tokens]
    sentences = []
    for i in range(size):
        tokens = pool[i % len(pool)]
        sentences.append(tokens[: 1 + (i * 7) % len(tokens)])
    return sentences


@pytest.mark.parametrize("size", [1, 2, 32])
def test_fp32_logits_match_torch_at_several_batch_sizes(model_dir, data_root, size):
    """Padding must not change a sentence's emissions, and the batch-1 trace must hold for batches of 2 and 32."""
    tagger, vocab = rnn.load_weights(model_dir)
    session = ort.InferenceSession(str(model_dir / FP32_FILE), providers=["CPUExecutionProvider"])
    batch = _unequal_sentences(data_root, size)
    if size > 1:
        assert len({len(s) for s in batch}) > 1

    word_ids, char_ids, lengths = vocab.encode(batch)
    with torch.no_grad():
        ref = tagger(torch.from_numpy(word_ids), torch.from_numpy(char_ids), torch.from_numpy(lengths)).numpy()
    (got,) = session.run([rnn_onnx.OUTPUT], {"word_ids": word_ids, "char_ids": char_ids, "lengths": lengths})

    assert got.shape == ref.shape
    for b, n in enumerate(lengths):
        assert float(np.abs(got[b, :n] - ref[b, :n]).max()) < 1e-4, b


def test_int8_loads_and_tags_every_token(model_dir, data_root):
    batch = _unequal_sentences(data_root, 5) + [[]]
    out = registry.load_predictor(model_dir, "int8", 1).predict(batch)
    assert len(out) == len(batch)
    for sentence, tags in zip(batch, out):
        assert len(tags) == len(sentence)
        assert set(tags) <= set(BIO_TAGS)


def test_onnx_predictor_rejects_threads_below_one(tmp_path):
    with pytest.raises(ValueError, match="threads"):
        rnn_onnx.RnnOnnxPredictor(tmp_path, variant="fp32", threads=0)


def test_onnx_predictor_rejects_unknown_variant(tmp_path):
    with pytest.raises(ValueError, match="variant"):
        rnn_onnx.RnnOnnxPredictor(tmp_path, variant="fp16", threads=1)


def test_variants_for_rnn():
    assert bench_run.variants_for("rnn") == ("torch", "fp32", "int8")


def test_bench_model_reports_three_variants(model_dir, data_root):
    metrics = bench_run.bench_model(model_dir, data_root, [1], [8], warmup=0, iters=2)
    for variant in ("torch", "fp32", "int8"):
        assert metrics[f"bench/{variant}/size_mb"] > 0, variant
        assert f"bench/{variant}/t1/len8/p50_ms" in metrics, variant
        assert f"bench/{variant}/test_realistic/f1_micro" in metrics, variant
    # The sizes are reported, not asserted: on these tiny models the fixed graph overhead can make int8 larger than fp32.


def test_failed_quantize_leaves_model_dir_unchanged(data_root, tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    rnn.train(_cfg("bilstm", "cnn", export_onnx=False), data_root, model_dir, tmp_path / "ckpt")
    weights = (model_dir / rnn.WEIGHTS_FILE).read_bytes()

    def boom(src, dst):
        raise RuntimeError("quantize failed")

    monkeypatch.setattr(rnn_onnx, "_quantize", boom)
    with pytest.raises(RuntimeError, match="quantize failed"):
        rnn_onnx.export_onnx(model_dir)

    assert (model_dir / rnn.WEIGHTS_FILE).read_bytes() == weights
    assert not (model_dir / FP32_FILE).exists()
    assert not any(model_dir.glob(".onnx-*"))
