"""The ``rnn`` family: training, resume, the saved model directory, the predictor and the windowing helper."""

from __future__ import annotations

import dataclasses
import random
import json
import logging

import pytest
import torch

from qshield.labels import BIO_TAGS
from qshield.train import registry
from qshield.train.config import ExperimentConfig, JobConfig
from qshield.train import torch_crf
from qshield.train.families import rnn
from qshield.train.rnn.vocab import PAD, UNK

CASES = [("bilstm", "cnn"), ("bigru", "lstm"), ("idcnn", "cnn")]
LOGGER = "qshield.train.families.rnn"
SMALL = {"word_dim": 8, "char_dim": 4, "char_filters": 6, "char_hidden": 4, "hidden": 8, "filters": 8}


def _cfg(encoder: str = "bilstm", char_encoder: str = "cnn", **train) -> ExperimentConfig:
    name = f"rnn-{encoder}-{char_encoder}"
    return ExperimentConfig(
        name=name,
        family="rnn",
        dataset_version="tiny",
        model={"name": name, "encoder": encoder, "char_encoder": char_encoder, **SMALL},
        train={"epochs": 2, "export_onnx": False, "min_freq": 1, **train},
        job=JobConfig(instance_types=["ml.g4dn.xlarge"]),
        head="crf",
    )


@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_train_then_load_predicts_one_tag_per_token(tiny_dataset, tmp_path, encoder, char_encoder):
    cfg = _cfg(encoder, char_encoder)
    model_dir = tmp_path / "model"
    rnn.train(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")
    registry.write_model_meta(model_dir, cfg)

    predictor = registry.load_predictor(model_dir)
    long = ["сөз"] * 700
    out = predictor.predict([["Qazaq", "🙂"], [], long])
    assert [len(r) for r in out] == [2, 0, 700]
    assert {t for r in out for t in r} <= set(BIO_TAGS)


def test_train_logs_the_device(tiny_dataset, tmp_path, caplog):
    cfg = _cfg()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        rnn.train(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")
    assert "device cpu" in caplog.text or "device cuda" in caplog.text


def test_softmax_head_is_rejected(tiny_dataset, tmp_path):
    cfg = dataclasses.replace(_cfg(), head="softmax")
    with pytest.raises(ValueError, match="crf"):
        rnn.train(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")


def test_unknown_model_key_is_rejected(tiny_dataset, tmp_path):
    base = _cfg()
    cfg = dataclasses.replace(base, model={**base.model, "lr_schedule": "cosine"})
    with pytest.raises(ValueError, match="lr_schedule"):
        rnn.train(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")


def test_unknown_encoder_is_rejected(tiny_dataset, tmp_path):
    base = _cfg()
    cfg = dataclasses.replace(base, model={**base.model, "encoder": "transformer"})
    with pytest.raises(ValueError, match="encoder"):
        rnn.train(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")


def test_rerun_with_same_checkpoints_trains_no_further_epoch(tiny_dataset, tmp_path, caplog):
    cfg = _cfg()
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"
    rnn.train(cfg, tiny_dataset, model_dir, ckpt_dir)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        rnn.train(cfg, tiny_dataset, model_dir, ckpt_dir)
    assert "resumed" in caplog.text
    assert "train/loss=" not in caplog.text

    registry.write_model_meta(model_dir, cfg)
    predictor = rnn.load(model_dir)
    assert len(predictor.predict([["Qazaq", "Ortas"]])[0]) == 2


def test_resume_continues_after_the_last_finished_epoch(tiny_dataset, tmp_path, caplog):
    cfg = _cfg(epochs=1)
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"
    rnn.train(cfg, tiny_dataset, model_dir, ckpt_dir)

    longer = dataclasses.replace(cfg, train={**cfg.train, "epochs": 2})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        rnn.train(longer, tiny_dataset, model_dir, ckpt_dir)
    assert "resumed from checkpoint after epoch 1" in caplog.text
    assert "epoch 2/2" in caplog.text
    assert "epoch 1/2" not in caplog.text


def test_checkpoints_and_best_are_written(tiny_dataset, tmp_path):
    cfg = _cfg()
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"
    rnn.train(cfg, tiny_dataset, model_dir, ckpt_dir)

    assert (ckpt_dir / rnn.CKPT_SUBDIR / rnn.CKPT_FILE).is_file()
    assert not (ckpt_dir / rnn.CKPT_SUBDIR / (rnn.CKPT_FILE + ".tmp")).exists()
    for name in (rnn.WEIGHTS_FILE, rnn.VOCAB_FILE, rnn.TAGGER_FILE):
        assert (ckpt_dir / rnn.BEST_SUBDIR / name).is_file()
        assert (model_dir / name).is_file()


def test_writes_kk_unk_rate(tiny_dataset, tmp_path):
    cfg = _cfg()
    model_dir = tmp_path / "model"
    rnn.train(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")

    metrics = json.loads((model_dir / registry.TRAIN_METRICS_FILE).read_text(encoding="utf-8"))
    # The kk dev sentences contain words that never occur in train (for example "Дәулет" and "Omarov").
    assert 0.0 < metrics["dev/kk_unk_rate"] <= 1.0


def test_vocabulary_comes_from_train_only(tiny_dataset, tmp_path):
    cfg = _cfg()
    model_dir = tmp_path / "model"
    rnn.train(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")
    registry.write_model_meta(model_dir, cfg)

    _, vocab, _ = rnn.load_tagger(model_dir)
    assert "ortas" in vocab.words
    assert "дәулет" not in vocab.words
    assert "omarov" not in vocab.words


def test_load_tagger_is_on_cpu_in_eval_mode_and_reads_max_length(tiny_dataset, tmp_path):
    cfg = _cfg()
    model_dir = tmp_path / "model"
    rnn.train(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")
    registry.write_model_meta(model_dir, cfg)

    tagger, _, max_length = rnn.load_tagger(model_dir)
    assert max_length == rnn.DEFAULTS["max_length"] == 256
    assert not tagger.training
    assert all(p.device.type == "cpu" for p in tagger.parameters())
    assert tagger.crf.num_tags == len(BIO_TAGS)


def test_predict_empty_batch_gives_empty_list(tiny_dataset, tmp_path):
    cfg = _cfg()
    model_dir = tmp_path / "model"
    rnn.train(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")
    registry.write_model_meta(model_dir, cfg)
    assert rnn.load(model_dir).predict([]) == []


def test_windows():
    assert rnn.windows([], 3) == [] and rnn.windows(list("abcde"), 3) == [list("abc"), list("de")]


def test_word_dropout_replaces_real_words_only():
    ids = torch.tensor([[2, 3, PAD]])
    assert torch.equal(rnn._word_dropout(ids, 0.0), ids)
    assert rnn._word_dropout(ids, 1.0).tolist() == [[UNK, UNK, PAD]]


def _random_lengths(n: int, seed: int = 3) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, 100) for _ in range(n)]


def test_epoch_batches_covers_every_index_once():
    lengths = _random_lengths(1000)
    batches = rnn.epoch_batches(lengths, 32, seed=1)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(len(lengths)))
    assert all(1 <= len(batch) <= 32 for batch in batches)


def test_epoch_batches_same_seed_same_batches_other_seed_differs():
    lengths = _random_lengths(1000)
    assert rnn.epoch_batches(lengths, 32, seed=7) == rnn.epoch_batches(lengths, 32, seed=7)
    assert rnn.epoch_batches(lengths, 32, seed=7) != rnn.epoch_batches(lengths, 32, seed=8)


def test_epoch_batches_groups_similar_lengths():
    lengths = _random_lengths(10_000)
    batches = rnn.epoch_batches(lengths, 32, seed=2)
    spreads = [max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches]
    assert sum(spreads) / len(spreads) < 5


def test_non_finite_gradient_step_is_skipped(tiny_dataset, tmp_path, caplog, monkeypatch):
    real = torch_crf.PartialCRF.nll
    calls = []

    def nll(self, emissions, allowed, mask):
        calls.append(1)
        loss = real(self, emissions, allowed, mask)
        return loss * float("nan") if len(calls) == 1 else loss

    monkeypatch.setattr(torch_crf.PartialCRF, "nll", nll)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        rnn.train(_cfg(), tiny_dataset, tmp_path / "model", tmp_path / "ckpt")
    assert "skipped 1 step" in caplog.text
    tagger = rnn.load_weights(tmp_path / "model")[0]
    assert all(torch.isfinite(p).all() for p in tagger.parameters())
