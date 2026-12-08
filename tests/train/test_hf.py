"""The ``hf`` family: word alignment, the tagger, training, spot resume and the loader."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

import pytest
import torch
import yaml

from qshield.labels import BIO_TAGS
from qshield.train import registry, runner
from qshield.train.families import hf
from tests.train.hf_helpers import tiny_backbone

FAMILY = "hf"
MODULE = "qshield.train.families.hf"
LOGGER = "qshield.train.families.hf"


@pytest.fixture(autouse=True)
def hf_family(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setitem(registry.FAMILIES, FAMILY, MODULE)


@pytest.fixture
def backbone(tiny_dataset, tmp_path) -> str:
    return tiny_backbone(tmp_path)


@pytest.fixture
def tokenizer(backbone):
    return hf.load_backbone(backbone)[0]


def _write_config(tmp_path: Path, backbone: str, *, head: str = "softmax", epochs: int = 2,
                  name: str = "hf-smoke", **train) -> Path:
    data = {
        "name": name,
        "family": FAMILY,
        "dataset_version": "tiny",
        "head": head,
        "round": 1,
        "seed": 13,
        "model": {"name": backbone},
        "train": {"epochs": epochs, "batch_size": 8, "encoder_lr": 3e-5, "head_lr": 1e-3, **train},
        "job": {"instance_types": ["ml.g6.xlarge"]},
    }
    path = tmp_path / f"{name}-{head}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_align_first_subword(tokenizer):
    enc = hf.align(["Иван", "Petrov"], tokenizer)
    first = enc.first_subword
    assert len(first) == 2
    assert all(i is not None for i in first)
    assert first[0] < first[1]
    assert enc.input_ids[first[0]] == tokenizer.convert_tokens_to_ids(tokenizer.tokenize("Иван")[0])


def test_align_truncation(tokenizer):
    """Review focus 1: a sentence longer than the cut does not crash; the words after the cut have no subword."""
    words = ["a"] * 400
    enc = hf.align(words, tokenizer, max_length=32)
    assert len(enc.input_ids) <= 32
    cut = [k for k, idx in enumerate(enc.first_subword) if idx is not None]
    assert cut and max(cut) < 399
    assert all(enc.first_subword[k] is None for k in range(max(cut) + 1, 400))


def test_align_zero_piece_word(tokenizer):
    """Review focus 2: a word with no pieces gets None, and the word after it still maps to its own piece."""
    enc = hf.align(["a", "​", "b"], tokenizer)
    assert enc.first_subword[0] is not None
    assert enc.first_subword[1] is None
    assert enc.input_ids[enc.first_subword[2]] == tokenizer.convert_tokens_to_ids("b")


def test_hf_softmax_trains_tiny(tiny_dataset, backbone, tmp_path):
    cfg = _write_config(tmp_path, backbone, head="softmax", epochs=2)
    model_dir = tmp_path / "model"
    metrics = runner.run_training(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")

    assert (model_dir / "model.safetensors").is_file()
    assert (model_dir / "tagger.json").is_file()
    assert (model_dir / "metrics.json").is_file()
    assert math.isfinite(metrics["dev/f1_micro"])


def test_hf_crf_trains_tiny(tiny_dataset, backbone, tmp_path, caplog):
    cfg = _write_config(tmp_path, backbone, head="crf", epochs=2)
    model_dir = tmp_path / "model"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        runner.run_training(cfg, tiny_dataset, model_dir, tmp_path / "ckpt")

    assert (model_dir / "model.safetensors").is_file()
    assert (model_dir / "metrics.json").is_file()
    losses = [float(m) for m in re.findall(r"train/loss=([-\w.+]+)", caplog.text)]
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)


def test_hf_resume(tiny_dataset, backbone, tmp_path, caplog):
    """Review focus 3: a restart resumes from ckpt_dir/last after epoch 1 and trains only epoch 2."""
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"
    runner.run_training(_write_config(tmp_path, backbone, epochs=1), tiny_dataset, model_dir, ckpt_dir)
    assert (ckpt_dir / "last").is_dir()
    caplog.clear()

    with caplog.at_level(logging.INFO, logger=LOGGER):
        runner.run_training(_write_config(tmp_path, backbone, epochs=2), tiny_dataset, model_dir, ckpt_dir)

    text = caplog.text
    assert "resumed from checkpoint after epoch 1" in text
    assert "epoch 2/2" in text
    assert "epoch 1/" not in text


@pytest.mark.mlflow
def test_hf_resume_reuses_mlflow_run(tiny_dataset, backbone, tmp_path, monkeypatch):
    """Review focus 3: the restarted job logs into the MLflow run id stored in the checkpoint dir."""
    from mlflow.tracking import MlflowClient

    uri = f"file:{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    model_dir, ckpt_dir = tmp_path / "model", tmp_path / "ckpt"

    runner.run_training(_write_config(tmp_path, backbone, epochs=1), tiny_dataset, model_dir, ckpt_dir)
    first_id = (ckpt_dir / runner.RUN_ID_FILE).read_text(encoding="utf-8").strip()
    runner.run_training(_write_config(tmp_path, backbone, epochs=2), tiny_dataset, model_dir, ckpt_dir)

    assert (ckpt_dir / runner.RUN_ID_FILE).read_text(encoding="utf-8").strip() == first_id
    run = MlflowClient(tracking_uri=uri).get_run(first_id)
    assert run.info.status == "FINISHED"


def test_hf_predict_truncation_and_empty(tiny_dataset, backbone, tmp_path):
    """Review focus 1 and 5 through the predictor: one tag per word past the model limit; [] for empty input."""
    model_dir = tmp_path / "model"
    runner.run_training(_write_config(tmp_path, backbone, epochs=1, max_length=32), tiny_dataset, model_dir,
                        tmp_path / "ckpt")
    predictor = registry.load_predictor(model_dir)

    out = predictor.predict([["a"] * 400, []])
    assert len(out[0]) == 400
    assert out[1] == []


def test_minilm_loader_branch(monkeypatch):
    """The MiniLM name loads the XLM-R slow tokenizer (converted to fast) with a BertModel."""
    from transformers import BertModel, XLMRobertaTokenizer

    name = "microsoft/Multilingual-MiniLM-L12-H384"
    calls: dict[str, object] = {}
    sentinel_tok, sentinel_model, fast_tok = object(), object(), object()

    def fake_tok(path, *args, **kwargs):
        calls["tok"] = path
        return sentinel_tok

    def fake_model(path, *args, **kwargs):
        calls["model"] = path
        return sentinel_model

    def fake_to_fast(slow):
        calls["to_fast"] = slow
        return fast_tok

    monkeypatch.setattr(XLMRobertaTokenizer, "from_pretrained", staticmethod(fake_tok))
    monkeypatch.setattr(BertModel, "from_pretrained", staticmethod(fake_model))
    monkeypatch.setattr(hf, "_to_fast", fake_to_fast)

    tokenizer, model = hf.load_backbone(name)
    assert calls == {"tok": name, "model": name, "to_fast": sentinel_tok}
    assert tokenizer is fast_tok
    assert model is sentinel_model


def test_round1_configs_load():
    """The six round-1 hf configs parse with the head, instance and batch settings from the spec."""
    from qshield.train.config import load_experiment

    root = Path(__file__).resolve().parents[2] / "configs" / "experiments" / "round1"
    names = ["mdeberta", "xlmr", "mmbert-small", "mmbert-base", "minilm", "distilmbert"]
    for name in names:
        cfg = load_experiment(root / f"{name}.yaml")
        assert cfg.family == FAMILY and cfg.head == "softmax"
        assert cfg.job.spot is False
        sizes = ("xlarge", "2xlarge")
        assert cfg.job.instance_types == [f"ml.{f}.{s}" for s in sizes for f in ("g6", "g5", "g6e")]
        if name in ("mdeberta", "xlmr", "mmbert-base"):
            assert cfg.train["batch_size"] == 16 and cfg.train["grad_accum"] == 2


def _assert_loadable(model_dir: Path) -> None:
    """The model directory loads and tags a two-word sentence with valid BIO tags."""
    out = registry.load_predictor(model_dir).predict([["a", "b"]])
    assert len(out[0]) == 2
    assert set(out[0]) <= set(BIO_TAGS)


def test_allowed_rejects_empty_allowed_set():
    """A labelled token with an empty allowed set would give a silent ~1e4 loss, so it must raise."""
    logits = torch.zeros(1, 1, len(BIO_TAGS))
    enc = hf.Encoded(input_ids=[1, 2], attention_mask=[1, 1], first_subword=[0])
    compact = hf._compact(logits, [enc])
    with pytest.raises(ValueError, match="empty allowed"):
        hf._allowed([[frozenset()]], compact)


def test_hf_writes_kk_unk_rate_to_metrics(tiny_dataset, backbone, tmp_path):
    """dev/kk_unk_rate reaches metrics.json through the family's train_metrics.json."""
    model_dir = tmp_path / "model"
    runner.run_training(_write_config(tmp_path, backbone, epochs=1), tiny_dataset, model_dir, tmp_path / "ckpt")

    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= metrics["dev/kk_unk_rate"] <= 1.0


def _constant_f1(monkeypatch) -> None:
    """Every dev evaluation returns the same f1, so no epoch after the first improves."""
    monkeypatch.setattr(hf, "split_metrics", lambda split, examples, tags: {f"{split}/f1_micro": 0.5})


def test_resume_fresh_model_dir_without_improvement(tiny_dataset, backbone, tmp_path, monkeypatch, caplog):
    """Spot restart with a fresh model_dir and no further dev gain: the best weights come from ckpt_dir/best, the
    fresh model_dir is loadable, and a resume that already early-stopped trains no more epochs."""
    _constant_f1(monkeypatch)
    ckpt_dir = tmp_path / "ckpt"
    runner.run_training(_write_config(tmp_path, backbone, epochs=1), tiny_dataset, tmp_path / "model_a", ckpt_dir)
    assert (ckpt_dir / hf.BEST_SUBDIR / "model.safetensors").is_file()

    # Epochs 2 and 3 do not improve, so the run early-stops after epoch 3 (patience 2).
    fresh = tmp_path / "model_b"
    runner.run_training(_write_config(tmp_path, backbone, epochs=3), tiny_dataset, fresh, ckpt_dir)
    assert (fresh / "model.safetensors").is_file()
    _assert_loadable(fresh)

    # The checkpoint already early-stopped at epoch 3, so a longer resume must not train epoch 4.
    caplog.clear()
    again = tmp_path / "model_c"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        runner.run_training(_write_config(tmp_path, backbone, epochs=5, name="hf-smoke-c"), tiny_dataset, again,
                            ckpt_dir)
    assert "epoch 4/5" not in caplog.text
    _assert_loadable(again)


def test_resume_past_last_epoch_publishes_best(tiny_dataset, backbone, tmp_path):
    """A checkpoint already at the last epoch trains nothing, yet a fresh model_dir still gets loadable weights."""
    ckpt_dir = tmp_path / "ckpt"
    runner.run_training(_write_config(tmp_path, backbone, epochs=2), tiny_dataset, tmp_path / "model_a", ckpt_dir)

    fresh = tmp_path / "model_b"
    runner.run_training(_write_config(tmp_path, backbone, epochs=2), tiny_dataset, fresh, ckpt_dir)
    assert (fresh / "model.safetensors").is_file()
    _assert_loadable(fresh)


def test_crf_resume_restores_transitions(tiny_dataset, backbone, tmp_path, monkeypatch):
    """A CRF run resumed from its checkpoint starts from the transitions, start and end that checkpoint saved.

    The first CRF loss of the resumed run is recorded before any optimiser step, so it sees the restored values.
    """
    from qshield.train.torch_crf import PartialCRF

    ckpt_dir = tmp_path / "ckpt"
    runner.run_training(_write_config(tmp_path, backbone, head="crf", epochs=1), tiny_dataset,
                        tmp_path / "model_a", ckpt_dir)
    saved = torch.load(ckpt_dir / "last" / "state.pt", map_location="cpu", weights_only=False)["model"]

    seen: dict[str, torch.Tensor] = {}
    original_nll = PartialCRF.nll

    def recording_nll(self, emissions, allowed, mask):
        if not seen:
            seen.update(transitions=self.transitions.detach().clone(), start=self.start.detach().clone(),
                        end=self.end.detach().clone())
        return original_nll(self, emissions, allowed, mask)

    monkeypatch.setattr(PartialCRF, "nll", recording_nll)
    runner.run_training(_write_config(tmp_path, backbone, head="crf", epochs=2), tiny_dataset,
                        tmp_path / "model_b", ckpt_dir)

    assert seen, "the resumed run never computed a CRF loss"
    for key in ("transitions", "start", "end"):
        assert torch.equal(seen[key], saved[f"crf.{key}"]), key
        assert float(seen[key].abs().max()) > 0.0, f"restored {key} is all zero"


def test_allowed_is_moved_to_the_mask_device(monkeypatch):
    # allowed_mask builds on the CPU while training keeps the batch on the GPU. CI has no GPU, so record the move.
    moves = []

    class Spy(torch.Tensor):
        def to(self, *args, **kwargs):
            moves.append(args[0])
            return super().to(*args, **kwargs)

    real = hf.allowed_mask
    monkeypatch.setattr(hf, "allowed_mask", lambda sets, width: real(sets, width).as_subclass(Spy))
    compact = hf._Compact(torch.zeros(1, 1, len(BIO_TAGS)), torch.ones(1, 1, dtype=torch.bool), [[0]])
    hf._allowed([[frozenset({"O"})]], compact)
    assert moves == [compact.mask.device]


def test_dev_evaluation_is_batched(tiny_dataset, backbone, tmp_path, monkeypatch):
    # The whole dev split (21,703 rows) in one forward ran a 24 GiB GPU out of memory.
    from qshield.train.config import load_experiment

    sizes = []
    real = hf._forward

    def spy(tagger, pad_id, device, encs):
        sizes.append(len(encs))
        return real(tagger, pad_id, device, encs)

    monkeypatch.setattr(hf, "_forward", spy)
    cfg = load_experiment(_write_config(tmp_path, backbone, epochs=1, batch_size=2))
    hf.train(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")
    assert max(sizes) == 2


def test_half_precision_checkpoint_loads_as_float32(backbone, tmp_path):
    # transformers keeps the checkpoint's dtype by default; fp16 weights break AdamW and the CPU forward.
    tokenizer, encoder = hf.load_backbone(backbone)
    half = tmp_path / "half"
    encoder.half().save_pretrained(half)
    tokenizer.save_pretrained(half)
    assert {p.dtype for p in hf.load_backbone(str(half))[1].parameters()} == {torch.float32}


def test_long_sentences_are_tagged_in_windows(tiny_dataset, backbone, tmp_path, monkeypatch):
    # Words past max_length used to be tagged O without ever reaching the model.
    cfg = _write_config(tmp_path, backbone, epochs=1, max_length=32)
    runner.run_training(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")
    predictor = registry.load_predictor(tmp_path / "model")
    seen = []
    real = hf._forward

    def spy(tagger, pad_id, device, encs):
        seen.extend(sum(pos is not None for pos in enc.first_subword) for enc in encs)
        assert all(len(enc.input_ids) <= 32 for enc in encs)
        return real(tagger, pad_id, device, encs)

    monkeypatch.setattr(hf, "_forward", spy)
    out = predictor.predict([["a"] * 100, [], ["b"]])
    assert [len(row) for row in out] == [100, 0, 1]
    assert sum(seen) == 101


def test_loaded_model_goes_to_the_available_device(tiny_dataset, backbone, tmp_path, monkeypatch):
    # Evaluation after training ran on the CPU of a billed GPU instance.
    cfg = _write_config(tmp_path, backbone, epochs=1)
    runner.run_training(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")
    asked = []
    monkeypatch.setattr(hf, "_device", lambda: asked.append(True) or torch.device("cpu"))
    registry.load_predictor(tmp_path / "model").predict([["a"]])
    assert asked


@pytest.mark.parametrize("crash_in", ["batches", "dev"])
def test_restart_resumes_inside_an_epoch(tiny_dataset, backbone, tmp_path, monkeypatch, crash_in):
    from qshield.train.config import load_experiment

    cfg = load_experiment(_write_config(tmp_path, backbone, epochs=1, batch_size=2, checkpoint_every_s=0))
    forwards = []
    real = hf._forward

    def crashing(tagger, pad_id, device, encs):
        forwards.append(tagger.training)
        if (crash_in == "batches" and len(forwards) == 3) or (crash_in == "dev" and not tagger.training):
            raise KeyboardInterrupt
        return real(tagger, pad_id, device, encs)

    monkeypatch.setattr(hf, "_forward", crashing)
    with pytest.raises(KeyboardInterrupt):
        hf.train(cfg, tiny_dataset, tmp_path / "model", tmp_path / "ckpt")
    total = sum(forwards)

    forwards.clear()
    monkeypatch.setattr(hf, "_forward", lambda *a: forwards.append(a[0].training) or real(*a))
    hf.train(cfg, tiny_dataset, tmp_path / "model2", tmp_path / "ckpt")
    batches = math.ceil(len((tiny_dataset / "train.jsonl").read_text(encoding="utf-8").splitlines()) / 2)
    assert sum(forwards) == batches - (2 if crash_in == "batches" else total)
    assert (tmp_path / "model2" / "model.safetensors").is_file()
