"""The ``rnn`` family: a word and character BiLSTM, BiGRU or ID-CNN tagger with a partial-label CRF head (spec 7).

Sentences are cut into windows of ``max_length`` words, so no word is dropped at inference. The vocabulary is built from
the train split only. Words are looked up lowercased (``Vocab.encode``).

Checkpoints go to ``ckpt_dir/last/state.pt`` after every epoch, written atomically. A rerun with the same ``ckpt_dir``
resumes after the last finished epoch. The best-dev weights are kept in ``ckpt_dir/best`` and copied to ``model_dir``
when training ends.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qshield.eval.metrics import split_metrics
from qshield.labels import BIO_TAGS
from qshield.train import registry
from qshield.train.config import ExperimentConfig
from qshield.train.data import allowed_tags, load_split
from qshield.train.rnn.model import Arch, RnnTagger
from qshield.train.rnn.vocab import FIRST_ID, PAD, UNK, Vocab, build_vocab
from qshield.train.torch_crf import allowed_mask

DEFAULTS: dict[str, Any] = {
    "lr": 1e-3,
    "crf_lr": 1e-2,
    "epochs": 30,
    "patience": 5,
    "batch_size": 32,
    "max_length": 256,
    "max_grad_norm": 5.0,
    "weight_decay": 0.01,
    "word_dropout": 0.05,
    "min_freq": 2,
    "export_onnx": True,
}
EVAL_BATCH = 32
NUM_TAGS = len(BIO_TAGS)
TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"
VOCAB_FILE = "vocab.json"
WEIGHTS_FILE = "model.safetensors"
TAGGER_FILE = "tagger.json"
CKPT_SUBDIR = "last"
CKPT_FILE = "state.pt"
BEST_SUBDIR = "best"
MODEL_KEYS = frozenset({"name"} | {f.name for f in dataclasses.fields(Arch)})

logger = logging.getLogger(__name__)


def windows(words: list[str], max_length: int) -> list[list[str]]:
    """Consecutive windows of at most ``max_length`` words. ``[]`` for no words."""
    if max_length < 1:
        raise ValueError(f"max_length must be at least 1, got {max_length}")
    return [list(words[start:end]) for start, end in _bounds(len(words), max_length)]


def _bounds(n: int, max_length: int) -> list[tuple[int, int]]:
    return [(start, min(start + max_length, n)) for start in range(0, n, max_length)]


EPOCH_POOL = 50  # batches per length-sorted pool: long enough to group lengths, short enough to keep shuffling


def epoch_batches(lengths: list[int], batch_size: int, seed: int) -> list[list[int]]:
    """Index batches for one epoch. Each index appears once. Indices are shuffled, then sorted by length inside
    consecutive pools of ``batch_size * EPOCH_POOL``, so a batch holds similar lengths and little padding. The batch
    order is shuffled last. The same seed gives the same batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    pool = batch_size * EPOCH_POOL
    batches: list[list[int]] = []
    for start in range(0, len(order), pool):
        block = sorted(order[start:start + pool], key=lambda i: lengths[i])
        batches += [block[i:i + batch_size] for i in range(0, len(block), batch_size)]
    rng.shuffle(batches)
    return batches


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _hyper(train: dict[str, Any]) -> dict[str, Any]:
    hp = {**DEFAULTS, **train}
    if int(hp["batch_size"]) < 1:
        raise ValueError("train.batch_size must be at least 1")
    if int(hp["max_length"]) < 1:
        raise ValueError("train.max_length must be at least 1")
    return hp


def _arch(model: dict[str, Any]) -> tuple[str, Arch]:
    """The model label and the ``Arch`` built from ``cfg.model``. Unknown keys raise ``ValueError``."""
    unknown = sorted(set(model) - MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown model key(s): {', '.join(unknown)}")
    overrides = {key: value for key, value in model.items() if key != "name"}
    if "dilations" in overrides:
        overrides["dilations"] = tuple(overrides["dilations"])
    try:
        arch = Arch(**overrides)
    except TypeError as exc:  # encoder or char_encoder is missing
        raise ValueError(f"model: {exc}") from None
    return str(model.get("name", arch.encoder)), arch


def _build_tagger(arch: Arch, vocab: Vocab) -> RnnTagger:
    return RnnTagger(arch, len(vocab.words) + FIRST_ID, len(vocab.chars) + FIRST_ID, NUM_TAGS)


def _batch_tensors(vocab: Vocab, sentences: list[list[str]], device: torch.device) -> tuple[torch.Tensor, ...]:
    word_ids, char_ids, lengths = vocab.encode(sentences)
    return tuple(torch.from_numpy(a).to(device) for a in (word_ids, char_ids, lengths))


def _mask(lengths: torch.Tensor, width: int) -> torch.Tensor:
    """Right-padded bool mask ``[B, width]``: True for the first ``lengths[b]`` positions of row ``b``."""
    return torch.arange(width, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def _word_dropout(word_ids: torch.Tensor, p: float) -> torch.Tensor:
    """Replace each real word id with UNK with probability ``p``. Padding stays PAD. The draw is made on the CPU so the
    result does not depend on the device."""
    if p <= 0:
        return word_ids
    drop = (torch.rand(word_ids.shape) < p).to(word_ids.device) & (word_ids != PAD)
    return word_ids.masked_fill(drop, UNK)


@torch.no_grad()
def _tag_windows(tagger: RnnTagger, vocab: Vocab, device: torch.device, batch: list[list[str]]) -> list[list[str]]:
    """Tag windows that each hold at least one word. Returns one tag list per window."""
    tagger.eval()
    out: list[list[str]] = []
    for start in range(0, len(batch), EVAL_BATCH):
        chunk = batch[start:start + EVAL_BATCH]
        word_ids, char_ids, lengths = _batch_tensors(vocab, chunk, device)
        emissions = tagger(word_ids, char_ids, lengths).float()
        paths = tagger.crf.decode(emissions, _mask(lengths, emissions.shape[1]))
        out += [[BIO_TAGS[tag_id] for tag_id in path] for path in paths]
    return out


def _tag_sentences(tagger: RnnTagger, vocab: Vocab, device: torch.device, sentences: list[list[str]],
                   max_length: int) -> list[list[str]]:
    """Tag each sentence in windows and join the windows back together. ``[]`` for an empty sentence."""
    parts = [(i, window) for i, sentence in enumerate(sentences) for window in windows(sentence, max_length)]
    tagged = _tag_windows(tagger, vocab, device, [window for _, window in parts])
    results: list[list[str]] = [[] for _ in sentences]
    for (i, _), tags in zip(parts, tagged):
        results[i] += tags
    return results


class RnnPredictor:
    """Tags pre-tokenised sentences with a saved ``rnn`` model. Empty token lists give ``[]``."""

    def __init__(self, tagger: RnnTagger, vocab: Vocab, max_length: int) -> None:
        self._tagger = tagger
        self._vocab = vocab
        self._max_length = max_length

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        device = next(self._tagger.parameters()).device
        return _tag_sentences(self._tagger, self._vocab, device, batch, self._max_length)


def _kk_unk_rate(examples: list, vocab: Vocab) -> float | None:
    """Share of kk dev words that map to UNK. None when there are no kk words."""
    total = unk = 0
    for ex in examples:
        if ex.lang != "kk":
            continue
        for word in ex.tokens:
            total += 1
            unk += int(vocab.words.get(word.lower(), UNK) == UNK)
    return unk / total if total else None


def _rng_state() -> dict[str, Any]:
    return {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}


def _restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _save_checkpoint(ckpt_dir: Path, *, epoch: int, tagger: RnnTagger, opt: torch.optim.Optimizer, best: float,
                     bad: int) -> None:
    """``epoch`` counts finished epochs. The write goes to a temporary file that then replaces the checkpoint."""
    path = ckpt_dir / CKPT_SUBDIR / CKPT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": tagger.state_dict(),
        "optimizer": opt.state_dict(),
        "best_f1": best,
        "bad_epochs": bad,
        "rng": _rng_state(),
    }
    tmp = path.with_name(CKPT_FILE + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _write_model(directory: Path, tagger: RnnTagger, vocab: Vocab, arch: Arch) -> None:
    from safetensors.torch import save_file

    state = {key: value.detach().cpu().contiguous() for key, value in tagger.state_dict().items()}
    save_file(state, str(directory / WEIGHTS_FILE))
    vocab.save(directory / VOCAB_FILE)
    (directory / TAGGER_FILE).write_text(json.dumps(dataclasses.asdict(arch), indent=2), encoding="utf-8")


def _store_best(ckpt_dir: Path, tagger: RnnTagger, vocab: Vocab, arch: Arch) -> None:
    """Persist the best-dev weights under ``ckpt_dir/best``, replacing the previous best. A spot restart gets a fresh
    ``model_dir`` but keeps ``ckpt_dir``, so the best weights must live there too."""
    best = ckpt_dir / BEST_SUBDIR
    staging = ckpt_dir / (BEST_SUBDIR + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    _write_model(staging, tagger, vocab, arch)
    shutil.rmtree(best, ignore_errors=True)
    os.replace(staging, best)


def _publish_best(ckpt_dir: Path, model_dir: Path) -> None:
    """Copy ``ckpt_dir/best`` into ``model_dir``. Called on every exit path of ``train``, including a resume that
    skips the epoch loop. Without a best copy and without weights in ``model_dir``, raise rather than leave a model
    directory that cannot be loaded."""
    best = ckpt_dir / BEST_SUBDIR
    if not best.is_dir():
        if (model_dir / WEIGHTS_FILE).is_file():
            return
        raise RuntimeError(f"no best weights in {best} to publish to {model_dir}")
    shutil.copytree(best, model_dir, dirs_exist_ok=True)


def train(cfg: ExperimentConfig, data_root: Path, model_dir: Path, ckpt_dir: Path) -> None:
    """Train the tagger described by ``cfg`` on ``train``, early-stop on ``dev/f1_micro`` and save the best weights."""
    if cfg.head != "crf":
        raise ValueError(f"the rnn family trains with the crf head, got head {cfg.head!r}")
    hp = _hyper(cfg.train)
    name, arch = _arch(cfg.model)
    model_dir, ckpt_dir, data_root = Path(model_dir), Path(ckpt_dir), Path(data_root)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    max_length = int(hp["max_length"])
    epochs = int(hp["epochs"])
    batch_size = int(hp["batch_size"])
    patience = int(hp["patience"])
    max_norm = float(hp["max_grad_norm"])
    word_dropout = float(hp["word_dropout"])
    logger.info("model %s, encoder %s, char encoder %s", name, arch.encoder, arch.char_encoder)

    torch.manual_seed(cfg.seed)
    device = _device()
    logger.info("device %s", device)
    train_ex = load_split(data_root, TRAIN_SPLIT)
    dev_ex = load_split(data_root, DEV_SPLIT)
    vocab = build_vocab([ex.tokens for ex in train_ex], min_freq=int(hp["min_freq"]))
    tagger = _build_tagger(arch, vocab).to(device)

    train_windows: list[tuple[list[str], list[frozenset[str]]]] = []
    for ex in train_ex:
        sets = allowed_tags(ex)
        train_windows += [(ex.tokens[a:b], sets[a:b]) for a, b in _bounds(len(ex.tokens), max_length)]
    window_lengths = [len(words) for words, _ in train_windows]
    dev_tokens = [ex.tokens for ex in dev_ex]
    kk_rate = _kk_unk_rate(dev_ex, vocab)
    logger.info("dev/kk_unk_rate=%s", "n/a" if kk_rate is None else f"{kk_rate:.4f}")

    crf_ids = {id(p) for p in tagger.crf.parameters()}
    rest = [p for p in tagger.parameters() if id(p) not in crf_ids]
    opt = torch.optim.AdamW(
        [
            {"params": rest, "lr": float(hp["lr"])},
            {"params": list(tagger.crf.parameters()), "lr": float(hp["crf_lr"])},
        ],
        weight_decay=float(hp["weight_decay"]),
    )
    params = list(tagger.parameters())

    start_epoch, best, bad = 0, -1.0, 0
    ckpt_path = ckpt_dir / CKPT_SUBDIR / CKPT_FILE
    if ckpt_path.is_file():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        tagger.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        _restore_rng(payload["rng"])
        start_epoch, best, bad = int(payload["epoch"]), float(payload["best_f1"]), int(payload["bad_epochs"])
        logger.info("resumed from checkpoint after epoch %d", start_epoch)

    for epoch in range(start_epoch + 1, epochs + 1):
        if bad >= patience:  # a resumed run that had already early-stopped trains nothing more
            break
        tagger.train()
        losses: list[float] = []
        skipped = 0
        for batch_idx in epoch_batches(window_lengths, batch_size, cfg.seed + epoch):
            batch = [train_windows[i] for i in batch_idx]
            word_ids, char_ids, lengths = _batch_tensors(vocab, [words for words, _ in batch], device)
            emissions = tagger(_word_dropout(word_ids, word_dropout), char_ids, lengths).float()
            width = emissions.shape[1]
            mask = _mask(lengths, width)
            allowed = torch.stack([allowed_mask(sets, width) for _, sets in batch]).to(device)
            loss = tagger.crf.nll(emissions, allowed, mask)
            opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
            if not torch.isfinite(grad_norm):  # one such step would turn every weight into NaN
                skipped += 1
                continue
            opt.step()
            losses.append(float(loss.detach()))

        if skipped:
            logger.warning("epoch %d: skipped %d step(s) with a non-finite gradient", epoch, skipped)
        mean_loss = sum(losses) / len(losses) if losses else float("nan")
        dev_tags = _tag_sentences(tagger, vocab, device, dev_tokens, max_length)
        f1 = split_metrics(DEV_SPLIT, dev_ex, dev_tags).get(f"{DEV_SPLIT}/f1_micro", 0.0)
        if f1 > best:
            best, bad = f1, 0
            _store_best(ckpt_dir, tagger, vocab, arch)
        else:
            bad += 1
        logger.info("epoch %d/%d train/loss=%.4f dev/f1_micro=%.4f", epoch, epochs, mean_loss, f1)
        _save_checkpoint(ckpt_dir, epoch=epoch, tagger=tagger, opt=opt, best=best, bad=bad)
        if bad >= patience:
            logger.info("early stop after epoch %d (no dev/f1_micro gain for %d epochs)", epoch, bad)
            break

    _publish_best(ckpt_dir, model_dir)
    if bool(hp["export_onnx"]):
        # After publish: the export reads the published weights from model_dir on CPU. A failure raises and leaves
        # them in place. It needs no qshield_model.json, which the runner writes after train returns.
        from qshield.export import rnn_onnx

        rnn_onnx.export_onnx(model_dir)
    metrics = {} if kk_rate is None else {"dev/kk_unk_rate": kk_rate}
    (model_dir / registry.TRAIN_METRICS_FILE).write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")


def load_weights(model_dir: Path) -> tuple[RnnTagger, Vocab]:
    """Rebuild the tagger and its vocabulary on CPU in eval mode. Reads no ``qshield_model.json``, so it works inside
    ``train``, before the runner writes the meta."""
    from safetensors.torch import load_file

    model_dir = Path(model_dir)
    info = json.loads((model_dir / TAGGER_FILE).read_text(encoding="utf-8"))
    info["dilations"] = tuple(info["dilations"])
    arch = Arch(**info)
    vocab = Vocab.load(model_dir / VOCAB_FILE)
    tagger = _build_tagger(arch, vocab)
    tagger.load_state_dict(load_file(str(model_dir / WEIGHTS_FILE)))
    tagger.eval()
    return tagger, vocab


def load_tagger(model_dir: Path) -> tuple[RnnTagger, Vocab, int]:
    """Rebuild the tagger on CPU in eval mode. The int is ``max_length`` from the model meta."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
    max_length = int(meta["config"]["train"].get("max_length", DEFAULTS["max_length"]))
    tagger, vocab = load_weights(model_dir)
    return tagger, vocab, max_length


def load(model_dir: Path) -> RnnPredictor:
    """Load the model directory onto the available device, ready to predict."""
    tagger, vocab, max_length = load_tagger(model_dir)
    return RnnPredictor(tagger.to(_device()), vocab, max_length)
