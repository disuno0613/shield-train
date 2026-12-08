"""The ``hf`` family: a pretrained encoder with a softmax head or a partial-label CRF head (spec 6, 7 and 12).

Transformers label the first subword of each word. Words without a first subword (truncated past ``max_length``, or
mapped to zero pieces) are predicted ``O`` and are left out of the loss. Before the loss or the CRF decode, the
first-subword emissions are compacted into a right-padded ``[B, T', K]`` tensor, because ``PartialCRF`` requires a
right-padded, contiguous mask.

Checkpoints go to ``ckpt_dir/last/state.pt`` after every epoch. A rerun with the same ``ckpt_dir`` resumes after the
last finished epoch. The best-dev weights are written to ``model_dir`` as they are found.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from qshield.data.schema import Example
from qshield.eval.metrics import split_metrics
from qshield.labels import BIO_TAGS
from qshield.train import registry
from qshield.train.config import ExperimentConfig
from qshield.train.data import allowed_tags, load_split
from qshield.train.torch_crf import PartialCRF, allowed_mask, partial_softmax_nll

MINILM = "microsoft/Multilingual-MiniLM-L12-H384"
HEADS: tuple[str, ...] = ("softmax", "crf")
DEFAULTS: dict[str, Any] = {
    "encoder_lr": 3e-5,
    "head_lr": 1e-3,
    "epochs": 5,
    "batch_size": 32,
    "grad_accum": 1,
    "warmup": 0.1,
    "max_length": 256,
    "patience": 2,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "export_onnx": True,
    "checkpoint_every_s": 900,
}
DROPOUT = 0.1
EVAL_BATCH = 32
NUM_TAGS = len(BIO_TAGS)
TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"
WEIGHTS_FILE = "model.safetensors"
TAGGER_FILE = "tagger.json"
CKPT_SUBDIR = "last"
CKPT_FILE = "state.pt"
BEST_SUBDIR = "best"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Encoded:
    """One example aligned to its encoder input. ``first_subword[k]`` is the index of word ``k``'s first piece, or
    None when the word was truncated or produced no pieces."""

    input_ids: list[int]
    attention_mask: list[int]
    first_subword: list[int | None]


def _to_fast(slow: Any) -> Any:
    """Convert a slow ``PreTrainedTokenizer`` (the MiniLM XLM-R tokenizer) to a fast one."""
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import convert_slow_tokenizer

    if isinstance(slow, PreTrainedTokenizerFast):
        return slow
    return PreTrainedTokenizerFast(
        tokenizer_object=convert_slow_tokenizer(slow),
        bos_token=slow.bos_token,
        eos_token=slow.eos_token,
        unk_token=slow.unk_token,
        sep_token=slow.sep_token,
        pad_token=slow.pad_token,
        cls_token=slow.cls_token,
        mask_token=slow.mask_token,
    )


def load_backbone(name: str, *, attn_implementation: str = "sdpa") -> tuple[Any, Any]:
    """Return ``(fast tokenizer, encoder)`` for a Hub id or a local directory.

    MiniLM uses the XLM-R tokenizer with a BERT encoder. mmBERT and ModernBERT names get ``attn_implementation``
    (``sdpa`` for training, ``eager`` for export). Anything else uses the Auto classes.
    """
    from transformers import AutoModel, AutoTokenizer, BertModel, PreTrainedTokenizerFast, XLMRobertaTokenizer

    if name == MINILM:
        return _to_fast(XLMRobertaTokenizer.from_pretrained(name)), BertModel.from_pretrained(name, dtype=torch.float32)

    kwargs: dict[str, Any] = {"dtype": torch.float32}  # some checkpoints are stored in fp16
    if "mmBERT" in name or "ModernBERT" in name:
        kwargs["attn_implementation"] = attn_implementation
    tokenizer = AutoTokenizer.from_pretrained(name)
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        tokenizer = _to_fast(tokenizer)
    return tokenizer, AutoModel.from_pretrained(name, **kwargs)


def align(words: list[str], tokenizer: Any, max_length: int = 256) -> Encoded:
    """Encode pre-tokenised words and record the first piece of each word.

    Truncation at ``max_length`` (special tokens included) leaves the later words without pieces, so their
    ``first_subword`` is None. An empty word list gives only the special tokens.
    """
    if not words:
        ids = list(tokenizer.build_inputs_with_special_tokens([]))
        return Encoded(ids, [1] * len(ids), [])
    enc = tokenizer(list(words), is_split_into_words=True, truncation=True, max_length=max_length)
    first: list[int | None] = [None] * len(words)
    for pos, word_id in enumerate(enc.word_ids()):
        if word_id is not None and first[word_id] is None:
            first[word_id] = pos
    return Encoded(list(enc["input_ids"]), list(enc["attention_mask"]), first)


def split_long(words: list[str], tokenizer: Any, max_length: int) -> list[list[str]]:
    """Cut ``words`` into consecutive windows that each fit ``max_length`` subwords, so no word is dropped at
    inference. A single word longer than a window keeps a window of its own."""
    if not words:
        return []
    pieces = [0] * len(words)
    for word_id in tokenizer(list(words), is_split_into_words=True, add_special_tokens=False,
                             verbose=False).word_ids():
        pieces[word_id] += 1
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    windows: list[list[str]] = [[]]
    used = 0
    for word, n in zip(words, pieces):
        if windows[-1] and used + n > budget:
            windows.append([])
            used = 0
        windows[-1].append(word)
        used += n
    return windows


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TokenTagger(nn.Module):
    """Encoder, dropout, a linear layer over ``num_tags`` tags, and an optional ``PartialCRF``."""

    def __init__(self, encoder: nn.Module, num_tags: int, head: str) -> None:
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head must be one of {list(HEADS)}, got {head!r}")
        self.head = head
        self.hidden = int(encoder.config.hidden_size)
        self.num_tags = num_tags
        self.encoder = encoder
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(self.hidden, num_tags)
        self.crf = PartialCRF(num_tags) if head == "crf" else None

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(hidden))


def _forward(tagger: TokenTagger, pad_id: int, device: torch.device, encs: list[Encoded]) -> torch.Tensor:
    """Padded batch forward. Returns logits ``[B, S, K]``."""
    width = max(len(enc.input_ids) for enc in encs)
    ids = torch.full((len(encs), width), pad_id, dtype=torch.long)
    att = torch.zeros((len(encs), width), dtype=torch.long)
    for b, enc in enumerate(encs):
        n = len(enc.input_ids)
        ids[b, :n] = torch.tensor(enc.input_ids, dtype=torch.long)
        att[b, :n] = 1
    return tagger(ids.to(device), att.to(device))


@dataclass
class _Compact:
    emissions: torch.Tensor  # [B, T', K]
    mask: torch.Tensor  # [B, T'] bool, right-padded and contiguous
    kept: list[list[int]]  # per example: word indices that have a first subword, in order


def _compact(logits: torch.Tensor, encs: list[Encoded]) -> _Compact:
    """Gather the first-subword logits of each example into a right-padded tensor."""
    kept = [[k for k, pos in enumerate(enc.first_subword) if pos is not None] for enc in encs]
    width = max((len(ks) for ks in kept), default=0)
    rows: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for b, (enc, ks) in enumerate(zip(encs, kept)):
        idx = torch.tensor([enc.first_subword[k] for k in ks], dtype=torch.long, device=logits.device)
        picked = logits[b].index_select(0, idx)
        rows.append(torch.cat([picked, picked.new_zeros(width - len(ks), picked.shape[-1])]))
        masks.append(torch.arange(width, device=logits.device) < len(ks))
    return _Compact(torch.stack(rows), torch.stack(masks), kept)


def _allowed(sets: list[list[frozenset[str]]], compact: _Compact) -> torch.Tensor:
    """Compacted allowed tags ``[B, T', K]``. Raises if a masked token has no allowed tag: such a token would give
    a silent loss of about 1e4."""
    width = compact.mask.shape[1]
    allowed = torch.stack([
        allowed_mask([token_sets[k] for k in ks], width) for token_sets, ks in zip(sets, compact.kept)
    ])
    allowed = allowed.to(compact.mask.device)  # built on the CPU; the batch is on the GPU
    if bool((compact.mask & ~allowed.any(dim=-1)).any()):
        raise ValueError("a labelled token has an empty allowed tag set")
    return allowed


def _loss(tagger: TokenTagger, compact: _Compact, allowed: torch.Tensor) -> torch.Tensor:
    emissions = compact.emissions.float()
    if tagger.crf is not None:
        return tagger.crf.nll(emissions, allowed, compact.mask)
    return partial_softmax_nll(emissions, allowed, compact.mask)


def _words_from_compact(tagger: TokenTagger, compact: _Compact, lengths: list[int]) -> list[list[str]]:
    """Tag per word. Words without a first subword, and words past a truncation, are ``O``."""
    emissions = compact.emissions.float()
    if tagger.crf is not None:
        paths = tagger.crf.decode(emissions, compact.mask)
    else:
        paths = [row[: len(ks)] for row, ks in zip(emissions.argmax(dim=-1).tolist(), compact.kept)]
    out: list[list[str]] = []
    for ks, path, n_words in zip(compact.kept, paths, lengths):
        tags = ["O"] * n_words
        for k, tag_id in zip(ks, path):
            tags[k] = BIO_TAGS[tag_id]
        out.append(tags)
    return out


@torch.no_grad()
def _predict_words(tagger: TokenTagger, pad_id: int, device: torch.device, encs: list[Encoded],
                   lengths: list[int]) -> list[list[str]]:
    tagger.eval()
    logits = _forward(tagger, pad_id, device, encs)
    return _words_from_compact(tagger, _compact(logits, encs), lengths)


class HfPredictor:
    """Tags pre-tokenised sentences with a saved ``hf`` model. Empty token lists give ``[]``."""

    def __init__(self, tokenizer: Any, tagger: TokenTagger, max_length: int) -> None:
        self._tokenizer = tokenizer
        self._tagger = tagger
        self._max_length = max_length
        self._pad_id = _pad_id(tokenizer)

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        results: list[list[str]] = [[] for _ in batch]
        parts = [(i, window) for i, tokens in enumerate(batch)
                 for window in split_long(tokens, self._tokenizer, self._max_length)]
        device = next(self._tagger.parameters()).device
        for start in range(0, len(parts), EVAL_BATCH):
            chunk = parts[start:start + EVAL_BATCH]
            encs = [align(window, self._tokenizer, self._max_length) for _, window in chunk]
            tags = _predict_words(self._tagger, self._pad_id, device, encs, [len(window) for _, window in chunk])
            for (i, _), row in zip(chunk, tags):
                results[i] += row
        return results


def _pad_id(tokenizer: Any) -> int:
    return int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0


def _hyper(train: dict[str, Any]) -> dict[str, Any]:
    hp = {**DEFAULTS, **train}
    if int(hp["batch_size"]) < 1 or int(hp["grad_accum"]) < 1:
        raise ValueError("train.batch_size and train.grad_accum must be at least 1")
    return hp


def _autocast(device: torch.device, bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if bf16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _kk_unk_rate(examples: list[Example], encs: list[Encoded], unk_id: int | None) -> float | None:
    """Share of kk words (with a first subword) whose first piece is the UNK id. None when there are none."""
    total = unk = 0
    for ex, enc in zip(examples, encs):
        if ex.lang != "kk":
            continue
        for pos in enc.first_subword:
            if pos is None:
                continue
            total += 1
            unk += int(enc.input_ids[pos] == unk_id)
    return unk / total if total else None


def _rng_state() -> dict[str, Any]:
    return {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}


def _restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _save_checkpoint(ckpt_dir: Path, *, epoch: int, tagger: TokenTagger, opt: torch.optim.Optimizer,
                     sched: Any, best: float, bad: int, step: int = 0, losses: list[float] | None = None) -> None:
    """``epoch`` counts finished epochs; ``step`` is how far (in examples) the next one got."""
    path = ckpt_dir / CKPT_SUBDIR / CKPT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "step": step,
        "losses": losses or [],
        "model": tagger.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "best_f1": best,
        "bad_epochs": bad,
        "rng": _rng_state(),
    }
    tmp = path.with_name(CKPT_FILE + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _save_model(model_dir: Path, tagger: TokenTagger, tokenizer: Any, name: str) -> None:
    from safetensors.torch import save_file

    state = {key: value.detach().cpu().contiguous() for key, value in tagger.state_dict().items()}
    save_file(state, str(model_dir / WEIGHTS_FILE))
    tagger.encoder.config.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    info = {"backbone": name, "head": tagger.head, "hidden": tagger.hidden, "K": tagger.num_tags}
    (model_dir / TAGGER_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")


def _store_best(ckpt_dir: Path, tagger: TokenTagger, tokenizer: Any, name: str) -> None:
    """Persist the best-dev weights under ``ckpt_dir/best``, replacing the previous best atomically. A spot restart
    gets a fresh ``model_dir`` but keeps ``ckpt_dir``, so the best weights must live there too."""
    best = ckpt_dir / BEST_SUBDIR
    staging = ckpt_dir / (BEST_SUBDIR + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    _save_model(staging, tagger, tokenizer, name)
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
    """Fine-tune ``cfg.model["name"]`` on ``train``, early-stop on ``dev/f1_micro`` and save the best weights."""
    hp = _hyper(cfg.train)
    model_dir, ckpt_dir, data_root = Path(model_dir), Path(ckpt_dir), Path(data_root)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    name = str(cfg.model["name"])
    max_length = int(hp["max_length"])
    epochs = int(hp["epochs"])
    batch_size = int(hp["batch_size"])
    accum = int(hp["grad_accum"])
    patience = int(hp["patience"])

    torch.manual_seed(cfg.seed)
    device = _device()
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer, encoder = load_backbone(name)
    tagger = TokenTagger(encoder, NUM_TAGS, cfg.head).to(device)
    pad_id = _pad_id(tokenizer)

    train_ex = load_split(data_root, TRAIN_SPLIT)
    dev_ex = load_split(data_root, DEV_SPLIT)
    train_encs = [align(ex.tokens, tokenizer, max_length) for ex in train_ex]
    train_sets = [allowed_tags(ex) for ex in train_ex]
    dev_encs = [align(ex.tokens, tokenizer, max_length) for ex in dev_ex]
    dev_lengths = [len(ex.tokens) for ex in dev_ex]
    kk_rate = _kk_unk_rate(dev_ex, dev_encs, tokenizer.unk_token_id)
    logger.info("dev/kk_unk_rate=%s", _format_rate(kk_rate))

    head_params = [p for n, p in tagger.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": list(tagger.encoder.parameters()), "lr": float(hp["encoder_lr"])},
            {"params": head_params, "lr": float(hp["head_lr"])},
        ],
        weight_decay=float(hp["weight_decay"]),
    )
    steps_per_epoch = math.ceil(math.ceil(len(train_ex) / batch_size) / accum)
    total_steps = max(1, steps_per_epoch * epochs)
    sched = _linear_warmup(opt, int(float(hp["warmup"]) * total_steps), total_steps)

    start_epoch, best, bad = 0, -1.0, 0
    resume_step, resume_losses = 0, []
    every_s = float(hp["checkpoint_every_s"])
    ckpt_path = ckpt_dir / CKPT_SUBDIR / CKPT_FILE
    if ckpt_path.is_file():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        tagger.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        sched.load_state_dict(payload["scheduler"])
        _restore_rng(payload["rng"])
        start_epoch, best, bad = int(payload["epoch"]), float(payload["best_f1"]), int(payload["bad_epochs"])
        resume_step, resume_losses = int(payload.get("step", 0)), list(payload.get("losses", []))
        logger.info("resumed from checkpoint after epoch %d, example %d of the next", start_epoch, resume_step)

    max_norm = float(hp["max_grad_norm"])
    params = [p for p in tagger.parameters() if p.requires_grad]
    for epoch in range(start_epoch + 1, epochs + 1):
        if bad >= patience:  # a resumed run that had already early-stopped trains nothing more
            break
        tagger.train()
        order = list(range(len(train_ex)))
        random.Random(cfg.seed + epoch).shuffle(order)
        losses: list[float] = resume_losses
        first, resume_step, resume_losses = resume_step, 0, []
        pending = 0
        saved_at = time.monotonic()
        opt.zero_grad()
        for start in range(first, len(order), batch_size):
            idx = order[start:start + batch_size]
            encs = [train_encs[i] for i in idx]
            with _autocast(device, bf16):
                logits = _forward(tagger, pad_id, device, encs)
            compact = _compact(logits.float(), encs)
            if not bool(compact.mask.any()):
                continue
            allowed = _allowed([train_sets[i] for i in idx], compact)
            loss = _loss(tagger, compact, allowed)
            (loss / accum).backward()
            losses.append(float(loss.detach()))
            pending += 1
            if pending == accum:
                _step(opt, sched, params, max_norm)
                pending = 0
                if time.monotonic() - saved_at >= every_s:  # only on a step boundary: no gradients are pending
                    _save_checkpoint(ckpt_dir, epoch=epoch - 1, tagger=tagger, opt=opt, sched=sched, best=best,
                                     bad=bad, step=start + batch_size, losses=losses)
                    saved_at = time.monotonic()
        if pending:
            _step(opt, sched, params, max_norm)

        mean_loss = sum(losses) / len(losses) if losses else float("nan")
        # Before dev evaluation, so a failure there does not lose the epoch.
        _save_checkpoint(ckpt_dir, epoch=epoch - 1, tagger=tagger, opt=opt, sched=sched, best=best, bad=bad,
                         step=len(order), losses=losses)
        dev_tags = []
        with _autocast(device, bf16):
            for start in range(0, len(dev_encs), batch_size):  # one batch of all of dev does not fit on the GPU
                chunk = slice(start, start + batch_size)
                dev_tags += _predict_words(tagger, pad_id, device, dev_encs[chunk], dev_lengths[chunk])
        f1 = split_metrics(DEV_SPLIT, dev_ex, dev_tags).get(f"{DEV_SPLIT}/f1_micro", 0.0)
        if f1 > best:
            best, bad = f1, 0
            _store_best(ckpt_dir, tagger, tokenizer, name)
        else:
            bad += 1
        logger.info("epoch %d/%d train/loss=%.4f dev/f1_micro=%.4f", epoch, epochs, mean_loss, f1)
        _save_checkpoint(ckpt_dir, epoch=epoch, tagger=tagger, opt=opt, sched=sched, best=best, bad=bad)
        if bad >= patience:
            logger.info("early stop after epoch %d (no dev/f1_micro gain for %d epochs)", epoch, bad)
            break

    _publish_best(ckpt_dir, model_dir)
    if bool(hp["export_onnx"]):
        # After publish: the export reads the published torch weights. A failure raises and leaves them in place.
        from qshield.export import onnx as onnx_export

        onnx_export.export_onnx(model_dir)
    metrics = {} if kk_rate is None else {"dev/kk_unk_rate": kk_rate}
    (model_dir / registry.TRAIN_METRICS_FILE).write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")


def _step(opt: torch.optim.Optimizer, sched: Any, params: list[nn.Parameter], max_norm: float) -> None:
    torch.nn.utils.clip_grad_norm_(params, max_norm)
    opt.step()
    sched.step()
    opt.zero_grad()


def _linear_warmup(opt: torch.optim.Optimizer, warmup: int, total: int) -> Any:
    from transformers import get_linear_schedule_with_warmup

    return get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=total)


def _format_rate(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.4f}"


def load(model_dir: Path) -> HfPredictor:
    """Rebuild the tagger from ``config.json`` and ``model.safetensors`` on CPU. Words without a first subword get
    ``O``. Torch thread count is left to the caller."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
    max_length = int(meta["config"]["train"].get("max_length", DEFAULTS["max_length"]))
    info = json.loads((model_dir / TAGGER_FILE).read_text(encoding="utf-8"))

    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_dir))
    tagger = TokenTagger(encoder, int(info["K"]), str(info["head"]))
    tagger.load_state_dict(load_file(str(model_dir / WEIGHTS_FILE)))
    tagger.to(_device()).eval()
    return HfPredictor(tokenizer, tagger, max_length)
