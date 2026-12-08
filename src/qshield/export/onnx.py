"""ONNX export of the ``hf`` family (fp32 and dynamic int8) and the predictors that read the exported files.

``export_onnx`` writes into a staging directory inside ``model_dir`` and moves each file into ``model_dir`` only after
every file is written. A failed export therefore leaves the published torch model, and any ONNX files from an earlier
export, as they were. The CRF parameters go to ``crf.npz`` for a CRF head; decoding uses ``viterbi_np``, the same
decoder as ``PartialCRF.decode``.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from qshield.labels import BIO_TAGS
from qshield.train import registry
from qshield.train.decode import viterbi_np
from qshield.train.families import hf

OPSET = 17
FP32_FILE = "model.onnx"
INT8_FILE = "model.int8.onnx"
CRF_FILE = "crf.npz"
STAGING_PREFIX = ".onnx-"
INPUTS = ("input_ids", "attention_mask")
OUTPUT = "logits"
TRACE_WIDTH = 8



def load_tagger(model_dir: Path) -> hf.TokenTagger:
    """Rebuild the tagger from ``model_dir`` on CPU in eval mode, with eager attention so the graph exports cleanly."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    model_dir = Path(model_dir)
    info = json.loads((model_dir / hf.TAGGER_FILE).read_text(encoding="utf-8"))
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_dir), attn_implementation="eager")
    tagger = hf.TokenTagger(encoder, int(info["K"]), str(info["head"]))
    tagger.load_state_dict(load_file(str(model_dir / hf.WEIGHTS_FILE)))
    tagger.eval()
    return tagger


def _export_fp32(tagger: hf.TokenTagger, path: Path) -> None:
    ids = torch.ones((1, TRACE_WIDTH), dtype=torch.long)
    att = torch.ones((1, TRACE_WIDTH), dtype=torch.long)
    dynamic = {name: {0: "batch", 1: "seq"} for name in (*INPUTS, OUTPUT)}
    torch.onnx.export(
        tagger,
        (ids, att),
        str(path),
        input_names=list(INPUTS),
        output_names=[OUTPUT],
        dynamic_axes=dynamic,
        opset_version=OPSET,
        dynamo=False,
        do_constant_folding=True,
    )


def _quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def _save_crf(tagger: hf.TokenTagger, path: Path) -> None:
    assert tagger.crf is not None
    np.savez(
        path,
        transitions=tagger.crf.transitions.detach().cpu().double().numpy(),
        start=tagger.crf.start.detach().cpu().double().numpy(),
        end=tagger.crf.end.detach().cpu().double().numpy(),
    )


def export_onnx(model_dir: Path) -> dict[str, Path]:
    """Write ``model.onnx`` (fp32), ``model.int8.onnx`` (dynamic int8) and, for a CRF head, ``crf.npz`` into
    ``model_dir``. Returns the written paths keyed by ``fp32``, ``int8`` and ``crf``.

    Any failure raises, removes the staging directory, and leaves the other files in ``model_dir`` untouched.
    """
    model_dir = Path(model_dir)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=model_dir))
    try:
        tagger = load_tagger(model_dir)
        _export_fp32(tagger, staging / FP32_FILE)
        _quantize(staging / FP32_FILE, staging / INT8_FILE)
        names = {"fp32": FP32_FILE, "int8": INT8_FILE}
        if tagger.crf is not None:
            _save_crf(tagger, staging / CRF_FILE)
            names["crf"] = CRF_FILE
        for name in names.values():
            os.replace(staging / name, model_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {key: model_dir / name for key, name in names.items()}


class OnnxPredictor:
    """Tags pre-tokenised sentences with an exported model. Same contract as ``hf.HfPredictor``: one tag per token,
    and ``[]`` for an empty token list. Words without a first subword are ``O``."""

    def __init__(self, model_dir: Path, variant: str, threads: int) -> None:
        import onnxruntime as ort
        from transformers import PreTrainedTokenizerFast

        if variant not in ("fp32", "int8"):
            raise ValueError(f"variant must be 'fp32' or 'int8', got {variant!r}")
        if int(threads) < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        model_dir = Path(model_dir)
        path = model_dir / (FP32_FILE if variant == "fp32" else INT8_FILE)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; export the model first")
        meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
        info = json.loads((model_dir / hf.TAGGER_FILE).read_text(encoding="utf-8"))
        self._max_length = int(meta["config"]["train"].get("max_length", hf.DEFAULTS["max_length"]))
        self._head = str(info["head"])
        self._tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
        self._pad_id = hf._pad_id(self._tokenizer)

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self._transitions: np.ndarray | None = None
        self._start: np.ndarray | None = None
        self._end: np.ndarray | None = None
        if self._head == "crf":
            with np.load(model_dir / CRF_FILE) as npz:
                self._transitions = npz["transitions"]
                self._start = npz["start"]
                self._end = npz["end"]

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        results: list[list[str]] = [[] for _ in batch]
        parts = [(i, window) for i, tokens in enumerate(batch)
                 for window in hf.split_long(tokens, self._tokenizer, self._max_length)]
        for start in range(0, len(parts), hf.EVAL_BATCH):
            chunk = parts[start:start + hf.EVAL_BATCH]
            encs = [hf.align(window, self._tokenizer, self._max_length) for _, window in chunk]
            logits = self._run(encs)
            for (i, window), enc, emissions in zip(chunk, encs, logits):
                results[i] += self._tags(enc, emissions, len(window))
        return results

    def _run(self, encs: list[hf.Encoded]) -> np.ndarray:
        width = max(len(enc.input_ids) for enc in encs)
        ids = np.full((len(encs), width), self._pad_id, dtype=np.int64)
        att = np.zeros((len(encs), width), dtype=np.int64)
        for b, enc in enumerate(encs):
            n = len(enc.input_ids)
            ids[b, :n] = enc.input_ids
            att[b, :n] = 1
        (logits,) = self._session.run([OUTPUT], {"input_ids": ids, "attention_mask": att})
        return logits

    def _tags(self, enc: hf.Encoded, emissions: np.ndarray, n_words: int) -> list[str]:
        kept = [(k, pos) for k, pos in enumerate(enc.first_subword) if pos is not None]
        tags = ["O"] * n_words
        if not kept:
            return tags
        picked = emissions[[pos for _, pos in kept]]
        if self._head == "crf":
            assert self._transitions is not None and self._start is not None and self._end is not None
            path: list[int] = viterbi_np(picked, self._transitions, self._start, self._end)
        else:
            path = picked.argmax(axis=-1).tolist()
        for (k, _), tag_id in zip(kept, path):
            tags[k] = BIO_TAGS[tag_id]
        return tags
