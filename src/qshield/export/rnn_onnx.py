"""ONNX export of the ``rnn`` family (fp32 and dynamic int8) and the predictor that reads the exported files.

``export_onnx`` reads only the published weights, the vocabulary and the tagger config, never ``qshield_model.json``, so
``rnn.train`` can call it before the runner writes the meta. Each file goes to a staging directory inside ``model_dir``
and is moved into place only after every file is written, as in ``qshield.export.onnx``. The CRF parameters use the same
``crf.npz`` keys, and decoding uses ``viterbi_np``.

int8 quantizes only MatMul, Gemm, LSTM and Gather. int8 shrinks every encoder, mainly through the word embedding table
(Gather). GRU and Conv weights stay float, because GRU has no dynamic quantization and onnxruntime's CPU provider has no
signed-int8 ``ConvInteger``, so their compute is not quantized. int8 files can be larger only for tiny test models,
where the fixed graph overhead outweighs the savings.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from qshield.export.onnx import CRF_FILE, FP32_FILE, INT8_FILE, OPSET, STAGING_PREFIX, _save_crf
from qshield.labels import BIO_TAGS
from qshield.train import registry
from qshield.train.decode import viterbi_np
from qshield.train.families import rnn
from qshield.train.rnn.vocab import Vocab

OUTPUT = "logits"
INPUTS = ("word_ids", "char_ids", "lengths")
QUANTIZED_OPS = ["MatMul", "Gemm", "LSTM", "Gather"]
# The trace is one sentence of TRACE_WIDTH words. Each word has TRACE_CHARS characters, and the last few words are
# padded, so the character lengths differ and the trace keeps the sort that packing does at run time.
TRACE_WIDTH = 8
TRACE_CHARS = 6


def _export_fp32(tagger: rnn.RnnTagger, path: Path) -> None:
    word_ids = torch.ones((1, TRACE_WIDTH), dtype=torch.long)
    char_ids = torch.zeros((1, TRACE_WIDTH, TRACE_CHARS), dtype=torch.long)
    for t in range(TRACE_WIDTH):
        char_ids[0, t, : 1 + t % TRACE_CHARS] = 2  # a varying number of real characters per word
    lengths = torch.full((1,), TRACE_WIDTH, dtype=torch.long)
    dynamic = {
        "word_ids": {0: "batch", 1: "seq"},
        "char_ids": {0: "batch", 1: "seq", 2: "chars"},
        "lengths": {0: "batch"},
        OUTPUT: {0: "batch", 1: "seq"},
    }
    torch.onnx.export(
        tagger,
        (word_ids, char_ids, lengths),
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

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=QUANTIZED_OPS)


def export_onnx(model_dir: Path) -> dict[str, Path]:
    """Write ``model.onnx`` (fp32), ``model.int8.onnx`` (dynamic int8) and ``crf.npz`` into ``model_dir``. Returns the
    written paths keyed by ``fp32``, ``int8`` and ``crf``.

    The model is rebuilt on CPU, so a model trained on a GPU exports the same way. Any failure raises, removes the
    staging directory, and leaves the other files in ``model_dir`` untouched.
    """
    model_dir = Path(model_dir)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=model_dir))
    try:
        tagger, _ = rnn.load_weights(model_dir)
        _export_fp32(tagger, staging / FP32_FILE)
        _quantize(staging / FP32_FILE, staging / INT8_FILE)
        _save_crf(tagger, staging / CRF_FILE)
        names = {"fp32": FP32_FILE, "int8": INT8_FILE, "crf": CRF_FILE}
        for name in names.values():
            os.replace(staging / name, model_dir / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {key: model_dir / name for key, name in names.items()}


class RnnOnnxPredictor:
    """Tags pre-tokenised sentences with an exported ``rnn`` model. Same contract as ``rnn.RnnPredictor``: one tag per
    token, and ``[]`` for an empty token list. Sentences longer than ``max_length`` are cut into windows, as in
    training."""

    def __init__(self, model_dir: Path, variant: str, threads: int) -> None:
        import onnxruntime as ort

        if variant not in ("fp32", "int8"):
            raise ValueError(f"variant must be 'fp32' or 'int8', got {variant!r}")
        if int(threads) < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")
        model_dir = Path(model_dir)
        path = model_dir / (FP32_FILE if variant == "fp32" else INT8_FILE)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; export the model first")
        meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
        self._max_length = int(meta["config"]["train"].get("max_length", rnn.DEFAULTS["max_length"]))
        self._vocab = Vocab.load(model_dir / rnn.VOCAB_FILE)

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        with np.load(model_dir / CRF_FILE) as npz:
            self._transitions = npz["transitions"]
            self._start = npz["start"]
            self._end = npz["end"]

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        results: list[list[str]] = [[] for _ in batch]
        parts = [(i, window) for i, sentence in enumerate(batch)
                 for window in rnn.windows(sentence, self._max_length)]
        for start in range(0, len(parts), rnn.EVAL_BATCH):
            chunk = parts[start:start + rnn.EVAL_BATCH]
            word_ids, char_ids, lengths = self._vocab.encode([window for _, window in chunk])
            (logits,) = self._session.run(
                [OUTPUT], {"word_ids": word_ids, "char_ids": char_ids, "lengths": lengths}
            )
            for (i, window), emissions in zip(chunk, logits):
                path = viterbi_np(emissions[: len(window)], self._transitions, self._start, self._end)
                results[i] += [BIO_TAGS[tag_id] for tag_id in path]
        return results
