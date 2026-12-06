"""One benchmark subprocess: a single (variant, threads) pair of one model directory.

``run.bench_model`` starts ``python -m qshield.bench.worker REQUEST RESULT`` for every pair, so each variant gets a fresh
process and its own peak RSS. The request and result are JSON files, because stdout also carries library logs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from qshield.bench.latency import make_inputs, max_inputs, measure, pipeline_call
from qshield.eval.metrics import split_metrics
from qshield.eval.pipeline import pipeline_metrics
from qshield.train.data import load_split
from qshield.train.registry import load_predictor

SPLIT = "test_realistic"
SCORE_CHUNK = 32
INPUT_COUNT = 50
_BYTES_PER_MB = 1024 * 1024


def _quality(predictor: Any, data_root: Path) -> dict[str, float]:
    """Model-only and pipeline micro F1 on the benchmark split, through the same predictor the latency uses."""
    examples = load_split(data_root, SPLIT)
    pred: list[list[str]] = []
    for start in range(0, len(examples), SCORE_CHUNK):
        batch = [ex.tokens for ex in examples[start:start + SCORE_CHUNK]]
        out = predictor.predict(batch)
        if len(out) != len(batch):
            raise ValueError(f"predictor returned {len(out)} rows for a batch of {len(batch)}")
        pred.extend(out)
    metrics = split_metrics(SPLIT, examples, pred)
    pipe, _ = pipeline_metrics(SPLIT, examples, pred)
    merged = {**metrics, **pipe}
    # Every test_realistic key: the report needs the Cyrillic aggregate, per-label and per-script F1 of each variant.
    return {key: value for key, value in merged.items() if key.startswith(f"{SPLIT}/")}


def run_request(request: dict[str, Any]) -> dict[str, float]:
    """Measure one (variant, threads) pair. Returns flat keys: ``len<L>/<stat>``, ``rss_mb``, and (when ``score``)
    every ``test_realistic/*`` quality key (micro, pipeline, Cyrillic, per-label and per-script F1)."""
    threads = int(request["threads"])
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    variant = str(request["variant"])
    model_dir = Path(request["model_dir"])
    data_root = Path(request["data_root"])
    lengths = [int(n) for n in request["lengths"]]

    if variant == "torch":
        # The torch predictor ignores ``threads``, so the thread count is set here.
        import torch

        torch.set_num_threads(threads)
    loader_variant = "torch" if variant == "native" else variant
    predictor = load_predictor(model_dir, variant=loader_variant, threads=threads)
    call = pipeline_call(predictor)

    import psutil

    process = psutil.Process()
    peak = [process.memory_info().rss]

    def sample_rss() -> None:
        peak[0] = max(peak[0], process.memory_info().rss)

    texts = [ex.text for ex in load_split(data_root, SPLIT)]
    out: dict[str, float] = {}
    for length in lengths:
        # A small benchmark split can give fewer than INPUT_COUNT distinct windows; use as many as it has.
        available = max_inputs(texts, length)
        if available < 1:
            raise ValueError(f"{SPLIT} holds fewer than {length} pre-tokens: drop --lengths {length}")
        inputs = make_inputs(texts, length, count=min(INPUT_COUNT, available))
        stats = measure(call, inputs, warmup=int(request["warmup"]), iters=int(request["iters"]), after=sample_rss)
        for key, value in stats.items():
            out[f"len{length}/{key}"] = value
    out["rss_mb"] = peak[0] / _BYTES_PER_MB
    if request.get("score"):
        out.update(_quality(predictor, data_root))
    return out


def main(argv: list[str]) -> int:
    request_path, result_path = Path(argv[0]), Path(argv[1])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    result_path.write_text(json.dumps(run_request(request), sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
