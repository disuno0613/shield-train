"""``qshield bench``: CPU latency and micro F1 of every variant of each trained model.

``bench_model`` benches one model directory. Each (variant, threads) pair runs in a fresh subprocess
(``qshield.bench.worker``), so its peak RSS is its own. Variants: ``torch`` (hf), ``fp32`` and ``int8`` (hf, ONNX),
``native`` (crfsuite). ``run_bench`` extracts every ``model.tar.gz`` under the given directories, writes one
``<train-job>.json`` report per model and logs one MLflow run per model to ``qshield-bench``.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from qshield import tracking
from qshield.aws.settings import AwsSettings
from qshield.train import registry

MODEL_ARCHIVE = "model.tar.gz"
BENCH_EXPERIMENT = "qshield-bench"
SPLIT = "test_realistic"
DEFAULT_WARMUP = 20
DEFAULT_ITERS = 200
WORKER_MODULE = "qshield.bench.worker"
# The SageMaker output directory of a training job is <S3OutputPath>/<job-name>/output/.
OUTPUT_DIR = "output"

logger = logging.getLogger(__name__)


def variants_for(family: str) -> tuple[str, ...]:
    if family == "hf":
        return ("torch", "fp32", "int8")
    if family == "crfsuite":
        return ("native",)
    raise ValueError(f"no benchmark variants for family {family!r}")


def _check_threads(threads: list[int]) -> None:
    if not threads:
        raise ValueError("threads must not be empty")
    bad = [t for t in threads if t < 1]
    if bad:
        raise ValueError(f"threads must be >= 1, got {bad}")


def _check_lengths(lengths: list[int]) -> None:
    if not lengths:
        raise ValueError("lengths must not be empty")
    bad = [n for n in lengths if n < 1]
    if bad:
        raise ValueError(f"lengths must be >= 1, got {bad}")


def _size_mb(model_dir: Path, variant: str) -> float:
    """On-disk size of the weight files a variant loads. The tokenizer and config are not counted."""
    from qshield.export.onnx import CRF_FILE, FP32_FILE, INT8_FILE
    from qshield.train.families.crfsuite import MODEL_FILE
    from qshield.train.families.hf import WEIGHTS_FILE

    names = {"torch": [WEIGHTS_FILE], "native": [MODEL_FILE], "fp32": [FP32_FILE], "int8": [INT8_FILE]}[variant]
    if variant in ("fp32", "int8") and (model_dir / CRF_FILE).is_file():
        names = [*names, CRF_FILE]
    return sum((model_dir / name).stat().st_size for name in names) / (1024 * 1024)


def _run_worker(request: dict[str, Any]) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="qshield-bench-") as tmp:
        request_path = Path(tmp) / "request.json"
        result_path = Path(tmp) / "result.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", WORKER_MODULE, str(request_path), str(result_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            tail = proc.stderr.strip().splitlines()[-20:]
            raise RuntimeError(
                f"benchmark of {request['variant']} at {request['threads']} thread(s) failed:\n" + "\n".join(tail)
            )
        return json.loads(result_path.read_text(encoding="utf-8"))


def bench_model(
    model_dir: Path,
    data_root: Path,
    threads: list[int],
    lengths: list[int],
    *,
    warmup: int = DEFAULT_WARMUP,
    iters: int = DEFAULT_ITERS,
) -> dict[str, float]:
    """Bench every variant of the model in ``model_dir`` at every thread count and length.

    Metric keys: ``bench/<variant>/t<threads>/len<L>/{p50_ms,p95_ms,p99_ms,throughput_per_s}``,
    ``bench/<variant>/t<threads>/rss_mb``, ``bench/<variant>/size_mb``, and
    ``bench/<variant>/test_realistic/{f1_micro,pipe_f1_micro}``. The F1 keys come from the first thread count, so
    every variant is scored once on the same data.
    """
    _check_threads(threads)
    _check_lengths(lengths)
    model_dir = Path(model_dir).resolve()
    data_root = Path(data_root).resolve()
    family = _family(model_dir)

    metrics: dict[str, float] = {}
    for variant in variants_for(family):
        metrics[f"bench/{variant}/size_mb"] = _size_mb(model_dir, variant)
        for index, count in enumerate(threads):
            result = _run_worker({
                "model_dir": str(model_dir),
                "data_root": str(data_root),
                "variant": variant,
                "threads": count,
                "lengths": lengths,
                "warmup": warmup,
                "iters": iters,
                "score": index == 0,
            })
            for key, value in result.items():
                if key.startswith(f"{SPLIT}/"):
                    metrics[f"bench/{variant}/{key}"] = value
                else:
                    metrics[f"bench/{variant}/t{count}/{key}"] = value
    return metrics


def _family(model_dir: Path) -> str:
    meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
    return str(meta["family"])


def find_archives(root: Path) -> list[Path]:
    """Every ``model.tar.gz`` under ``root``, recursively, in sorted order."""
    return sorted(Path(root).rglob(MODEL_ARCHIVE))


def extract(archive: Path, dest: Path) -> Path:
    """Extract ``archive`` into ``dest``. Members that are absolute or escape ``dest`` are refused."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (root / member.name).resolve()
            if member.name.startswith("/") or (target != root and root not in target.parents):
                raise ValueError(f"unsafe member {member.name!r} in {archive}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported member {member.name!r} in {archive}: only files and directories")
        members = tar.getmembers()
        if hasattr(tarfile, "data_filter"):
            tar.extractall(root, members=members, filter="data")
        else:  # Python 3.11.0-3.11.3 predate the extraction filters; the member checks above still apply
            tar.extractall(root, members=members)
    return dest


def train_job_name(archive: Path, models_root: Path) -> str:
    """The training job that wrote ``archive``. A SageMaker output archive sits at ``<job>/output/model.tar.gz``;
    any other archive is named after its own directory."""
    parent = Path(archive).parent
    if parent.name == OUTPUT_DIR and parent.parent.name:
        return parent.parent.name
    return parent.name or Path(models_root).name


def model_tags(meta: dict[str, Any]) -> dict[str, str]:
    """The tags of the training run, read from ``qshield_model.json`` (same values the training run logged)."""
    cfg = meta["config"]
    return {
        "family": str(meta["family"]),
        "head": str(meta["head"]),
        "model_name": str(cfg["model"].get("name", meta["family"])),
        "round": str(cfg["round"]),
        "dataset_version": str(cfg["dataset_version"]),
    }


def _usable_uri(settings: AwsSettings | None) -> str | None:
    """The MLflow URI, or None when the managed server is not ``Started`` or cannot be checked. Never starts a server."""
    uri = tracking.tracking_uri(settings)
    if uri is None:
        return None
    try:
        status = tracking.unready_status(uri, settings.session() if settings is not None else None)
    except Exception as exc:  # noqa: BLE001 - a failed check must not stop the benchmark
        logger.warning("MLflow server check failed; benchmarking without run logging: %s", exc)
        return None
    if status is not None:
        logger.warning("MLflow server %s; benchmarking without run logging", status)
        return None
    return uri


def run_bench(
    models: list[Path],
    data_root: Path,
    out_dir: Path,
    threads: list[int],
    lengths: list[int],
    *,
    settings: AwsSettings | None = None,
    warmup: int = DEFAULT_WARMUP,
    iters: int = DEFAULT_ITERS,
) -> list[Path]:
    """Bench every ``model.tar.gz`` under each directory in ``models``. Writes ``<train-job>.json`` per model into
    ``out_dir`` and returns those paths. Logging to MLflow is best effort once the reports are written."""
    _check_threads(threads)
    _check_lengths(lengths)
    archives: list[tuple[Path, Path]] = []
    for root in models:
        archives.extend((Path(root), archive) for archive in find_archives(root))
    if not archives:
        raise ValueError(f"no {MODEL_ARCHIVE} under {', '.join(str(m) for m in models)}")

    names: dict[str, Path] = {}
    for root, archive in archives:
        name = train_job_name(archive, root)
        if name in names:
            raise ValueError(f"two archives would share the report name {name!r}: {names[name]} and {archive}")
        names[name] = archive

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uri = _usable_uri(settings)
    written: list[Path] = []
    for name, archive in names.items():
        work = Path(tempfile.mkdtemp(prefix="qshield-bench-model-"))
        try:
            model_dir = extract(archive, work / name)
            meta = json.loads((model_dir / registry.META_NAME).read_text(encoding="utf-8"))
            tags = model_tags(meta)
            metrics = bench_model(model_dir, data_root, threads, lengths, warmup=warmup, iters=iters)
        finally:
            shutil.rmtree(work, ignore_errors=True)

        report = {
            "train_job": name,
            "archive": str(archive),
            "tags": tags,
            "params": {"threads": threads, "lengths": lengths},
            "metrics": metrics,
        }
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        written.append(path)
        _log(name, report, path, uri)
    return written


def _log(name: str, report: dict[str, Any], path: Path, uri: str | None) -> None:
    params = {
        "threads": ",".join(str(t) for t in report["params"]["threads"]),
        "lengths": ",".join(str(n) for n in report["params"]["lengths"]),
    }
    try:
        with tracking.start_run(
            BENCH_EXPERIMENT,
            name,
            params=params,
            tags={**report["tags"], "train_job": report["train_job"]},
            uri=uri,
        ) as run:
            if run is not None:
                run.log_metrics(report["metrics"])
                run.log_artifact(path)
    except Exception as exc:  # noqa: BLE001 - the report is already on disk
        logger.warning("MLflow logging failed for %s; the report is in %s: %s", name, path, exc)
