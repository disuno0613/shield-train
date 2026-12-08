"""Command-line entry points: ``qshield build-dataset``, ``build-unlabeled``, ``check-rules``,
``fetch``, ``train``, ``eval regression``, ``aws sync-outputs``, ``dataset`` and ``raw``."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

import typer
from botocore.exceptions import BotoCoreError, ClientError

from qshield.aws import codebuild as codebuild_mod
from qshield.aws import image as image_mod
from qshield.aws.image import KINDS, DirtyTreeError
from qshield.aws.jobs import (
    JobSpec,
    JobSpecError,
    LaunchError,
    PreflightError,
    TERMINAL_STATES,
    TokenInSpecError,
    describe_job,
    launch,
    preflight,
    quota_name_for,
    resolve_command,
)
from qshield.aws.secrets import SecretError, get_hf_token
from qshield.aws.settings import DEFAULT_CONFIG, LOCAL_CONFIG_NAME, AwsSettings, SettingsError, sync_outputs
from qshield.aws.storage import (
    init_cache,
    InvalidVersionError,
    ManifestError,
    RawPushError,
    VersionExistsError,
    list_datasets,
    pull_dataset,
    pull_raw,
    push_dataset,
    push_raw,
    verify_dataset,
)
from qshield import report as round_report
from qshield.bench.run import run_bench
from qshield.data import fetch as fetch_data
from qshield.data.build import build_dataset, load_build_config
from qshield import tracking
from qshield.data.schema import read_jsonl, text_hash
from qshield.data.unlabeled import build_unlabeled, source_version, write_unlabeled_stats
from qshield.eval.regression import load_cases, run_regression
from qshield.rules.engine import apply_rules
from qshield.train.config import ExperimentConfig, apply_overrides, load_experiment
from qshield.train.launch import (
    BENCH_INSTANCE,
    DEFAULT_DATASET_VERSION,
    SweepRow,
    bench_spec,
    job_spec_for,
    new_rows,
    quota_values,
    run_sweep,
    running_counts,
    sweep_record,
)
from qshield.train.registry import load_predictor
from qshield.train.runner import run_training

app = typer.Typer(help="QShield multilingual PII NER data tooling.", no_args_is_help=True)
aws_app = typer.Typer(help="AWS MLOps helpers.", no_args_is_help=True)
app.add_typer(aws_app, name="aws")
dataset_app = typer.Typer(help="Immutable dataset versions in S3.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
raw_app = typer.Typer(help="Raw-data sync with S3.", no_args_is_help=True)
app.add_typer(raw_app, name="raw")
image_app = typer.Typer(help="Container images for SageMaker jobs.", no_args_is_help=True)
app.add_typer(image_app, name="image")
jobs_app = typer.Typer(help="SageMaker job status.", no_args_is_help=True)
app.add_typer(jobs_app, name="jobs")
mlflow_app = typer.Typer(help="SageMaker managed MLflow tracking server.", no_args_is_help=True)
app.add_typer(mlflow_app, name="mlflow")
eval_app = typer.Typer(help="Evaluate a trained model directory.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")

# Failures that are reported as one ``error:`` line with exit code 1, never as a traceback.
_CLI_ERRORS = (
    VersionExistsError,
    ManifestError,
    RawPushError,
    SettingsError,
    ClientError,
    BotoCoreError,
    InvalidVersionError,
    DirtyTreeError,
    JobSpecError,
    LaunchError,
    PreflightError,
    TokenInSpecError,
)


def _build_overrides(raw_root: Path | None, out_root: Path | None, version: str | None) -> dict[str, object]:
    """Top-level BuildConfig fields given on the command line. Unset options are left to the YAML."""
    overrides: dict[str, object] = {}
    if raw_root is not None:
        overrides["raw_root"] = raw_root
    if out_root is not None:
        overrides["out_root"] = out_root
    if version is not None:
        overrides["version"] = version
    return overrides


@app.command("build-dataset")
def build_dataset_cmd(
    config: Path,
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip the LLM step and omit test_realistic."),
    raw_root: Path | None = typer.Option(None, "--raw-root", help="Override raw_root from CONFIG."),
    out_root: Path | None = typer.Option(None, "--out-root", help="Override out_root from CONFIG."),
    version: str | None = typer.Option(None, "--version", help="Override version from CONFIG."),
    llm_cache: Path | None = typer.Option(None, "--llm-cache", help="LLM reply cache directory (llm.cache_dir)."),
    llm_cache_seed: Path | None = typer.Option(
        None, "--llm-cache-seed", help="Read-only seed for the LLM cache (llm.seed_dir)."
    ),
) -> None:
    """Build the labelled dataset described by CONFIG."""
    cfg = load_build_config(config, **_build_overrides(raw_root, out_root, version))
    if no_llm:
        cfg.llm = dataclasses.replace(cfg.llm, enabled=False)
    llm_changes: dict[str, object] = {}
    if llm_cache is not None:
        llm_changes["cache_dir"] = str(llm_cache)
    if llm_cache_seed is not None:
        llm_changes["seed_dir"] = llm_cache_seed
    if llm_changes:
        cfg.llm = dataclasses.replace(cfg.llm, **llm_changes)
    out = build_dataset(cfg, settings=_optional_settings())
    typer.echo(f"wrote {out}")


@app.command("build-unlabeled")
def build_unlabeled_cmd(
    config: Path,
    raw_root: Path | None = typer.Option(None, "--raw-root", help="Override raw_root from CONFIG."),
    out_root: Path | None = typer.Option(None, "--out-root", help="Override out_root from CONFIG."),
    version: str | None = typer.Option(None, "--version", help="Override version from CONFIG."),
    dataset_dir: Path | None = typer.Option(
        None,
        "--dataset-dir",
        help="Built dataset to read dev and test texts from. Writes <out_root>/<version>/ with a stats.json manifest.",
    ),
) -> None:
    """Write the unlabeled corpus next to a built dataset, excluding every dev and test text."""
    cfg = load_build_config(config, **_build_overrides(raw_root, out_root, version))
    source_dir = dataset_dir if dataset_dir is not None else cfg.out_root / cfg.version
    test_files = sorted(source_dir.glob("test_*.jsonl"))
    if not (source_dir / "dev.jsonl").is_file() or not test_files:
        _fail(
            ValueError(
                f"{source_dir} must hold dev.jsonl and at least one test_*.jsonl: without them the unlabeled corpus "
                "could contain dev or test text"
            )
        )
    eval_files = [source_dir / "dev.jsonl", *test_files]
    exclude = {text_hash(ex.text) for path in eval_files for ex in read_jsonl(path)}
    out_dir = cfg.out_root / cfg.version
    out_dir.mkdir(parents=True, exist_ok=True)
    out = build_unlabeled(
        cfg.unlabeled.langs,
        out_dir / "unlabeled.jsonl",
        cfg.unlabeled.chars_per_lang,
        exclude,
        random.Random(cfg.seed),
    )
    typer.echo(f"wrote {out}")
    if dataset_dir is not None:
        stats = write_unlabeled_stats(out, cfg.version, source_version(dataset_dir), len(exclude))
        typer.echo(f"wrote {stats}")


@app.command("check-rules")
def check_rules(text: str) -> None:
    """Print the rule-engine entities for TEXT (no model spans), for manual inspection."""
    for ent in apply_rules(text, []):
        typer.echo(f"{ent.type}\t{ent.start}\t{ent.end}\t{ent.text}")


@app.command("fetch")
def fetch_cmd(
    sources: list[str] = typer.Argument(..., help="Sources to fetch; see fetch.SOURCES."),
    raw_root: Path = typer.Option(Path("data/raw"), "--raw-root", help="Where the loader layout is written."),
) -> None:
    """Download SOURCE... and normalise them into RAW_ROOT."""
    _load_dotenv(Path(".env"))
    unknown = [s for s in sources if s not in fetch_data.SOURCES]
    if unknown:
        typer.echo(f"error: unknown source(s) {', '.join(unknown)}; choose from {', '.join(fetch_data.SOURCES)}", err=True)
        raise typer.Exit(2)

    settings: AwsSettings | None = None
    for source in sources:
        token = None
        if fetch_data.SOURCES[source].gated:
            try:
                if settings is None:
                    settings = _fetch_settings()
                token = get_hf_token(settings)
            except (SettingsError, SecretError) as exc:
                typer.echo(f"error: {exc}", err=True)
                raise typer.Exit(1) from None
        try:
            out = fetch_data.fetch(source, raw_root, token)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from None
        typer.echo(f"wrote {out}")


@aws_app.command("init-cache")
def init_cache_cmd() -> None:
    """Create the empty LLM cache marker so the first build-dataset can start. Safe to re-run."""
    try:
        created = init_cache(AwsSettings.load())
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo("created cache marker" if created else "cache marker already exists")


@aws_app.command("sync-outputs")
def sync_outputs_cmd(
    stack: str | None = typer.Option(None, "--stack", help="CloudFormation stack (default: configs/aws.yaml)."),
) -> None:
    """Write the outputs of the CloudFormation stack to configs/aws.local.yaml."""
    try:
        base = AwsSettings.load(require_outputs=False)
        local_path = DEFAULT_CONFIG.parent / LOCAL_CONFIG_NAME
        settings = sync_outputs(stack or base.stack_name, base.region, local_path, profile=base.profile)
    except (SettingsError, ClientError, BotoCoreError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"wrote {local_path} for stack {settings.stack_name}")


def _check_image_kind(kind: str) -> None:
    if kind not in KINDS:
        typer.echo(
            f"error: unknown image kind {kind!r}; choose from {', '.join(KINDS)}",
            err=True,
        )
        raise typer.Exit(2)


@image_app.command("build")
def image_build(
    kind: str,
    allow_dirty: bool = typer.Option(
        False,
        "--allow-dirty",
        help="Tag a tree with uncommitted changes as <sha>-dirty.",
    ),
    local: bool = typer.Option(False, "--local", help="Build with local Docker instead; nothing is pushed."),
) -> None:
    """Build the KIND image (cpu or gpu) in AWS CodeBuild and push it to ECR."""
    _check_image_kind(kind)
    try:
        tag = image_mod.image_tag(allow_dirty)
        if local:
            ref = image_mod.build_image(kind, tag)
        else:
            uri = codebuild_mod.build_remote(kind, tag, AwsSettings.load(), echo=typer.echo)
    except (
        DirtyTreeError,
        SettingsError,
        codebuild_mod.RemoteBuildError,
        ClientError,
        BotoCoreError,
        subprocess.CalledProcessError,
        OSError,
    ) as exc:
        _fail(exc)
    typer.echo(f"built {ref}" if local else f"pushed {uri}")


@image_app.command("push")
def image_push(
    kind: str,
    allow_dirty: bool = typer.Option(
        False,
        "--allow-dirty",
        help="Push a tree with uncommitted changes as <sha>-dirty.",
    ),
) -> None:
    """Upload an image made with `build --local` to ECR. Slow on a home line: prefer `build`."""
    _check_image_kind(kind)
    try:
        tag = image_mod.image_tag(allow_dirty)
        uri = image_mod.push_image(kind, tag, AwsSettings.load())
    except (
        DirtyTreeError,
        SettingsError,
        ClientError,
        BotoCoreError,
        subprocess.CalledProcessError,
        OSError,
    ) as exc:
        _fail(exc)
    typer.echo(f"pushed {uri}")


@aws_app.command("check")
def aws_check(
    jobs: list[Path] = typer.Argument(..., help="Job spec YAML files to check."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Check the image as <sha>-dirty."),
) -> None:
    """Run the preflight checks for each JOB_YAML. Nothing is submitted."""
    failed = False
    try:
        settings = AwsSettings.load()
        tag = image_mod.image_tag(allow_dirty)
        for path in jobs:
            problems = preflight(JobSpec.load(path), settings, tag=tag)
            if problems:
                failed = True
                typer.echo(f"{path}: {len(problems)} problem(s)")
                for problem in problems:
                    typer.echo(f"  - {problem}")
            else:
                typer.echo(f"{path}: ok")
    except _CLI_ERRORS as exc:
        _fail(exc)
    if failed:
        raise typer.Exit(1)


_LOG_HANDLER_MARK = "_qshield_cli_handler"


def _configure_logging() -> None:
    """Send the ``qshield`` loggers to the current stdout at ``QSHIELD_LOG_LEVEL`` (default INFO).

    Attached to the ``qshield`` logger, not the root, so third-party INFO logs stay quiet and a pytest root handler is
    not doubled. Idempotent: a repeated call replaces the handler rather than adding one, and the handler binds to the
    stdout in force at the time of the call (CliRunner swaps stdout per invocation).
    """
    logger = logging.getLogger("qshield")
    for handler in list(logger.handlers):
        if getattr(handler, _LOG_HANDLER_MARK, False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    setattr(handler, _LOG_HANDLER_MARK, True)
    logger.addHandler(handler)
    level = getattr(logging, os.environ.get("QSHIELD_LOG_LEVEL", "INFO").strip().upper(), logging.INFO)
    logger.setLevel(level if isinstance(level, int) else logging.INFO)


@app.command("train")
def train_cmd(
    config: Path,
    data: Path = typer.Option(..., "--data", help="Directory with the split JSONL files."),
    out: Path = typer.Option(..., "--out", help="Model directory to write."),
    checkpoints: Path = typer.Option(
        ..., "--checkpoints", help="Checkpoint directory. Holds the MLflow run id, so a restart resumes the run."
    ),
    dataset_version: str | None = typer.Option(
        None, "--dataset-version", help="Override dataset_version from CONFIG (set by launch-experiment)."
    ),
    epochs: int | None = typer.Option(
        None, "--epochs", min=1, help="Override train.epochs from CONFIG; hf and rnn families only (set by launch-experiment)."
    ),
) -> None:
    """Train the experiment described by CONFIG and write its model directory."""
    _configure_logging()
    settings = _optional_settings()
    _use_hf_token(settings)
    try:
        run_training(
            config,
            data,
            out,
            checkpoints,
            settings=settings,
            dataset_version=dataset_version,
            epochs=epochs,
        )
    except (ValueError, FileNotFoundError, *_CLI_ERRORS) as exc:
        _fail(exc)
    typer.echo(f"wrote {out}")


def _use_hf_token(settings: AwsSettings | None) -> None:
    """Inside a SageMaker job, authenticate Hugging Face downloads with the token secret. Public models also download
    without it, so a failure only logs a warning."""
    if settings is None or os.environ.get("HF_TOKEN") or not os.environ.get("QSHIELD_HF_SECRET_ID"):
        return
    try:
        os.environ["HF_TOKEN"] = get_hf_token(settings)
    except SecretError as exc:
        logging.getLogger(__name__).warning("no Hugging Face token, downloading anonymously: %s", exc)


@eval_app.command("regression")
def eval_regression(
    model_dir: Path,
    cases: Path = typer.Option(Path("resources/regression/cases.yaml"), "--cases", help="Regression cases YAML."),
) -> None:
    """Run the regression cases against MODEL_DIR. Exits 1 when any case fails."""
    try:
        failures = run_regression(load_predictor(model_dir), load_cases(cases))
    except (ValueError, FileNotFoundError, *_CLI_ERRORS) as exc:
        _fail(exc)
    for failure in failures:
        typer.echo(failure)
    if failures:
        raise typer.Exit(1)
    typer.echo("all regression cases passed")


def _int_list(text: str, what: str) -> list[int]:
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"{what} must be comma-separated integers, got {text!r}") from None
    if not values:
        raise ValueError(f"{what} must not be empty")
    return values


@app.command("bench")
def bench_cmd(
    models: list[Path] = typer.Option(
        ..., "--models", help="Directory with model.tar.gz files, searched recursively. Repeat for more directories."
    ),
    data: Path = typer.Option(..., "--data", help="Dataset directory holding test_realistic.jsonl."),
    out: Path = typer.Option(..., "--out", help="Directory for one <train-job>.json report per model."),
    threads: str = typer.Option("1,4", "--threads", help="Comma-separated intra-op thread counts, each >= 1."),
    lengths: str = typer.Option("32,128,512", "--lengths", help="Comma-separated prompt lengths in pre-tokens."),
) -> None:
    """Bench every model archive under --models on CPU: latency per length and thread count, peak RSS, size, and
    micro F1 per variant on test_realistic. Logs one MLflow run per model to qshield-bench."""
    try:
        thread_list = _int_list(threads, "threads")
        length_list = _int_list(lengths, "lengths")
        written = run_bench(models, data, out, thread_list, length_list, settings=_optional_settings())
    except (ValueError, FileNotFoundError, RuntimeError, *_CLI_ERRORS) as exc:
        _fail(exc)
    for path in written:
        typer.echo(f"wrote {path}")


@app.command("report")
def report_cmd(
    round_no: int = typer.Option(..., "--round", min=1, help="Round to report: the round tag of the runs and reports."),
    out: Path = typer.Option(..., "--out", help="Directory for report.md and pareto.png."),
    models: list[Path] | None = typer.Option(
        None, "--models",
        help="Directory with extracted training metrics.json files (and qshield_model.json), searched recursively. "
             "Repeat for more. Default: models/.",
    ),
    bench: list[Path] | None = typer.Option(
        None, "--bench", help="Directory with bench <train-job>.json reports, searched recursively. Repeat for more. "
                              "Default: benchmarks/.",
    ),
    baseline_round: int | None = typer.Option(
        None, "--baseline-round", min=1,
        help="Round whose softmax runs are the baseline of the CRF rows in --round. Its runs are kept in the report.",
    ),
) -> None:
    """Write the round quality-versus-latency report (report.md and pareto.png) from local JSON files only. No MLflow
    and no AWS: a model with training metrics but no bench report still appears, with blank latency."""
    try:
        train_runs = round_report.load_train_runs(models or [Path("models")])
        bench_runs = round_report.load_bench_runs(bench or [Path("benchmarks")])
        rows = round_report.collect(
            train_runs, bench_runs, round_tag=str(round_no),
            baseline_round=None if baseline_round is None else str(baseline_round),
        )
        written = round_report.write_report(rows, out, round_tag=str(round_no))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        _fail(exc)
    typer.echo(f"{len(rows)} row(s)")
    for path in written:
        typer.echo(f"wrote {path}")


@app.command("launch")
def launch_cmd(
    job: Path,
    local: bool = typer.Option(False, "--local", help="Run the command on this machine instead of SageMaker."),
    wait: bool = typer.Option(False, "--wait", help="Poll every 30 s and print status changes until the job ends."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Tag a dirty tree as <sha>-dirty."),
) -> None:
    """Submit the SageMaker job described by JOB_YAML, or run it with --local."""
    try:
        spec = JobSpec.load(job)
        settings = AwsSettings.load(require_outputs=not local)
        tag = None if local else image_mod.image_tag(allow_dirty)
        result = launch(spec, settings, local=local, wait=wait, tag=tag, echo=typer.echo)
    except (*_CLI_ERRORS, subprocess.CalledProcessError) as exc:
        _fail(exc)
    if local:
        typer.echo(f"ran {spec.name} locally")
    else:
        typer.echo(f"submitted {result}")


def _container_config_path(path: Path) -> str:
    """CONFIG as the container sees it. The image holds a copy of the repo's ``configs/`` directory and no other config."""
    try:
        rel = path.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        rel = None
    if rel is None or not rel.parts or rel.parts[0] != "configs":
        raise ValueError(f"{path} must be a file under configs/ of this repo: the image holds only that copy")
    return rel.as_posix()


def _pick_instance(cfg: ExperimentConfig, instance_type: str | None) -> str:
    if instance_type is None:
        return cfg.job.instance_types[0]
    if instance_type not in cfg.job.instance_types:
        allowed = ", ".join(cfg.job.instance_types)
        raise ValueError(f"{instance_type} is not in job.instance_types of {cfg.name} ({allowed})")
    return instance_type


def _experiment_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.glob("*.yaml")))
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"no experiment file or directory at {path}")
    if not files:
        raise ValueError("no experiment configs found")
    return files


def _print_spec(spec: JobSpec) -> None:
    typer.echo(f"name {spec.name}: kind {spec.kind}, image {spec.image}, instance {spec.instance_type}, spot {spec.spot}")
    typer.echo(f"dataset {spec.dataset_version}, max runtime {spec.max_runtime_s} s, volume {spec.volume_gb} GB")
    typer.echo("command: " + " ".join(["qshield", *resolve_command(spec)]))


def _print_table(rows: list[Any]) -> None:
    table = [("name", "job", "instance", "status")]
    table += [(row.name, row.job or "-", row.instance or "-", row.status) for row in rows]
    widths = [max(len(str(line[i])) for line in table) for i in range(4)]
    for line in table:
        typer.echo("  ".join(str(value).ljust(width) for value, width in zip(line, widths)).rstrip())


@app.command("launch-experiment")
def launch_experiment_cmd(
    config: Path,
    instance_type: str | None = typer.Option(
        None, "--instance-type", help="One of job.instance_types in CONFIG (default: the first)."
    ),
    dataset_version: str | None = typer.Option(
        None, "--dataset-version", help="Train on this dataset version instead of the one in CONFIG."
    ),
    epochs: int | None = typer.Option(None, "--epochs", min=1, help="Override train.epochs (hf and rnn families only)."),
    resume_from: str | None = typer.Option(
        None,
        "--resume-from",
        help="Restore the checkpoints of this earlier training job, for example after an ONNX export failure.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate CONFIG and print the job spec. No AWS call."),
    wait: bool = typer.Option(False, "--wait", help="Poll every 30 s and print status changes until the job ends."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Tag a dirty tree as <sha>-dirty."),
) -> None:
    """Submit one SageMaker training job for the experiment CONFIG, or check it with --dry-run."""
    try:
        cfg = apply_overrides(load_experiment(config), dataset_version=dataset_version, epochs=epochs)
        instance = _pick_instance(cfg, instance_type)
        spec = job_spec_for(
            cfg, _container_config_path(config), instance, dataset_version=dataset_version, epochs=epochs
        )
        JobSpec.from_mapping(dataclasses.asdict(spec), str(config))
        if dry_run:
            _print_spec(spec)
            typer.echo("dry run: nothing submitted, no AWS call made")
            return
        settings = AwsSettings.load()
        tag = image_mod.image_tag(allow_dirty)
        name = launch(
            spec, settings, wait=wait, tag=tag, checkpoints_from=resume_from, echo=typer.echo
        )
    except (ValueError, *_CLI_ERRORS) as exc:
        _fail(exc)
    typer.echo(f"submitted {name}")


@app.command("sweep")
def sweep_cmd(
    paths: list[Path] = typer.Argument(..., help="Experiment YAML files, or directories of them."),
    wait: bool = typer.Option(False, "--wait", help="Keep polling and launch queued experiments as quota frees up."),
    poll_s: int = typer.Option(60, "--poll-s", min=1, help="Seconds between polls with --wait."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Tag a dirty tree as <sha>-dirty."),
) -> None:
    """Launch the experiments in PATHS on the quotas they fit and queue the rest. Writes data/sweeps/<UTC>.json."""
    started = datetime.now(UTC)
    out = Path("data") / "sweeps" / f"{started:%Y%m%dT%H%M%SZ}.json"
    # The record is rewritten after every change, so a crash or Ctrl-C never leaves submitted jobs unrecorded.
    rows: list[SweepRow] = []

    def save() -> None:
        _write_sweep_record(out, rows, wait=wait, started=started)

    try:
        files = _experiment_files(paths)
        configs = {path: load_experiment(path) for path in files}
        names = [cfg.name for cfg in configs.values()]
        if len(set(names)) != len(names):
            raise ValueError(f"experiment names must be unique across the sweep: {sorted(names)}")
        containers = {cfg.name: _container_config_path(path) for path, cfg in configs.items()}
        settings = AwsSettings.load()
        session = settings.session()
        sm = session.client("sagemaker", region_name=settings.region)
        quota_client = session.client("service-quotas", region_name=settings.region)
        tag = image_mod.image_tag(allow_dirty)
        keys = sorted(
            {quota_name_for(t, "training", cfg.job.spot) for cfg in configs.values() for t in cfg.job.instance_types}
        )
        rows = new_rows(list(configs.values()))
        run_sweep(
            list(configs.values()),
            rows=rows,
            quotas=quota_values(quota_client, keys),
            running=running_counts(sm),
            launch_one=lambda cfg, instance: launch(
                job_spec_for(cfg, containers[cfg.name], instance),
                settings,
                sm=sm,
                quotas=quota_client,
                tag=tag,
                echo=typer.echo,
            ),
            describe=lambda job: describe_job(job, sm).status,
            wait=wait,
            poll_s=poll_s,
            sleep=time.sleep,
            echo=typer.echo,
            on_update=save,
        )
    except KeyboardInterrupt:
        save()
        _echo_submitted(rows)
        raise typer.Exit(130) from None
    except (ValueError, *_CLI_ERRORS) as exc:
        if rows:
            save()
        _fail(exc)
    except Exception:
        if rows:
            save()
        raise
    save()
    _print_table(rows)
    typer.echo(f"wrote {out}")


def _write_sweep_record(out: Path, rows: list[SweepRow], *, wait: bool, started: datetime) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sweep_record(rows, wait=wait, now=started), indent=2), encoding="utf-8")


def _echo_submitted(rows: list[SweepRow]) -> None:
    """After an interrupt: name every job this sweep submitted that has not ended, so none is forgotten."""
    live = [row for row in rows if row.job and row.status not in TERMINAL_STATES]
    typer.echo("sweep interrupted; the record is saved.", err=True)
    if not live:
        typer.echo("no submitted job is left unfinished by this sweep.", err=True)
    for row in live:
        typer.echo(f"still submitted: {row.job} ({row.instance}), last status {row.status}", err=True)


@app.command("bench-launch")
def bench_launch_cmd(
    jobs: list[str] = typer.Argument(..., help="Training job names, one per model (each becomes a run:<job> input)."),
    instance: str = typer.Option(BENCH_INSTANCE, "--instance", help="Processing instance type."),
    dataset_version: str = typer.Option(
        DEFAULT_DATASET_VERSION, "--dataset-version", help="Dataset whose test_realistic split is scored."
    ),
    wait: bool = typer.Option(False, "--wait", help="Poll every 30 s and print status changes until the job ends."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Tag a dirty tree as <sha>-dirty."),
) -> None:
    """Submit one benchmark processing job over the models of JOBS. Reports land in s3://<bucket>/benchmarks/."""
    try:
        if len(set(jobs)) != len(jobs):
            raise ValueError("each training job may be listed once: two channels would give one report name")
        spec = bench_spec(jobs, instance_type=instance, dataset_version=dataset_version)
        JobSpec.from_mapping(dataclasses.asdict(spec), "bench-launch")
        settings = AwsSettings.load()
        tag = image_mod.image_tag(allow_dirty)
        name = launch(spec, settings, wait=wait, tag=tag, echo=typer.echo)
    except (ValueError, *_CLI_ERRORS) as exc:
        _fail(exc)
    typer.echo(f"submitted {name}")


@jobs_app.command("status")
def jobs_status(name: str) -> None:
    """Print the status of the SageMaker job NAME."""
    try:
        settings = AwsSettings.load()
        state = describe_job(name, settings.session().client("sagemaker", region_name=settings.region))
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(f"{name} ({state.kind}): {state.status}")
    if state.reason:
        typer.echo(f"reason: {state.reason}")


def _fetch_settings() -> AwsSettings:
    """Settings that resolve the HF token. Inside a SageMaker job they come from the environment: the baked-in
    ``configs/aws.yaml`` names a local profile, which the job does not have."""
    if os.environ.get("QSHIELD_BUCKET"):
        return AwsSettings.from_env()
    return AwsSettings.load(require_outputs=False)


def _optional_settings() -> AwsSettings | None:
    """AWS settings when configured, else None. Used where AWS is optional (the dataset build logs to MLflow).

    Inside a SageMaker job ``QSHIELD_BUCKET`` is set, and the settings come from the environment. The baked-in
    ``configs/aws.yaml`` has no stack outputs (so no ``mlflow_arn``) and names the ``qshield`` profile.
    """
    if os.environ.get("QSHIELD_BUCKET"):
        try:
            return AwsSettings.from_env()
        except SettingsError:
            return None
    try:
        return AwsSettings.load(require_outputs=False)
    except SettingsError:
        return None


def _sagemaker_client() -> Any:
    settings = AwsSettings.load(require_outputs=False)
    return settings.session().client("sagemaker", region_name=settings.region)


@mlflow_app.command("start")
def mlflow_start() -> None:
    """Start the managed MLflow tracking server (billed while it runs)."""
    try:
        tracking.start_server(_sagemaker_client())
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo("start requested; check progress with: qshield mlflow status")


@mlflow_app.command("stop")
def mlflow_stop() -> None:
    """Stop the managed MLflow tracking server."""
    try:
        tracking.stop_server(_sagemaker_client())
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo("stop requested")


@mlflow_app.command("status")
def mlflow_status() -> None:
    """Print the status of the managed MLflow tracking server."""
    try:
        status, active = tracking.server_status(_sagemaker_client())
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(f"{tracking.SERVER_NAME}: {status} ({active})")


@mlflow_app.command("ui")
def mlflow_ui() -> None:
    """Print a presigned URL that opens the MLflow UI."""
    try:
        url = tracking.presigned_ui_url(_sagemaker_client())
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(url)


def _fail(exc: Exception) -> NoReturn:
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(1) from None


@dataset_app.command("push")
def dataset_push(
    version: str,
    from_dir: Path | None = typer.Option(None, "--from", help="Local dataset dir (default data/VERSION)."),
) -> None:
    """Upload the dataset VERSION to S3. Existing versions are refused."""
    src = from_dir or Path("data") / version
    try:
        uri = push_dataset(src, AwsSettings.load(), version)
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(f"pushed {version} to {uri}")


@dataset_app.command("pull")
def dataset_pull(
    version: str,
    to: Path | None = typer.Option(None, "--to", help="Local destination (default data/VERSION)."),
) -> None:
    """Download the dataset VERSION from S3 and verify it."""
    dest = to or Path("data") / version
    try:
        out = pull_dataset(AwsSettings.load(), version, dest)
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(f"pulled {version} to {out}")


@dataset_app.command("verify")
def dataset_verify(
    version: str,
    deep: bool = typer.Option(False, "--deep", help="Also download every listed file and check its sha256."),
) -> None:
    """Check the dataset VERSION in S3 against its stats.json. Exits 1 and lists the problems if any are found."""
    try:
        problems = verify_dataset(AwsSettings.load(), version, deep=deep)
    except _CLI_ERRORS as exc:
        _fail(exc)
    if problems:
        for problem in problems:
            typer.echo(f"problem: {problem}", err=True)
        typer.echo(f"verify failed for {version}: investigate it, do not reuse this version", err=True)
        raise typer.Exit(1)
    checked = "sizes and sha256 checked" if deep else "sizes checked, add --deep for sha256"
    typer.echo(f"verified {version} ({checked})")


@dataset_app.command("list")
def dataset_list() -> None:
    """List the complete dataset versions in S3."""
    try:
        versions = list_datasets(AwsSettings.load())
    except _CLI_ERRORS as exc:
        _fail(exc)
    for version in versions:
        typer.echo(version)


@raw_app.command("push")
def raw_push(
    force: bool = typer.Option(
        False, "--force", help="Push even if the remote manifest lists files missing locally; keeps those entries."
    ),
) -> None:
    """Sync data/raw to S3, skipping files whose sha256 already matches."""
    try:
        report = push_raw(Path("data/raw"), AwsSettings.load(), force=force)
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(f"raw push: {len(report.transferred)} uploaded, {len(report.skipped)} unchanged")


@raw_app.command("pull")
def raw_pull() -> None:
    """Sync S3 raw data to data/raw, skipping files whose sha256 already matches."""
    try:
        report = pull_raw(AwsSettings.load(), Path("data/raw"))
    except _CLI_ERRORS as exc:
        _fail(exc)
    typer.echo(f"raw pull: {len(report.transferred)} downloaded, {len(report.skipped)} unchanged")


def _load_dotenv(path: Path) -> None:
    """Set KEY=VALUE pairs from ``path`` in ``os.environ`` where unset. Values are never printed.

    The file is read as UTF-8 with an optional BOM. Quoted values keep their content; unquoted
    values lose a trailing inline comment that starts at " #".
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        quote = value[:1]
        if quote in ("'", '"') and quote in value[1:]:
            value = value[1 : value.index(quote, 1)]
        else:
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key.strip(), value)


if __name__ == "__main__":
    app()
