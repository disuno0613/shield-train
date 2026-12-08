"""Benchmark each training job of a sweep as soon as it completes, then rank the models.

    python scripts/watch_bench.py data/sweeps/<timestamp>.json [cpu-image-tag | -] [round]

Without a tag (pass "-" or ""), each benchmark uses the tag of its training job's image.
PowerShell 5.1 drops an empty "" argument, so use "-" there: for a sweep with round 2 it is
`watch_bench.py sweep.json - 2`. An all-digit tag is refused, because it is the round.
The round defaults to 1; round 2 also keeps the round-1 softmax runs as the baseline.

A bench report already in s3://<bucket>/benchmarks/ means the job is done, so the script can be stopped and rerun.
A sweep row may name another "region" and its "bucket"; that job's output is copied here before the benchmark.
It runs on this machine and must stay running; the benchmark jobs themselves run on SageMaker.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from qshield import report
from qshield.aws.jobs import launch
from qshield.aws.settings import AwsSettings
from qshield.train.launch import bench_spec

MAX_BENCH = 2  # processing quota of ml.c7i.2xlarge
POLL_S = 120
ENDED = ("Completed", "Failed", "Stopped")


def out_dir(round_no: int) -> Path:
    return Path("data") / f"report-round{round_no}"


def mirror(source, source_bucket: str, target, bucket: str, job: str) -> None:
    """Copy a training job's output from another region's bucket, so the benchmark can read it here."""
    prefix = f"runs/{job}/{job}/output/"
    for page in source.get_paginator("list_objects_v2").paginate(Bucket=source_bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            copy_source = {"Bucket": source_bucket, "Key": item["Key"]}
            target.copy(copy_source, bucket, item["Key"], SourceClient=source)


def leaderboard(s3, bucket: str, round_no: int) -> None:
    out = out_dir(round_no)
    reports = out / "benchmarks"
    reports.mkdir(parents=True, exist_ok=True)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="benchmarks/"):
        for item in page.get("Contents", []):
            if item["Key"].endswith(".json"):
                s3.download_file(bucket, item["Key"], str(reports / Path(item["Key"]).name))
    tag = str(round_no)
    rows = report.collect([], report.load_bench_runs([reports]), round_tag=tag, baseline_round="1" if round_no > 1 else None)
    report.write_report(rows, out, round_tag=tag)
    print(f"{'#':>2} {'model':45} {'variant':7} {'f1_cyrl':>7} {'pipe_f1':>7} {'p95 ms':>7}")
    for i, r in enumerate(sorted(rows, key=lambda r: -(r.f1_cyrl or 0)), 1):
        latency = f"{r.latency_ms:.1f}" if r.latency_ms is not None else "-"
        print(f"{i:>2} {r.model:45} {r.variant:7} {r.f1_cyrl or 0:7.3f} {r.pipe_f1_realistic or 0:7.3f} {latency:>7}")


def parse_args(args: list[str]) -> tuple[str | None, int]:
    """Read the optional [tag] and [round] that follow the sweep file; return (bench_tag, round_no)."""
    tag = args[0] if args else ""
    round_arg = args[1] if len(args) > 1 else "1"
    if tag.isdigit():
        raise SystemExit(f"tag {tag!r} is all digits: pass the image tag, or '-' for none, then the round")
    return (None if tag in ("", "-") else tag), int(round_arg)


def main(sweep_file: str, bench_tag: str | None, round_no: int) -> None:
    out = out_dir(round_no)
    settings = AwsSettings.load()
    session = settings.session()
    sm = session.client("sagemaker", region_name=settings.region)
    s3 = session.client("s3", region_name=settings.region)
    state_file = out / "bench-jobs.json"
    out.mkdir(parents=True, exist_ok=True)
    benches: dict[str, str] = json.loads(state_file.read_text()) if state_file.is_file() else {}
    finished: set[str] = set()
    for job, name in list(benches.items()):  # a rerun retries benchmarks that failed
        if sm.describe_processing_job(ProcessingJobName=name)["ProcessingJobStatus"] in ("Failed", "Stopped"):
            del benches[job]

    while True:
        # Reread each round: a row's job is null until it is known which submission started.
        rows = json.loads(Path(sweep_file).read_text(encoding="utf-8"))["rows"]
        jobs = [row["job"] for row in rows if row["job"]]
        remote = {row["job"]: row for row in rows if row["job"] and row.get("region")}
        listing = s3.list_objects_v2(Bucket=settings.bucket, Prefix="benchmarks/")
        reported = {Path(item["Key"]).stem for item in listing.get("Contents", [])}
        running = sum(
            sm.describe_processing_job(ProcessingJobName=name)["ProcessingJobStatus"] not in ENDED
            for name in benches.values()
        )
        new_report = False
        for job in jobs:
            if job in finished:
                continue
            if job in reported:
                finished.add(job)
                new_report = True
                continue
            if job in benches:
                status = sm.describe_processing_job(ProcessingJobName=benches[job])["ProcessingJobStatus"]
                if status in ("Failed", "Stopped"):
                    print(f"BENCH {status}: {benches[job]} for {job}")
                    finished.add(job)
                continue
            trainer = session.client("sagemaker", region_name=remote[job]["region"]) if job in remote else sm
            training = trainer.describe_training_job(TrainingJobName=job)
            status = training["TrainingJobStatus"]
            if status in ("Failed", "Stopped"):
                print(f"TRAINING {status}: {job}: {training.get('FailureReason', '')[:500]}")
                finished.add(job)
            elif status == "Completed" and running < MAX_BENCH:
                tag = bench_tag or training["AlgorithmSpecification"]["TrainingImage"].rsplit(":", 1)[1]
                try:
                    if job in remote:
                        source = session.client("s3", region_name=remote[job]["region"])
                        mirror(source, remote[job]["bucket"], s3, settings.bucket, job)
                    benches[job] = launch(bench_spec([job]), settings, tag=tag, echo=print)
                except Exception as exc:  # noqa: BLE001 - quota or AWS error: keep watching and retry
                    print(f"bench for {job} not started, will retry: {exc}")
                    continue
                state_file.write_text(json.dumps(benches, indent=2))
                running += 1
                print(f"bench {benches[job]} started for {job}")
        if new_report:
            leaderboard(s3, settings.bucket, round_no)
        sys.stdout.flush()
        if len(jobs) == len(rows) and finished.issuperset(jobs):
            break
        time.sleep(POLL_S)
    print(f"all jobs handled; full report in {out / 'report.md'}")


if __name__ == "__main__":
    sweep_file, *rest = sys.argv[1:]
    main(sweep_file, *parse_args(rest))
