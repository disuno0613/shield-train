"""The round-1 report: rows joined from training metrics and bench reports, the Pareto front, the 200 ms flag, the
int8-vs-fp32 delta, the PNG, and the ``qshield report`` command. Everything is local: no MLflow, no AWS."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qshield import report
from qshield.cli import app
from qshield.report import Run

HF_TAGS = {"family": "hf", "head": "softmax", "round": "1", "dataset_version": "v1", "model_name": "xlmr"}
CRF_TAGS = {"family": "crfsuite", "head": "crf", "round": "1", "dataset_version": "v1", "model_name": "crf"}


def train_metrics(f1_micro: float, f1_cyrl: float | None = None, kk_latn: float | None = None) -> dict[str, float]:
    m = {
        "test_realistic/f1_micro": f1_micro,
        "test_realistic/pipe_f1_micro": f1_micro - 0.01,
        "test_realistic/f1/PERSON": f1_micro + 0.02,
        "test_realistic/fp_per_1k": 0.5,
    }
    if f1_cyrl is not None:
        m["test_realistic/f1_cyrl"] = f1_cyrl
    if kk_latn is not None:
        m["test_realistic/f1_script/kk-latn"] = kk_latn
    return m


def bench_metrics(variant: str, f1_cyrl: float, t4_p95: float | None = None, t1_p95: float | None = None) -> dict:
    prefix = f"bench/{variant}/"
    m = {
        prefix + "size_mb": 100.0 if variant != "int8" else 30.0,
        prefix + "test_realistic/f1_micro": f1_cyrl - 0.01,
        prefix + "test_realistic/pipe_f1_micro": f1_cyrl - 0.02,
        prefix + "test_realistic/f1_cyrl": f1_cyrl,
        prefix + "test_realistic/f1/PERSON": f1_cyrl,
    }
    if t4_p95 is not None:
        m[prefix + "t4/len128/p95_ms"] = t4_p95
        m[prefix + "t4/rss_mb"] = 900.0
    if t1_p95 is not None:
        m[prefix + "t1/len128/p95_ms"] = t1_p95
        m[prefix + "t1/rss_mb"] = 700.0
    return m


def row(model: str, f1: float, latency: float, variant: str = "torch") -> report.Row:
    return report.Row(
        model=model,
        head="softmax",
        family="hf",
        variant=variant,
        round="1",
        f1_realistic=f1,
        pipe_f1_realistic=f1,
        f1_cyrl=f1,
        f1_per_label={},
        f1_per_script={},
        fp_per_1k=None,
        kk_latn_f1=None,
        p95_128_t4=latency,
        p95_128_t1=None,
        latency_ms=latency,
        latency_threads=4,
        size_mb=None,
        rss_mb=None,
    )


def test_pareto():
    rows = [
        row("a", 0.90, 100.0),
        row("b", 0.80, 50.0),
        row("c", 0.85, 120.0),  # dominated by a: higher F1 and lower latency both
        row("d", 0.70, 200.0),  # dominated by a and b
    ]
    assert {r.model for r in report.pareto(rows)} == {"a", "b"}


def test_pareto_ignores_rows_without_both_axes():
    partial = report.Row(**{**row("x", 0.99, 10.0).__dict__, "latency_ms": None, "p95_128_t4": None})
    rows = [row("a", 0.90, 100.0), partial]
    assert [r.model for r in report.pareto(rows)] == ["a"]


def test_ceiling_flag(tmp_path):
    rows = [row("slow-model", 0.95, 250.0), row("fast-model", 0.80, 40.0)]
    report.write_report(rows, tmp_path, round_tag="1")
    lines = (tmp_path / "report.md").read_text(encoding="utf-8").splitlines()
    slow = [line for line in lines if "slow-model" in line and "|" in line]
    fast = [line for line in lines if "fast-model" in line and "|" in line]
    assert slow and "over 200 ms" in slow[0]
    assert fast and "over 200 ms" not in fast[0]


def test_png_written(tmp_path):
    report.write_report([row("a", 0.9, 100.0), row("b", 0.8, 50.0)], tmp_path, round_tag="1")
    png = tmp_path / "pareto.png"
    assert png.is_file()
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_png_written_with_no_plottable_rows(tmp_path):
    report.write_report([_no_latency(row("a", 0.9, 100.0))], tmp_path, round_tag="1")
    assert (tmp_path / "pareto.png").stat().st_size > 0


def _no_latency(r: report.Row) -> report.Row:
    return report.Row(**{**r.__dict__, "latency_ms": None, "p95_128_t4": None, "latency_threads": None})


def test_collect_joins_bench_to_training_and_blanks_missing_parts():
    train = [
        Run("job-hf", HF_TAGS, train_metrics(0.80, f1_cyrl=0.85)),  # trained, benched below
        Run("job-train-only", HF_TAGS, train_metrics(0.70, f1_cyrl=0.72)),  # no bench row
    ]
    bench = [
        Run("job-hf", HF_TAGS, {
            **bench_metrics("torch", 0.85, t4_p95=120.0, t1_p95=300.0),
            **bench_metrics("fp32", 0.84, t4_p95=110.0, t1_p95=280.0),
            **bench_metrics("int8", 0.83, t4_p95=60.0, t1_p95=150.0),
        }),
        Run("job-bench-only", HF_TAGS, bench_metrics("torch", 0.60, t4_p95=90.0)),  # no training metrics
    ]
    rows = report.collect(train, bench)
    by_key = {(r.model, r.variant): r for r in rows}

    assert set(by_key) == {
        ("job-hf", "torch"), ("job-hf", "fp32"), ("job-hf", "int8"),
        ("job-train-only", "torch"), ("job-bench-only", "torch"),
    }

    int8 = by_key[("job-hf", "int8")]
    assert int8.f1_cyrl == pytest.approx(0.83)
    assert int8.latency_ms == pytest.approx(60.0) and int8.latency_threads == 4
    assert int8.size_mb == pytest.approx(30.0)
    assert int8.rss_mb == pytest.approx(900.0)

    train_only = by_key[("job-train-only", "torch")]
    assert train_only.f1_cyrl == pytest.approx(0.72)
    assert train_only.latency_ms is None and train_only.size_mb is None and train_only.rss_mb is None

    bench_only = by_key[("job-bench-only", "torch")]
    assert bench_only.head == "softmax" and bench_only.latency_ms == pytest.approx(90.0)


def test_native_latency_falls_back_to_its_single_thread_run():
    rows = report.collect([], [Run("job-crf", CRF_TAGS, bench_metrics("native", 0.7, t1_p95=5.0))])
    (crf,) = rows
    assert crf.p95_128_t4 is None
    assert crf.latency_ms == pytest.approx(5.0) and crf.latency_threads == 1


def test_round_filter_drops_other_rounds():
    other = {**HF_TAGS, "round": "2"}
    rows = report.collect([Run("job-r2", other, train_metrics(0.9, f1_cyrl=0.9))], [], round_tag="1")
    assert rows == []


def test_duplicate_train_job_is_refused():
    runs = [Run("same", HF_TAGS, train_metrics(0.8)), Run("same", HF_TAGS, train_metrics(0.7))]
    with pytest.raises(ValueError, match="same"):
        report.collect(runs, [])


def test_int8_delta_in_report(tmp_path):
    rows = report.collect([], [Run("job-hf", HF_TAGS, {
        **bench_metrics("fp32", 0.80, t4_p95=110.0),
        **bench_metrics("int8", 0.78, t4_p95=60.0),
    })])
    report.write_report(rows, tmp_path, round_tag="1")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "int8 vs fp32" in text
    assert "-0.020" in text


def test_load_from_disk_and_report(tmp_path):
    models = tmp_path / "models"
    job_dir = models / "job-hf" / "output"
    job_dir.mkdir(parents=True)
    (job_dir / "metrics.json").write_text(json.dumps(train_metrics(0.8, f1_cyrl=0.85)), encoding="utf-8")
    (job_dir / "qshield_model.json").write_text(json.dumps({
        "family": "hf", "head": "softmax", "job_name": "job-hf",
        "config": {"round": 1, "dataset_version": "v1", "model": {"name": "xlmr"}},
    }), encoding="utf-8")
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "job-hf.json").write_text(json.dumps({
        "train_job": "job-hf", "tags": HF_TAGS, "params": {}, "metrics": bench_metrics("torch", 0.85, t4_p95=120.0),
    }), encoding="utf-8")

    train_runs = report.load_train_runs([models])
    bench_runs = report.load_bench_runs([bench])
    rows = report.collect(train_runs, bench_runs, round_tag="1")
    assert [(r.model, r.variant) for r in rows] == [("job-hf", "torch")]
    assert rows[0].latency_ms == pytest.approx(120.0)


def test_report_without_any_input_writes_empty_tables(tmp_path):
    report.write_report([], tmp_path, round_tag="1")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "No rows" in text
    assert (tmp_path / "pareto.png").is_file()


def test_cli_report(tmp_path):
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "job-hf.json").write_text(json.dumps({
        "train_job": "job-hf", "tags": HF_TAGS, "params": {},
        "metrics": bench_metrics("torch", 0.85, t4_p95=120.0),
    }), encoding="utf-8")
    out = tmp_path / "out"
    r = CliRunner().invoke(app, ["report", "--round", "1", "--out", str(out), "--bench", str(bench),
                                 "--models", str(tmp_path / "none")])
    assert r.exit_code == 0, r.output
    assert (out / "report.md").is_file() and (out / "pareto.png").is_file()
    assert Path(out / "report.md").read_text(encoding="utf-8").count("job-hf") >= 1


CRF2_TAGS = {"family": "hf", "head": "crf", "round": "2", "dataset_version": "v1", "model_name": "xlmr"}
CRF_SUITE_TAGS = {"family": "crfsuite", "head": "crf", "round": "2", "dataset_version": "v1", "model_name": "crf"}


def _section(text: str, title: str) -> list[str]:
    """The lines of one ``## `` section, from its title up to the next section."""
    lines = text.splitlines()
    start = lines.index(title)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _tables(section: list[str]) -> list[list[list[str]]]:
    """Each markdown table of a section as a list of rows of cells, the separator row left out. Header is row 0."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in section:
        if line.startswith("|"):
            if "---" not in line:
                current.append(_cells(line))
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def _head_section(tmp_path, rows) -> list[str]:
    report.write_report(rows, tmp_path, round_tag="2")
    return _section((tmp_path / "report.md").read_text(encoding="utf-8"), "## CRF head vs softmax")


def test_baseline_round_is_kept():
    train = [
        Run("job-r1", {**HF_TAGS, "round": "1"}, train_metrics(0.8, f1_cyrl=0.8)),
        Run("job-r2", {**HF_TAGS, "round": "2"}, train_metrics(0.8, f1_cyrl=0.8)),
        Run("job-r3", {**HF_TAGS, "round": "3"}, train_metrics(0.8, f1_cyrl=0.8)),
    ]
    rows = report.collect(train, [], round_tag="2", baseline_round="1")
    assert {r.model for r in rows} == {"job-r1", "job-r2"}


def test_head_comparison_pairs_by_model_name_and_variant(tmp_path):
    bench = [
        # Decoys whose job names sort before the real baseline. Each differs from the CRF row on one pairing condition.
        Run("a-decoy-crfsuite-r1", {**CRF_SUITE_TAGS, "round": "1", "model_name": "xlmr"}, bench_metrics("fp32", 0.800, t4_p95=30.0)),
        Run("a-decoy-int8-r1", HF_TAGS, bench_metrics("int8", 0.600, t4_p95=20.0)),
        Run("a-decoy-other-r1", {**HF_TAGS, "model_name": "other"}, bench_metrics("fp32", 0.700, t4_p95=10.0)),
        Run("a-decoy-softmax-r2", {**HF_TAGS, "round": "2"}, bench_metrics("fp32", 0.300, t4_p95=5.0)),
        Run("job-soft-r1", HF_TAGS, bench_metrics("fp32", 0.950, t4_p95=100.0)),
        Run("crf-a", CRF2_TAGS, bench_metrics("fp32", 0.956, t4_p95=104.0)),
        Run("crf-b", CRF2_TAGS, bench_metrics("fp32", 0.948, t4_p95=103.0)),
    ]
    rows = report.collect([], bench, round_tag="2", baseline_round="1")
    summary, per_label = _tables(_head_section(tmp_path, rows))
    assert summary[0] == [
        "Job", "Model", "Variant", "Softmax Cyrillic F1", "CRF Cyrillic F1", "Delta", "Softmax p95 128 ms",
        "CRF p95 128 ms", "p95 change",
    ]
    assert summary[1:] == [
        ["crf-a", "xlmr", "fp32", "0.950", "0.956", "+0.006", "100.0", "104.0", "+4%"],
        ["crf-b", "xlmr", "fp32", "0.950", "0.948", "-0.002", "100.0", "103.0", "+3%"],
    ]
    assert per_label[0] == ["Job", "Model", "Variant", "PERSON"]
    assert per_label[1:] == [
        ["crf-a", "xlmr", "fp32", "+0.006"],
        ["crf-b", "xlmr", "fp32", "-0.002"],
    ]


def test_head_comparison_without_baseline_shows_dash(tmp_path):
    bench = [Run("crf-solo", CRF2_TAGS, bench_metrics("fp32", 0.900, t4_p95=50.0))]
    rows = report.collect([], bench, round_tag="2")
    summary = _tables(_head_section(tmp_path, rows))[0]
    assert summary[1:] == [["crf-solo", "xlmr", "fp32", "-", "0.900", "-", "-", "50.0", "-"]]


def test_crfsuite_run_is_not_a_crf_head_row(tmp_path):
    bench = [
        Run("crf-a", CRF2_TAGS, bench_metrics("fp32", 0.956, t4_p95=104.0)),
        Run("crf-suite-r2", CRF_SUITE_TAGS, bench_metrics("fp32", 0.990, t4_p95=5.0)),
    ]
    rows = report.collect([], bench, round_tag="2")
    section = _head_section(tmp_path, rows)
    summary = _tables(section)[0]
    assert summary[1:] == [["crf-a", "xlmr", "fp32", "-", "0.956", "-", "-", "104.0", "-"]]
    assert not any("crf-suite" in line or "0.990" in line for line in section)


def test_head_comparison_says_so_without_crf_rows(tmp_path):
    report.write_report([row("a", 0.9, 100.0)], tmp_path, round_tag="1")
    section = _section((tmp_path / "report.md").read_text(encoding="utf-8"), "## CRF head vs softmax")
    assert any("nothing to compare" in line for line in section)


def test_cli_report_accepts_baseline_round(tmp_path):
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "crf-a.json").write_text(json.dumps({
        "train_job": "crf-a", "tags": CRF2_TAGS, "params": {},
        "metrics": bench_metrics("fp32", 0.956, t4_p95=104.0),
    }), encoding="utf-8")
    out = tmp_path / "out"
    r = CliRunner().invoke(app, ["report", "--round", "2", "--baseline-round", "1", "--out", str(out),
                                 "--bench", str(bench), "--models", str(tmp_path / "none")])
    assert r.exit_code == 0, r.output
    assert "## CRF head vs softmax" in (out / "report.md").read_text(encoding="utf-8")
