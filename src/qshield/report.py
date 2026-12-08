"""``qshield report``: the round quality-versus-latency report, built from local JSON files only.

Inputs are the ``metrics.json`` of each training job (written next to ``qshield_model.json``) and the bench
``<train-job>.json`` reports of ``qshield bench``. Nothing is read from MLflow and nothing touches the network.

Each (training job, variant) pair is one row. Bench reports are joined to training runs by the train job name; a job
with training metrics but no bench report still gets a row, with blank latency and size; a bench report with no
training metrics still gets its rows.

The quality axis is the micro F1 over the Cyrillic examples of ``test_realistic`` (``test_realistic/f1_cyrl``, ruling
R9). The latency axis is the CPU p95 of 128 pre-tokens at 4 threads (``t4/len128/p95_ms``); a CRF model has no thread
setting, so its single ``t1`` run is used and the row says so. The 200 ms ceiling of spec 3 is flagged in the table.

``matplotlib`` is imported only when the PNG is written, through the Agg canvas, so no display is needed.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qshield.bench.run import meta_job_name, path_job_name
from qshield.train import registry

logger = logging.getLogger(__name__)

METRICS_FILE = "metrics.json"
REPORT_FILE = "report.md"
PLOT_FILE = "pareto.png"
SPLIT = "test_realistic"
QUALITY_KEY = f"{SPLIT}/f1_cyrl"
MICRO_KEY = f"{SPLIT}/f1_micro"
PIPE_KEY = f"{SPLIT}/pipe_f1_micro"
KK_LATN_KEY = f"{SPLIT}/f1_script/kk-latn"
FP_KEY = f"{SPLIT}/fp_per_1k"
LABEL_PREFIX = f"{SPLIT}/f1/"
SCRIPT_PREFIX = f"{SPLIT}/f1_script/"
LATENCY_LEN = 128
LATENCY_THREADS = 4
CEILING_MS = 200.0
VARIANT_ORDER = ("torch", "fp32", "int8", "native")
COLORS = {"torch": "#1f77b4", "fp32": "#2ca02c", "int8": "#ff7f0e", "native": "#9467bd"}


@dataclass(frozen=True)
class Run:
    """One training job's metrics, or one bench report. ``tags`` hold the strings of ``model_tags``."""

    job: str
    tags: dict[str, str]
    metrics: dict[str, float]


@dataclass(frozen=True)
class Row:
    model: str
    head: str
    family: str
    variant: str
    round: str
    f1_realistic: float | None
    pipe_f1_realistic: float | None
    f1_cyrl: float | None
    f1_per_label: dict[str, float]
    f1_per_script: dict[str, float]
    fp_per_1k: float | None
    kk_latn_f1: float | None
    p95_128_t4: float | None
    p95_128_t1: float | None
    latency_ms: float | None
    latency_threads: int | None
    size_mb: float | None
    rss_mb: float | None
    model_name: str = ""


# --- loading -----------------------------------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _walk(roots: Iterable[Path], name: str) -> list[tuple[Path, Path]]:
    """(root, file) for every file matching ``name`` under each root, sorted. A missing root is skipped with a
    warning."""
    found: list[tuple[Path, Path]] = []
    for root in (Path(r) for r in roots):
        if not root.is_dir():
            logger.warning("no directory %s; skipped", root)
            continue
        found.extend((root, path) for path in sorted(root.rglob(name)))
    return found


def _train_tags(meta: dict[str, Any]) -> dict[str, str]:
    cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    values = {
        "family": meta.get("family"),
        "head": meta.get("head"),
        "round": cfg.get("round"),
        "dataset_version": cfg.get("dataset_version"),
        "model_name": model.get("name"),
    }
    return {key: str(value) for key, value in values.items() if value not in (None, "")}


def load_train_runs(roots: Iterable[Path]) -> list[Run]:
    """One Run per ``metrics.json`` under ``roots``. The sibling ``qshield_model.json`` gives the tags and the train
    job name; without it the job is named after the directory and the tags are empty."""
    runs: list[Run] = []
    for root, path in _walk(roots, METRICS_FILE):
        meta_path = path.with_name(registry.META_NAME)
        meta = _read_json(meta_path) if meta_path.is_file() else {}
        job = meta_job_name(meta) or path_job_name(path, root)
        runs.append(Run(job, _train_tags(meta), dict(_read_json(path))))
    return runs


def load_bench_runs(roots: Iterable[Path]) -> list[Run]:
    """One Run per bench report (``<train-job>.json``) under ``roots``. JSON that is not a bench report is skipped."""
    runs: list[Run] = []
    for _root, path in _walk(roots, "*.json"):
        data = _read_json(path)
        if not isinstance(data, dict) or "train_job" not in data or "metrics" not in data:
            logger.warning("%s is not a bench report; skipped", path)
            continue
        tags = {str(k): str(v) for k, v in dict(data.get("tags") or {}).items() if v not in (None, "")}
        runs.append(Run(str(data["train_job"]), tags, dict(data["metrics"])))
    return runs


# --- joining -----------------------------------------------------------------------------------------------------


def _default_variant(family: str) -> str:
    return "native" if family == "crfsuite" else "torch"


def _refuse_duplicates(runs: list[Run], what: str) -> None:
    seen: set[str] = set()
    for run in runs:
        if run.job in seen:
            raise ValueError(f"two {what}s would share the name {run.job!r}")
        seen.add(run.job)


def _keep_round(runs: list[Run], round_tags: set[str] | None) -> list[Run]:
    if round_tags is None:
        return list(runs)
    # A run with no round tag cannot be placed in a round, so it is kept.
    return [run for run in runs if "round" not in run.tags or run.tags["round"] in round_tags]


def _scope(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {key[len(prefix):]: value for key, value in metrics.items() if key.startswith(prefix)}


def _labelled(scope: dict[str, float], prefix: str) -> dict[str, float]:
    return {key[len(prefix):]: value for key, value in scope.items() if key.startswith(prefix)}


def _row(run: Run, variant: str, scope: dict[str, float], size_mb: float | None) -> Row:
    p95_t4 = scope.get(f"t{LATENCY_THREADS}/len{LATENCY_LEN}/p95_ms")
    p95_t1 = scope.get(f"t1/len{LATENCY_LEN}/p95_ms")
    if p95_t4 is not None:
        latency, threads = p95_t4, LATENCY_THREADS
    elif p95_t1 is not None:
        latency, threads = p95_t1, 1
    else:
        latency, threads = None, None
    rss = scope.get(f"t{threads}/rss_mb") if threads is not None else None
    return Row(
        model=run.job,
        head=run.tags.get("head", ""),
        family=run.tags.get("family", ""),
        variant=variant,
        round=run.tags.get("round", ""),
        f1_realistic=scope.get(MICRO_KEY),
        pipe_f1_realistic=scope.get(PIPE_KEY),
        f1_cyrl=scope.get(QUALITY_KEY),
        f1_per_label=_labelled(scope, LABEL_PREFIX),
        f1_per_script=_labelled(scope, SCRIPT_PREFIX),
        fp_per_1k=scope.get(FP_KEY),
        kk_latn_f1=scope.get(KK_LATN_KEY),
        p95_128_t4=p95_t4,
        p95_128_t1=p95_t1,
        latency_ms=latency,
        latency_threads=threads,
        size_mb=size_mb,
        rss_mb=rss,
        model_name=run.tags.get("model_name", ""),
    )


def _bench_rows(run: Run) -> list[Row]:
    rows = []
    for variant in VARIANT_ORDER:
        prefix = f"bench/{variant}/"
        if not any(key.startswith(prefix) for key in run.metrics):
            continue
        scope = _scope(run.metrics, prefix)
        rows.append(_row(run, variant, scope, scope.get("size_mb")))
    return rows


def collect(
    train_runs: list[Run], bench_runs: list[Run], *, round_tag: str | None = None, baseline_round: str | None = None,
) -> list[Row]:
    """Rows for every (job, variant). Bench reports supply the variant rows of their job; a training run without a
    bench report gets one row for its own variant, with blank latency and size. Rows are sorted by model and variant.
    With ``round_tag``, only that round's runs are kept, plus those of ``baseline_round`` when it is given (the softmax
    runs that a CRF row is compared with).
    """
    round_tags = None if round_tag is None else {round_tag, *([baseline_round] if baseline_round else [])}
    train = _keep_round(train_runs, round_tags)
    bench = _keep_round(bench_runs, round_tags)
    _refuse_duplicates(train, "training run")
    _refuse_duplicates(bench, "bench report")

    benched = {run.job for run in bench}
    rows: list[Row] = []
    for run in train:
        if run.job not in benched:
            rows.append(_row(run, _default_variant(run.tags.get("family", "")), dict(run.metrics), None))
    for run in bench:
        rows.extend(_bench_rows(run))
    return sorted(rows, key=lambda r: (r.model, VARIANT_ORDER.index(r.variant) if r.variant in VARIANT_ORDER else 9))


# --- analysis ----------------------------------------------------------------------------------------------------


def _plottable(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.f1_cyrl is not None and r.latency_ms is not None]


def _dominates(a: Row, b: Row) -> bool:
    """``a`` is at least as good as ``b`` on both axes (higher Cyrillic F1, lower latency) and better on one."""
    assert a.f1_cyrl is not None and a.latency_ms is not None and b.f1_cyrl is not None and b.latency_ms is not None
    return (
        a.f1_cyrl >= b.f1_cyrl
        and a.latency_ms <= b.latency_ms
        and (a.f1_cyrl > b.f1_cyrl or a.latency_ms < b.latency_ms)
    )


def pareto(rows: list[Row]) -> list[Row]:
    """The rows no other row dominates on (Cyrillic F1 higher, latency lower). Rows missing either value are left out.
    Returned sorted by latency. The returned objects are the same ones passed in."""
    points = _plottable(rows)
    front = [r for r in points if not any(_dominates(o, r) for o in points if o is not r)]
    return sorted(front, key=lambda r: (r.latency_ms, -(r.f1_cyrl or 0.0)))


def _int8_pairs(rows: list[Row]) -> list[tuple[Row, Row]]:
    by_model: dict[str, dict[str, Row]] = {}
    for r in rows:
        by_model.setdefault(r.model, {})[r.variant] = r
    return [(v["fp32"], v["int8"]) for _, v in sorted(by_model.items()) if "fp32" in v and "int8" in v]


def _head_pairs(rows: list[Row]) -> list[tuple[Row, Row | None]]:
    """Each CRF-head row (family ``hf``, head ``crf``) with its softmax baseline: the softmax row of the same model name
    and variant from another round. A CRF row is never a baseline, and a crfsuite run is not a CRF-head row. The
    baseline is None when there is none."""
    pairs: list[tuple[Row, Row | None]] = []
    for crf in rows:
        if crf.head != "crf" or crf.family != "hf":
            continue
        baseline = None
        if crf.model_name:
            baseline = next((
                r for r in rows
                if r.head == "softmax" and r.model_name == crf.model_name and r.variant == crf.variant
                and r.round != crf.round
            ), None)
        pairs.append((crf, baseline))
    return pairs


# --- output ------------------------------------------------------------------------------------------------------


def _num(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _delta(value: float | None, base: float | None) -> str:
    return "-" if value is None or base is None else f"{value - base:+.3f}"


def _latency_cell(row: Row) -> str:
    if row.latency_ms is None:
        return "-"
    return f"{row.latency_ms:.1f} ({row.latency_threads} thr)"


def _pct(value: float | None, base: float | None) -> str:
    if value is None or base is None or base == 0:
        return "-"
    return f"{(value - base) / base * 100:+.0f}%"


def _ceiling_cell(row: Row) -> str:
    if row.latency_ms is None:
        return "-"
    return f"over {CEILING_MS:.0f} ms" if row.latency_ms > CEILING_MS else "ok"


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(cells) + " |" for cells in body)
    return lines


def _markdown(rows: list[Row], round_tag: str) -> str:
    front = {id(r) for r in pareto(rows)}
    ranked = sorted(
        rows,
        key=lambda r: (-(r.f1_cyrl) if r.f1_cyrl is not None else float("inf"), r.model, r.variant),
    )
    lines = [f"# QShield round {round_tag or '?'} report", ""]
    lines.append(
        "Quality is the micro F1 over the Cyrillic examples of `test_realistic` (`f1_cyrl`). Latency is the CPU p95 "
        f"of {LATENCY_LEN} pre-tokens at {LATENCY_THREADS} threads; a CRF model has no thread setting and is shown at "
        f"its single thread. The ceiling is {CEILING_MS:.0f} ms (spec 3)."
    )
    lines.append("")
    lines.append(f"Rows: {len(rows)}. On the Pareto front: {len(front)}. Plotted: {len(_plottable(rows))}.")
    lines.append("")
    if not rows:
        lines.append("No rows: no training metrics or bench reports were found for this round.")
        lines.append("")

    lines.append("## Models ranked by Cyrillic F1")
    lines.append("")
    body = [[
        str(i), r.model, r.head or "-", r.variant, _num(r.f1_cyrl), _num(r.f1_realistic), _num(r.pipe_f1_realistic),
        "front" if id(r) in front else "", _latency_cell(r), _ceiling_cell(r), _num(r.size_mb, 1),
        _num(r.rss_mb, 1), _num(r.kk_latn_f1), _num(r.fp_per_1k),
    ] for i, r in enumerate(ranked, 1)]
    lines.extend(_table(
        ["#", "Model", "Head", "Variant", "Cyrillic F1", "Micro F1", "Pipeline F1", "Pareto",
         f"p95 {LATENCY_LEN} ms", "Ceiling", "Size MB", "RSS MB", "kk-latn F1", "FP per 1k"],
        body,
    ))
    lines.append("")

    lines.append("## Pareto front")
    lines.append("")
    if front:
        for r in pareto(rows):
            lines.append(f"- {r.model} ({r.variant}): Cyrillic F1 {_num(r.f1_cyrl)}, {_latency_cell(r)}")
    else:
        lines.append("No row has both a Cyrillic F1 and a latency.")
    lines.append("")

    lines.append("## int8 vs fp32 (quantisation cost)")
    lines.append("")
    pairs = _int8_pairs(rows)
    if pairs:
        body = [[
            fp.model, _num(fp.f1_cyrl), _num(i8.f1_cyrl), _delta(i8.f1_cyrl, fp.f1_cyrl),
            _num(fp.f1_realistic), _num(i8.f1_realistic), _delta(i8.f1_realistic, fp.f1_realistic),
            _num(fp.size_mb, 1), _num(i8.size_mb, 1),
        ] for fp, i8 in pairs]
        lines.extend(_table(
            ["Model", "fp32 Cyrillic F1", "int8 Cyrillic F1", "Delta", "fp32 Micro F1", "int8 Micro F1", "Delta",
             "fp32 size MB", "int8 size MB"],
            body,
        ))
    else:
        lines.append("No model has both an fp32 and an int8 row.")
    lines.append("")

    lines.append("## CRF head vs softmax")
    lines.append("")
    heads = _head_pairs(rows)
    if heads:
        body = [[
            crf.model, (crf.model_name or "-"), crf.variant,
            _num(sm.f1_cyrl) if sm else "-", _num(crf.f1_cyrl), _delta(crf.f1_cyrl, sm.f1_cyrl if sm else None),
            _num(sm.p95_128_t4, 1) if sm else "-", _num(crf.p95_128_t4, 1),
            _pct(crf.p95_128_t4, sm.p95_128_t4 if sm else None),
        ] for crf, sm in heads]
        lines.extend(_table(
            ["Job", "Model", "Variant", "Softmax Cyrillic F1", "CRF Cyrillic F1", "Delta", "Softmax p95 128 ms",
             "CRF p95 128 ms", "p95 change"],
            body,
        ))
        lines.append("")
        lines.append("### Per-label F1 delta (CRF minus softmax)")
        lines.append("")
        based = [(crf, sm) for crf, sm in heads if sm is not None]
        labels = sorted({label for crf, sm in based for label in {**crf.f1_per_label, **sm.f1_per_label}})
        if not based:
            lines.append("No CRF row has a softmax baseline.")
        elif labels:
            body = [[crf.model, (crf.model_name or "-"), crf.variant] + [
                _delta(crf.f1_per_label.get(label), sm.f1_per_label.get(label)) for label in labels
            ] for crf, sm in based]
            lines.extend(_table(["Job", "Model", "Variant", *labels], body))
        else:
            lines.append("No per-label F1 in the reports.")
    else:
        lines.append("No CRF head row: nothing to compare.")
    lines.append("")

    labels = sorted({label for r in rows for label in r.f1_per_label})
    lines.append("## Per-label F1 (test_realistic)")
    lines.append("")
    if labels:
        body = [[r.model, r.variant] + [_num(r.f1_per_label.get(label)) for label in labels] for r in ranked]
        lines.extend(_table(["Model", "Variant", *labels], body))
    else:
        lines.append("No per-label F1 in the reports.")
    lines.append("")

    scripts = sorted({script for r in rows for script in r.f1_per_script})
    lines.append("## Per-script F1 (test_realistic)")
    lines.append("")
    if scripts:
        body = [[r.model, r.variant] + [_num(r.f1_per_script.get(s)) for s in scripts] for r in ranked]
        lines.extend(_table(["Model", "Variant", *scripts], body))
    else:
        lines.append("No per-script F1 in the reports.")
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- A blank (`-`) is a value the inputs did not contain: no bench report for the job, or a variant the "
                 "bench did not run.")
    lines.append("- Latency and size come from the bench reports; Cyrillic F1 comes from the bench when it exists and "
                 "from the training metrics otherwise.")
    lines.append("")
    return "\n".join(lines)


def _plot(rows: list[Row], path: Path, round_tag: str) -> None:
    # Imported here so that reading or joining reports never needs matplotlib.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    points = _plottable(rows)
    front = pareto(rows)
    fig = Figure(figsize=(9, 5.5), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    for variant in VARIANT_ORDER:
        group = [r for r in points if r.variant == variant]
        if group:
            ax.scatter(
                [r.latency_ms for r in group], [r.f1_cyrl for r in group],
                color=COLORS[variant], label=variant, s=45, zorder=3,
            )
    if front:
        ax.plot([r.latency_ms for r in front], [r.f1_cyrl for r in front], color="black", linewidth=1,
                zorder=2, label="Pareto front")
        ax.scatter([r.latency_ms for r in front], [r.f1_cyrl for r in front], facecolors="none",
                   edgecolors="black", s=170, linewidths=1.2, zorder=4)
    for r in points:
        ax.annotate(f"{r.model} {r.variant}", (r.latency_ms, r.f1_cyrl), xytext=(4, 4),
                    textcoords="offset points", fontsize=6)
    ax.axvline(CEILING_MS, linestyle="--", color="firebrick", linewidth=1, label=f"{CEILING_MS:.0f} ms ceiling")
    if not points:
        ax.text(0.5, 0.5, "no row has both a Cyrillic F1 and a latency", transform=ax.transAxes, ha="center")
    ax.set_xlabel(f"CPU p95 latency, {LATENCY_LEN} pre-tokens, {LATENCY_THREADS} threads (ms)")
    ax.set_ylabel("Cyrillic micro F1 (test_realistic)")
    ax.set_title(f"QShield round {round_tag or '?'}: quality versus latency")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, format="png")


def write_report(rows: list[Row], out_dir: Path, *, round_tag: str = "") -> list[Path]:
    """Write ``report.md`` and ``pareto.png`` into ``out_dir`` and return both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / REPORT_FILE
    md_path.write_text(_markdown(rows, round_tag), encoding="utf-8")
    png_path = out_dir / PLOT_FILE
    _plot(rows, png_path, round_tag)
    return [md_path, png_path]
