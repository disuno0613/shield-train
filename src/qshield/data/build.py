"""Dataset builder: real sources, synthetic and LLM data, train-only augmentation, mix, and the dataset card.

Order (keeps dev and test free of leakage):
1. Load the real sources. Each source's test split becomes ``test_<source>``. Dev is ``dev_fraction`` of
   the train split, taken by hash.
2. Build ``test_kk_latn`` by transliterating ``test_kaznerd``.
3. Render synthetic dev and test data from held-out pools and templates, and synthetic train data from
   train pools and templates.
4. LLM data (only when enabled): test prompts use held-out values and test styles and topics; the train
   pool uses train values and train styles and topics.
5. ``exclude_hashes`` is the hash set of every dev and test text. Real train rows with one of those texts are
   dropped first, then train is augmented (transliteration and lowercasing), so no copy of an eval text
   reaches train (R39).
6. ``build_mix`` over real train (after the unannotated-pattern prefilter) and synthetic train.
7. Write the JSONL files and ``stats.json`` (counts, hashes, config), and ``README.md`` from those stats.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import random
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from qshield import tracking
from qshield.aws.settings import AwsSettings
from qshield.data import llm_gen
from qshield.data.filters import has_unannotated_pattern
from qshield.data.llm_cache import CachingClient
from qshield.data.llm_gen import BedrockClient, LLMClient
from qshield.data.sampling import MixConfig, bucket_of, build_mix
from qshield.data.schema import Example, text_hash, write_jsonl
from qshield.data.sources.collection3 import load_collection3
from qshield.data.sources.common import LoadStats
from qshield.data.sources.conll2003 import load_conll2003
from qshield.data.sources.fewnerd import load_fewnerd
from qshield.data.sources.kaznerd import load_kaznerd
from qshield.data.sources.nerel import load_nerel
from qshield.data.synth.templates import SLOT_LABELS, Template, load_templates, render
from qshield.data.synth.values import ValueFactory, ValuePools
from qshield.data.translit import lowercase_example, translit_example
from qshield.labels import MODEL_LABELS

_LOADERS: dict[str, Callable[..., Any]] = {
    "collection3": load_collection3,
    "conll2003": load_conll2003,
    "fewnerd": load_fewnerd,
    "kaznerd": load_kaznerd,
    "nerel": load_nerel,
}

TEMPLATE_LANGS: tuple[str, ...] = ("kk", "ru", "en", "mixed")
TRANSLIT_KK_SCHEMES: tuple[str, ...] = ("kk_latin_2021", "kk_informal")
TRANSLIT_RU_SCHEMES: tuple[str, ...] = ("ru_gost", "ru_informal")
TEST_KK_LATN_SCHEME = "kk_latin_2021"
# Dev and test synthetic data get 1/EVAL_DIVISOR of the train volume per label and of the negatives.
EVAL_DIVISOR = 8
DEV_HASH_MODULUS = 10_000
# Synthetic rendering gives up after this many renders per target mention (R40).
MAX_ATTEMPTS_PER_MENTION = 50
LLM_LANGS: tuple[str, ...] = ("kk", "ru", "en", "mixed")

_LLM_MISSING_MODEL = "set llm.model_id to a Bedrock inference profile id"
# GenerateStats counters for rows that were not kept.
_LLM_DROP_FIELDS = ("bad_json", "missing_values", "overlap", "misaligned")
DATASET_EXPERIMENT = "qshield-datasets"
logger = logging.getLogger(__name__)
_SLOT_TYPE_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*:([a-z_]+)")


@dataclass
class TranslitConfig:
    kk_share: float = 0.35
    ru_share: float = 0.1
    entity_only_share: float = 0.3
    lowercase_share: float = 0.1


@dataclass
class SyntheticConfig:
    per_label_mentions: int = 8000
    negatives: int = 0


@dataclass
class LLMConfig:
    enabled: bool = False
    model_id: str | None = None
    region: str = "eu-central-1"
    n_train: int = 0
    n_test: int = 0
    train_styles: list[str] = field(default_factory=list)
    train_topics: list[str] = field(default_factory=list)
    test_styles: list[str] = field(default_factory=list)
    test_topics: list[str] = field(default_factory=list)
    concurrency: int = 8
    # Bounds each reply, reasoning tokens included. A cut-off reply is not valid JSON, so it is dropped.
    max_tokens: int = 4096
    cache_dir: str | None = None
    seed_dir: Path | None = None
    max_error_rate: float = 0.02
    min_calls_for_rate: int = 50


@dataclass
class UnlabeledConfig:
    langs: list[str] = field(default_factory=lambda: ["kk", "ru", "en"])
    chars_per_lang: int = 300_000_000


@dataclass
class BuildConfig:
    version: str
    raw_root: Path
    out_root: Path
    resources_dir: Path
    seed: int
    sources: list[str]
    translit: TranslitConfig
    synthetic: SyntheticConfig
    llm: LLMConfig
    mix: MixConfig
    dev_fraction: float = 0.05
    unlabeled: UnlabeledConfig = field(default_factory=UnlabeledConfig)


_PATH_FIELDS = ("raw_root", "out_root", "resources_dir")


def load_build_config(path: str | Path, **overrides: Any) -> BuildConfig:
    """Read a builder YAML file. ``overrides`` replace top-level fields, for example ``out_root=tmp_path``."""
    with Path(path).open(encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    cfg = BuildConfig(
        version=str(data["version"]),
        raw_root=Path(data["raw_root"]),
        out_root=Path(data["out_root"]),
        resources_dir=Path(data["resources_dir"]),
        seed=int(data["seed"]),
        sources=list(data["sources"]),
        translit=TranslitConfig(**data.get("translit", {})),
        synthetic=SyntheticConfig(**data.get("synthetic", {})),
        llm=LLMConfig(**data.get("llm", {})),
        mix=MixConfig(**data["mix"]),
        dev_fraction=float(data.get("dev_fraction", 0.05)),
        unlabeled=UnlabeledConfig(**data.get("unlabeled", {})),
    )
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown build config field {key!r}")
        setattr(cfg, key, Path(value) if key in _PATH_FIELDS else value)
    return cfg


# Helpers

def _is_dev(ex: Example, fraction: float) -> bool:
    return int(text_hash(ex.text), 16) % DEV_HASH_MODULUS < round(fraction * DEV_HASH_MODULUS)


def _load(cfg: BuildConfig, source: str, split: str) -> tuple[list[Example], LoadStats]:
    stats = LoadStats()
    examples = list(_LOADERS[source](cfg.raw_root / source, split, stats=stats))
    return examples, stats


def _drop_eval_overlap(examples: list[Example], eval_hashes: set[str]) -> tuple[list[Example], int]:
    """Drop real train rows whose text is a dev or test text. Returns the kept rows and the drop count."""
    kept = [ex for ex in examples if text_hash(ex.text) not in eval_hashes]
    return kept, len(examples) - len(kept)


def _dedup_by_text(examples: list[Example]) -> tuple[list[Example], int]:
    """Keep the first example per text hash, in id order. Returns the kept rows and the drop count."""
    seen: set[str] = set()
    kept: list[Example] = []
    for ex in sorted(examples, key=lambda e: e.id):
        digest = text_hash(ex.text)
        if digest not in seen:
            seen.add(digest)
            kept.append(ex)
    return kept, len(examples) - len(kept)


def _prefilter(examples: list[Example]) -> tuple[list[Example], Counter]:
    """Drop examples whose text matches a date, money or address pattern the source did not annotate (R27)."""
    kept: list[Example] = []
    dropped: Counter = Counter()
    for ex in examples:
        if has_unannotated_pattern(ex):
            dropped[ex.source] += 1
        else:
            kept.append(ex)
    return kept, dropped


def _augment(real_train: list[Example], cfg: BuildConfig, rng: random.Random) -> tuple[list[Example], Counter]:
    """Transliteration and lowercasing copies of real train examples. Returns the copies and counters."""
    tl = cfg.translit
    out: list[Example] = []
    counts: Counter = Counter()
    for ex in real_train:
        if ex.lang == "kk" and rng.random() < tl.kk_share:
            scheme = rng.choice(TRANSLIT_KK_SCHEMES)
        elif ex.lang == "ru" and rng.random() < tl.ru_share:
            scheme = rng.choice(TRANSLIT_RU_SCHEMES)
        else:
            scheme = None
        if scheme is not None:
            entity_only = rng.random() < tl.entity_only_share
            copy = translit_example(ex, scheme, rng, entity_only=entity_only)
            out.append(copy)
            counts["translit"] += 1
            counts["translit_entity_only"] += int(entity_only)
            counts["translit_span_drops"] += len(ex.spans) - len(copy.spans)
        if rng.random() < tl.lowercase_share:
            out.append(lowercase_example(ex))
            counts["lowercase"] += 1
    return out, counts


def _templates(directory: Path, split: str) -> list[Template]:
    templates: list[Template] = []
    for lang in TEMPLATE_LANGS:
        templates.extend(load_templates(directory, lang, split))
    return templates


def _label_set(text: str) -> set[str]:
    """Model labels of the labelled slots in a template text."""
    labels = {SLOT_LABELS[t] for t in _SLOT_TYPE_RE.findall(text)}
    return {lab for lab in labels if lab is not None}


def _render_synthetic(
    templates: list[Template],
    factory: ValueFactory,
    rng: random.Random,
    per_label: int,
    negatives: int,
    split: str,
) -> list[Example]:
    """Render positives until every model label has ``per_label`` mentions, then ``negatives`` zero-span examples."""
    positives = [t for t in templates if _label_set(t.text)]
    negs = [t for t in templates if not _label_set(t.text)]
    by_label: dict[str, list[Template]] = {lab: [] for lab in MODEL_LABELS}
    for t in positives:
        for lab in _label_set(t.text):
            by_label[lab].append(t)
    counts: Counter = Counter()
    out: list[Example] = []
    # R40: bound the renders so a label that never appears raises instead of looping forever.
    max_attempts = MAX_ATTEMPTS_PER_MENTION * per_label * len(MODEL_LABELS)
    attempts = 0
    while True:
        deficit = [lab for lab in MODEL_LABELS if counts[lab] < per_label]
        if not deficit:
            break
        attempts += 1
        if attempts > max_attempts:
            raise ValueError(
                f"could not reach {per_label} {split} mentions for {', '.join(deficit)} "
                f"within {max_attempts} renders"
            )
        lab = rng.choice(deficit)
        if not by_label[lab]:
            raise ValueError(f"no {split} templates contain label {lab}")
        ex = render(rng.choice(by_label[lab]), factory, rng)
        out.append(ex)
        counts.update(sp.label for sp in ex.spans)
    if negatives and not negs:
        raise ValueError(f"no {split} negative templates")
    for _ in range(negatives):
        out.append(render(rng.choice(negs), factory, rng))
    return out


def _check_llm_config(cfg: BuildConfig) -> None:
    """Train and test prompt styles and topics must not overlap (spec 7.5, R33)."""
    overlap = set(cfg.llm.train_styles) & set(cfg.llm.test_styles)
    if overlap:
        raise ValueError(f"llm train_styles and test_styles must be disjoint; overlap: {sorted(overlap)}")
    overlap = set(cfg.llm.train_topics) & set(cfg.llm.test_topics)
    if overlap:
        raise ValueError(f"llm train_topics and test_topics must be disjoint; overlap: {sorted(overlap)}")


def _resolve_llm_client(cfg: BuildConfig, llm_client: LLMClient | None) -> LLMClient:
    if llm_client is not None:
        return llm_client
    if cfg.llm.model_id is None:
        raise ValueError(_LLM_MISSING_MODEL)
    return BedrockClient(
        cfg.llm.model_id,
        cfg.llm.region,
        max_tokens=cfg.llm.max_tokens,
        max_pool_connections=max(10, cfg.llm.concurrency),
    )


def _usage(meter: BedrockClient | None) -> dict[str, int]:
    """Counters of the calls ``meter`` made itself. Cache hits make no call, so they add nothing."""
    if meter is None:
        return {"llm_truncated": 0, "llm_input_tokens": 0, "llm_output_tokens": 0}
    return meter.counters()


def _llm_examples(
    client: LLMClient,
    meter: BedrockClient | None,
    pools: ValuePools,
    n: int,
    styles: list[str],
    topics: list[str],
    rng: random.Random,
    llm_cfg: LLMConfig,
) -> tuple[list[Example], Any]:
    if n <= 0:
        return [], None
    factory = ValueFactory(pools, rng)
    specs = llm_gen.make_specs(factory, n, list(LLM_LANGS), styles, topics, rng)
    before = _usage(meter)
    examples = list(
        llm_gen.generate(
            client, specs, rng, source="llm", max_workers=llm_cfg.concurrency,
            max_error_rate=llm_cfg.max_error_rate, min_calls_for_rate=llm_cfg.min_calls_for_rate,
        )
    )
    after = _usage(meter)
    stats = dataclasses.asdict(llm_gen.generate.stats)  # type: ignore[attr-defined]
    stats.update({key: after[key] - before[key] for key in after})
    return examples, stats


def _git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _breakdown(examples: list[Example]) -> list[dict[str, Any]]:
    """Counts per label x lang x script x source. An example with no spans counts under label NONE."""
    example_counts: Counter = Counter()
    mention_counts: Counter = Counter()
    for ex in examples:
        labels = sorted({sp.label for sp in ex.spans}) or ["NONE"]
        for lab in labels:
            example_counts[(lab, ex.lang, ex.script, ex.source)] += 1
        for sp in ex.spans:
            mention_counts[(sp.label, ex.lang, ex.script, ex.source)] += 1
    return [
        {
            "label": lab,
            "lang": lang,
            "script": script,
            "source": source,
            "examples": example_counts[(lab, lang, script, source)],
            "mentions": mention_counts[(lab, lang, script, source)],
        }
        for lab, lang, script, source in sorted(example_counts)
    ]


def _split_summary(examples: list[Example]) -> dict[str, Any]:
    mentions = Counter(sp.label for ex in examples for sp in ex.spans)
    return {
        "examples": len(examples),
        "mentions_by_label": {lab: mentions.get(lab, 0) for lab in MODEL_LABELS},
        "examples_by_bucket": dict(sorted(Counter(bucket_of(ex) for ex in examples).items())),
        "breakdown": _breakdown(examples),
    }


def _write_split(path: Path, examples: list[Example]) -> None:
    write_jsonl(path, sorted(examples, key=lambda e: e.id))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render_readme(stats: dict[str, Any]) -> str:
    lines = [
        f"# QShield NER dataset {stats['version']}",
        "",
        f"- Git HEAD: `{stats['git_head']}`",
        f"- Seed: {stats['seed']}",
        f"- Sources: {', '.join(stats['config']['sources'])}",
        f"- LLM data: {'yes' if stats['llm_enabled'] else 'no'}",
        "",
        "## Splits",
        "",
        "| split | examples | " + " | ".join(MODEL_LABELS) + " |",
        "|---|---:|" + "---:|" * len(MODEL_LABELS),
    ]
    for name, summary in stats["splits"].items():
        mentions = summary["mentions_by_label"]
        row = " | ".join(str(mentions[lab]) for lab in MODEL_LABELS)
        lines.append(f"| {name} | {summary['examples']} | {row} |")
    lines += ["", "Counts of mentions per label. Full breakdown by lang, script and source is in `stats.json`.", ""]
    lines += ["## Mix (train)", "", "| bucket | target | actual | real | synthetic |", "|---|---:|---:|---:|---:|"]
    for bucket, st in sorted(stats["build_mix"].items()):
        lines.append(f"| {bucket} | {st['target']} | {st['actual']} | {st['real']} | {st['synthetic']} |")
    lines += ["", "## Prefilter drops (real train)", "", "| source | dropped |", "|---|---:|"]
    for source, n in sorted(stats["prefilter_drops"].items()):
        lines.append(f"| {source} | {n} |")
    lines += ["", "## Files", "", "| file | rows | sha256 |", "|---|---:|---|"]
    for name, info in stats["files"].items():
        lines.append(f"| {name} | {info['rows']} | `{info['sha256']}` |")
    return "\n".join(lines) + "\n"


# Orchestration

def _log_run(cfg: BuildConfig, out_dir: Path, stats: dict[str, Any], settings: AwsSettings | None) -> None:
    """Log the finished build as one MLflow run. Never raises: the dataset is already on disk."""
    uri = tracking.tracking_uri(settings)
    if uri is None:
        return
    try:
        # The global URI must be the run's URI for every MLflow request, including the SageMaker header plugin's.
        with tracking.global_tracking_uri(uri):
            status = tracking.unready_status(uri, settings.session() if settings is not None else None)
            if status is not None:
                logger.warning("MLflow server %s; skipping run logging", status)
                return
            with tracking.start_run(
                DATASET_EXPERIMENT,
                f"dataset-{cfg.version}",
                params={"version": cfg.version, "seed": cfg.seed, "mix_total": stats["splits"]["train"]["examples"]},
                tags={"dataset_version": cfg.version},
                uri=uri,
            ) as run:
                metrics: dict[str, float] = {f"{name}_examples": s["examples"] for name, s in stats["splits"].items()}
                for split in ("train", "test"):
                    gen = stats["llm"].get(split)
                    if gen:
                        metrics[f"llm_{split}_drops"] = sum(gen[field] for field in _LLM_DROP_FIELDS)
                        metrics[f"llm_{split}_errors"] = gen["llm_errors"]
                cache = stats["llm"].get("cache")
                if cache:
                    metrics["llm_cache_hits"] = cache["hits"]
                    metrics["llm_cache_misses"] = cache["misses"]
                run.log_metrics(metrics)
                run.log_artifact(out_dir / "stats.json")
    except Exception as exc:  # noqa: BLE001 - any tracking failure must not lose the built dataset
        logger.warning("MLflow logging failed; the dataset in %s is complete: %s", out_dir, exc)


def build_dataset(cfg: BuildConfig, llm_client: LLMClient | None = None, *, settings: AwsSettings | None = None) -> Path:
    """Build ``<out_root>/<version>/`` and return that directory.

    The build is logged as an MLflow run when ``tracking.tracking_uri(settings)`` is set. ``settings`` is optional.
    """
    client: LLMClient | None = None
    meter: BedrockClient | None = None
    caching: CachingClient | None = None
    if cfg.llm.enabled:
        _check_llm_config(cfg)
        client = _resolve_llm_client(cfg, llm_client)
        meter = client if isinstance(client, BedrockClient) else None
        if cfg.llm.cache_dir is not None:
            if cfg.llm.model_id is None:
                raise ValueError(_LLM_MISSING_MODEL)  # the cache key must name the model
            caching = CachingClient(
                client, Path(cfg.llm.cache_dir), cfg.llm.model_id, seed_dir=cfg.llm.seed_dir,
            )
            client = caching

    rng = random.Random(cfg.seed)
    out_dir = cfg.out_root / cfg.version

    # 1. Real sources
    real_train: list[Example] = []
    real_dev: list[Example] = []
    test_by_source: dict[str, list[Example]] = {}
    load_stats: dict[str, Any] = {}
    for source in cfg.sources:
        train_examples, train_stats = _load(cfg, source, "train")
        test_examples, test_stats = _load(cfg, source, "test")
        load_stats[source] = {"train": dataclasses.asdict(train_stats), "test": dataclasses.asdict(test_stats)}
        for ex in train_examples:
            (real_dev if _is_dev(ex, cfg.dev_fraction) else real_train).append(ex)
        test_by_source[source] = test_examples

    # 2. Transliterated test set
    kaznerd_test = test_by_source.get("kaznerd", [])
    test_kk_latn = [translit_example(ex, TEST_KK_LATN_SCHEME, rng) for ex in kaznerd_test]

    # 3. Synthetic dev, test and train
    templates_dir = cfg.resources_dir / "templates"
    train_pools = ValuePools.load(cfg.resources_dir, "train")
    heldout_pools = ValuePools.load(cfg.resources_dir, "heldout")
    eval_per_label = cfg.synthetic.per_label_mentions // EVAL_DIVISOR
    eval_negatives = cfg.synthetic.negatives // EVAL_DIVISOR
    syn_train = _render_synthetic(
        _templates(templates_dir, "train"),
        ValueFactory(train_pools, rng),
        rng,
        cfg.synthetic.per_label_mentions,
        cfg.synthetic.negatives,
        "train",
    )
    syn_dev = _render_synthetic(
        _templates(templates_dir, "heldout"),
        ValueFactory(heldout_pools, rng),
        rng,
        eval_per_label,
        eval_negatives,
        "heldout",
    )
    syn_test = _render_synthetic(
        _templates(templates_dir, "heldout"),
        ValueFactory(heldout_pools, rng),
        rng,
        eval_per_label,
        eval_negatives,
        "heldout",
    )

    # 4. LLM data (only when enabled)
    llm_train: list[Example] = []
    llm_test: list[Example] = []
    llm_stats: dict[str, Any] = {"train": None, "test": None}
    if client is not None:
        llm_train, llm_stats["train"] = _llm_examples(
            client, meter, train_pools, cfg.llm.n_train, cfg.llm.train_styles, cfg.llm.train_topics, rng, cfg.llm,
        )
        llm_test, llm_stats["test"] = _llm_examples(
            client, meter, heldout_pools, cfg.llm.n_test, cfg.llm.test_styles, cfg.llm.test_topics, rng, cfg.llm,
        )
        if caching is not None:
            llm_stats["cache"] = caching.stats()

    # Eval sets are fixed before any train row is augmented (R39). Synthetic dev and test rows are
    # deduplicated by text. Dev then loses every row whose text is a test text.
    syn_test, dedup_test = _dedup_by_text(syn_test)
    test_sets: dict[str, list[Example]] = {f"test_{s}": test_by_source[s] for s in cfg.sources}
    test_sets["test_kk_latn"] = test_kk_latn
    test_sets["test_synthetic"] = syn_test
    if client is not None:
        test_sets["test_realistic"] = llm_test
    test_hashes = {text_hash(e.text) for examples in test_sets.values() for e in examples}
    real_dev, dev_overlap_real = _drop_eval_overlap(real_dev, test_hashes)
    syn_dev, dev_overlap_syn = _drop_eval_overlap(syn_dev, test_hashes)
    syn_dev, dedup_dev = _dedup_by_text(syn_dev)
    dev = real_dev + syn_dev
    dev_test_overlap_drops = dev_overlap_real + dev_overlap_syn
    eval_dedup_drops = dedup_dev + dedup_test
    exclude_hashes = {text_hash(e.text) for e in dev} | test_hashes

    # 5. Augment train only. A real train row whose text is a dev or test text is dropped before
    # augmentation, so none of its copies (translit, lowercase) can reach train (R39).
    real_train, train_eval_overlap_drops = _drop_eval_overlap(real_train, exclude_hashes)
    real_train, prefilter_drops = _prefilter(real_train)
    augmented, augment_counts = _augment(real_train, cfg, rng)

    # 7. Mix
    mix = build_mix(real_train + augmented, syn_train + llm_train, cfg.mix, exclude_hashes)
    mix_stats = dict(build_mix.stats)  # type: ignore[attr-defined]

    # 8. Write files, then the dataset card
    out_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[Example]] = {"train": mix, "dev": dev, **test_sets}
    file_info: dict[str, dict[str, Any]] = {}
    for name, examples in splits.items():
        path = out_dir / f"{name}.jsonl"
        _write_split(path, examples)
        file_info[path.name] = {"rows": len(examples), "sha256": _sha256(path), "size": path.stat().st_size}

    stats: dict[str, Any] = {
        "version": cfg.version,
        "seed": cfg.seed,
        "git_head": _git_head(),
        "llm_enabled": client is not None,
        "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=str)),
        "splits": {name: _split_summary(examples) for name, examples in splits.items()},
        "load": load_stats,
        "train_eval_overlap_drops": train_eval_overlap_drops,
        "dev_test_overlap_drops": dev_test_overlap_drops,
        "eval_dedup_drops": eval_dedup_drops,
        "prefilter_drops": {s: prefilter_drops.get(s, 0) for s in cfg.sources},
        "translit": dict(augment_counts),
        "llm": llm_stats,
        "build_mix": mix_stats,
        "files": file_info,
    }
    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(_render_readme(stats), encoding="utf-8")
    _log_run(cfg, out_dir, stats, settings)
    return out_dir
