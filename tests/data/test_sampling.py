import itertools
import logging
from collections import Counter
from pathlib import Path

import pytest

from qshield.data.sampling import (
    InfeasibleMixError,
    MixConfig,
    _largest_remainder,
    bucket_of,
    build_mix,
)
from qshield.data.schema import Example, Span, text_hash
from qshield.labels import ALL_LABELS, SOURCE_ANNOTATED

_ids = itertools.count()


def mk(lang, script, source, labels=(), synthetic=True, hard_neg=False):
    n = next(_ids)
    text = f"doc {n} {lang} {source}"
    annotated = ALL_LABELS if synthetic else SOURCE_ANNOTATED.get(source, frozenset({"PERSON", "ORG"}))
    return Example(
        id=f"{source}-{n}",
        text=text,
        tokens=[text],
        token_offsets=[(0, len(text))],
        tags=["O"],
        spans=[Span(0, 1, lab) for lab in labels],
        lang=lang,
        script=script,
        source=source,
        is_synthetic=synthetic,
        is_augmented=False,
        annotated_labels=annotated,
        is_hard_negative=hard_neg,
    )


@pytest.mark.parametrize(
    "lang, script, bucket",
    [
        ("kk", "cyrl", "kk-cyrl"),
        ("kk", "latn", "kk-latn"),
        ("kk", "mixed", "kk-latn"),
        ("ru", "cyrl", "ru"),
        ("en", "latn", "en"),
        ("mixed", "mixed", "mixed"),
        ("mixed", "latn", "mixed"),
    ],
)
def test_bucket_of(lang, script, bucket):
    assert bucket_of(mk(lang, script, "fewnerd")) == bucket


def test_config_loads_from_yaml(tmp_path: Path):
    path = tmp_path / "mix.yaml"
    path.write_text(
        "total: 1000\nlang_mix: {en: 0.5, ru: 0.5}\nseed: 7\nsynthetic_cap: 0.3\n",
        encoding="utf-8",
    )
    cfg = MixConfig.from_yaml(path)
    assert cfg.total == 1000
    assert cfg.lang_mix == {"en": 0.5, "ru": 0.5}
    assert cfg.seed == 7
    assert cfg.synthetic_cap == 0.3
    assert cfg.alpha == 0.5
    assert cfg.source_cap == 0.6
    assert cfg.min_label_mentions == 5000
    assert cfg.max_upsample == 5.0
    assert cfg.negative_share == 0.25


def test_mix_respects_language_targets():
    lang_mix = {"kk-cyrl": 0.2, "kk-latn": 0.1, "ru": 0.3, "en": 0.3, "mixed": 0.1}
    cfg = MixConfig(total=1000, lang_mix=lang_mix, min_label_mentions=0)
    real = []
    for lang, script in [("kk", "cyrl"), ("kk", "latn"), ("ru", "cyrl"), ("en", "latn"), ("mixed", "mixed")]:
        for source in ("fewnerd", "conll2003"):
            real += [mk(lang, script, source, ("PERSON",), synthetic=False) for _ in range(400)]
    mix = build_mix(real, [], cfg, set())
    counts = Counter(bucket_of(ex) for ex in mix)
    assert len(mix) == 1000
    for bucket, share in lang_mix.items():
        assert abs(counts[bucket] - share * 1000) <= 10, bucket


def test_temperature_reduces_dominance():
    # source_cap=1.0 isolates the alpha effect; the cap has its own test below.
    cfg = MixConfig(total=1000, lang_mix={"en": 1.0}, source_cap=1.0, min_label_mentions=0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(9000)]
    real += [mk("en", "latn", "conll2003", ("PERSON",), synthetic=False) for _ in range(1000)]
    mix = build_mix(real, [], cfg, set())
    share_conll = sum(1 for ex in mix if ex.source == "conll2003") / len(mix)
    assert abs(share_conll - 0.25) <= 0.03


def test_source_cap_limits_dominant_source():
    cfg = MixConfig(total=1000, lang_mix={"en": 1.0}, source_cap=0.6, min_label_mentions=0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(9000)]
    real += [mk("en", "latn", "conll2003", ("PERSON",), synthetic=False) for _ in range(1000)]
    mix = build_mix(real, [], cfg, set())
    share_fewnerd = sum(1 for ex in mix if ex.source == "fewnerd") / len(mix)
    assert abs(share_fewnerd - 0.6) <= 0.01


def test_synthetic_cap_infeasible_raises():
    cfg = MixConfig(total=1000, lang_mix={"ru": 0.5, "mixed": 0.5}, synthetic_cap=0.4, min_label_mentions=0)
    real = [mk("ru", "cyrl", "fewnerd", ("PERSON",), synthetic=False) for _ in range(600)]
    synthetic = [mk("mixed", "mixed", "synthetic", ("PERSON",)) for _ in range(600)]
    with pytest.raises(InfeasibleMixError, match="mixed"):
        build_mix(real, synthetic, cfg, set())


def test_negative_share():
    cfg = MixConfig(
        total=1000,
        lang_mix={"en": 1.0},
        synthetic_cap=0.4,
        negative_share=0.25,
        source_cap=1.0,
        min_label_mentions=0,
    )
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(2000)]
    synthetic = [mk("en", "latn", "synthetic", ("PERSON",)) for _ in range(1000)]
    synthetic += [mk("en", "latn", "synthetic", (), hard_neg=True) for _ in range(200)]
    synthetic += [mk("en", "latn", "synthetic", ()) for _ in range(200)]
    mix = build_mix(real, synthetic, cfg, set())
    syn = [ex for ex in mix if ex.is_synthetic]
    zero_span = [ex for ex in syn if not ex.spans]
    assert abs(len(zero_span) / len(syn) - 0.25) <= 0.03
    assert sum(1 for ex in zero_span if ex.is_hard_negative) == 50


def test_shortage_of_negatives_fills_with_positives():
    cfg = MixConfig(total=100, lang_mix={"en": 1.0}, synthetic_cap=0.4, negative_share=0.25, min_label_mentions=0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(500)]
    synthetic = [mk("en", "latn", "synthetic", ("PERSON",)) for _ in range(100)]
    mix = build_mix(real, synthetic, cfg, set())
    syn = [ex for ex in mix if ex.is_synthetic]
    assert len(syn) == 40
    assert all(ex.spans for ex in syn)


def test_shortage_of_positives_fills_with_negatives():
    cfg = MixConfig(total=100, lang_mix={"en": 1.0}, synthetic_cap=0.4, negative_share=0.25, min_label_mentions=0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(500)]
    synthetic = [mk("en", "latn", "synthetic", ("PERSON",)) for _ in range(5)]
    synthetic += [mk("en", "latn", "synthetic", ()) for _ in range(20)]
    mix = build_mix(real, synthetic, cfg, set())
    syn = [ex for ex in mix if ex.is_synthetic]
    assert len(syn) == 25
    assert sum(1 for ex in syn if ex.spans) == 5


def test_exclude_hashes():
    cfg = MixConfig(total=3, lang_mix={"en": 1.0}, min_label_mentions=0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(3)]
    leaked = Example(
        id="leaked-1",
        text="leaked  text",
        tokens=["leaked", "text"],
        token_offsets=[(0, 6), (8, 12)],
        tags=["O", "O"],
        spans=[],
        lang="en",
        script="latn",
        source="fewnerd",
        is_synthetic=False,
        is_augmented=False,
        annotated_labels=frozenset({"PERSON", "ORG"}),
    )
    mix = build_mix([leaked] + real, [], cfg, {text_hash("Leaked text")})
    assert all(text_hash(ex.text) != text_hash("Leaked text") for ex in mix)
    assert len(mix) == 3


def test_deterministic():
    cfg = MixConfig(total=50, lang_mix={"en": 1.0}, synthetic_cap=0.4, min_label_mentions=200, seed=3)
    real = [mk("en", "latn", "fewnerd", ("PERSON", "ORG"), synthetic=False) for _ in range(30)]
    synthetic = [mk("en", "latn", "synthetic", ("PERSON",)) for _ in range(20)]
    assert build_mix(real, synthetic, cfg, set()) == build_mix(real, synthetic, cfg, set())


def test_upsampling_adds_suffixed_real_duplicates():
    cfg = MixConfig(total=10, lang_mix={"en": 1.0}, min_label_mentions=25, max_upsample=5.0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(10)]
    mix = build_mix(real, [], cfg, set())
    assert len(mix) == 25
    assert sum(sp.label == "PERSON" for ex in mix for sp in ex.spans) == 25
    dups = [ex for ex in mix if "#up" in ex.id]
    assert len(dups) == 15
    assert all(not ex.is_synthetic for ex in dups)
    assert len({ex.id for ex in mix}) == len(mix)


def test_probe_source_cap_fills_bucket_and_warns(caplog):
    cfg = MixConfig(total=1000, lang_mix={"en": 1.0}, min_label_mentions=0, source_cap=0.6)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(10)]
    real += [mk("en", "latn", "conll2003", ("PERSON",), synthetic=False) for _ in range(1000)]
    with caplog.at_level(logging.WARNING, logger="qshield.data.sampling"):
        mix = build_mix(real, [], cfg, set())
    assert len(mix) == 1000
    assert build_mix.stats["en"]["actual"] == 1000
    assert build_mix.stats["en"]["per_source"] == {"conll2003": 990, "fewnerd": 10}
    assert any("cap" in r.getMessage() and "breached" in r.getMessage() for r in caplog.records)
    assert len({ex.id for ex in mix}) == 1000


def test_exhausted_sources_reuse_bounded_then_undershoot(caplog):
    cfg = MixConfig(total=20, lang_mix={"en": 1.0}, min_label_mentions=0, max_upsample=2.0)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(3)]
    real += [mk("en", "latn", "conll2003", ("PERSON",), synthetic=False) for _ in range(2)]
    with caplog.at_level(logging.WARNING, logger="qshield.data.sampling"):
        mix = build_mix(real, [], cfg, set())
    # 5 examples, each usable at most ceil(2.0) = 2 times
    assert len(mix) == 10
    assert build_mix.stats["en"]["target"] == 20
    assert build_mix.stats["en"]["actual"] == 10
    bases = Counter(ex.id.split("#up")[0] for ex in mix)
    assert max(bases.values()) <= 2
    assert len({ex.id for ex in mix}) == 10
    assert any("undershoot" in r.getMessage() for r in caplog.records)


def test_largest_remainder_sums_exactly():
    third = 1 / 3
    alloc = _largest_remainder({"a": third, "b": third, "c": third}, 10)
    assert sum(alloc.values()) == 10
    assert sorted(alloc.values()) == [3, 3, 4]
    assert _largest_remainder({"a": 0.7, "b": 0.3}, 7) == {"a": 5, "b": 2}


def test_bucket_rows_match_target_when_sources_are_even():
    cfg = MixConfig(total=10, lang_mix={"en": 1.0}, min_label_mentions=0)
    real = []
    for src in ("fewnerd", "conll2003", "kaznerd"):
        real += [mk("en", "latn", src, ("PERSON",), synthetic=False) for _ in range(10)]
    mix = build_mix(real, [], cfg, set())
    assert len(mix) == 10
    assert sum(build_mix.stats["en"]["per_source"].values()) == 10


def test_upsample_cap_counts_duplicates_across_labels():
    cfg = MixConfig(total=10, lang_mix={"en": 1.0}, min_label_mentions=1000, max_upsample=2.0)
    real = [mk("en", "latn", "fewnerd", ("PERSON", "ORG"), synthetic=False) for _ in range(10)]
    mix = build_mix(real, [], cfg, set())
    person_pool = sum(1 for ex in mix if any(sp.label == "PERSON" for sp in ex.spans))
    org_pool = sum(1 for ex in mix if any(sp.label == "ORG" for sp in ex.spans))
    assert person_pool <= 20
    assert org_pool <= 20
    assert person_pool == 20
    assert org_pool == 20


def test_cap_breach_warns_in_bucket_with_synthetic_rows(caplog):
    cfg = MixConfig(total=1000, lang_mix={"en": 1.0}, synthetic_cap=0.4, min_label_mentions=0, source_cap=0.6)
    real = [mk("en", "latn", "fewnerd", ("PERSON",), synthetic=False) for _ in range(10)]
    real += [mk("en", "latn", "conll2003", ("PERSON",), synthetic=False) for _ in range(590)]
    synthetic = [mk("en", "latn", "synthetic", ("PERSON",)) for _ in range(400)]
    with caplog.at_level(logging.WARNING, logger="qshield.data.sampling"):
        mix = build_mix(real, synthetic, cfg, set())
    assert len(mix) == 1000
    st = build_mix.stats["en"]
    assert st["real"] == 600 and st["synthetic"] == 400
    # real conll share is 590/600 = 98%, while its share of the whole bucket would be only 59%
    assert any("breached" in r.getMessage() for r in caplog.records)
