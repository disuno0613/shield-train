"""Dataset mix builder: language buckets, source balance, synthetic cap and label upsampling."""

from __future__ import annotations

import dataclasses
import logging
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from qshield.data.schema import Example, text_hash

logger = logging.getLogger(__name__)

# Real-annotated labels that may be upsampled. Labels only present in synthetic data are never upsampled.
UPSAMPLE_LABELS: tuple[str, ...] = ("PERSON", "ORG", "DATE", "FINANCIAL_FIGURE")


@dataclass
class MixConfig:
    total: int
    lang_mix: dict[str, float]
    alpha: float = 0.5
    source_cap: float = 0.6
    min_label_mentions: int = 5000
    max_upsample: float = 5.0
    negative_share: float = 0.25
    synthetic_cap: float = 0.40
    seed: int = 0

    @classmethod
    def from_yaml(cls, path: str | Path) -> MixConfig:
        with Path(path).open(encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh) or {}
        return cls(**data)


class InfeasibleMixError(ValueError):
    """The mix would exceed the synthetic cap. ``shares`` maps bucket to its synthetic share of the mix."""

    def __init__(self, shares: dict[str, float], cap: float) -> None:
        self.shares = dict(shares)
        self.cap = cap
        listed = ", ".join(f"{b}={s:.3f}" for b, s in sorted(shares.items()))
        total = sum(shares.values())
        super().__init__(
            f"synthetic share {total:.3f} exceeds synthetic_cap {cap:.2f}; per-bucket synthetic shares: {listed}"
        )


def bucket_of(ex: Example) -> str:
    """Map an example to its ``lang_mix`` key."""
    if ex.lang == "mixed":
        return "mixed"
    if ex.lang == "kk":
        return "kk-cyrl" if ex.script == "cyrl" else "kk-latn"
    return ex.lang


def _source_weights(counts: dict[str, int], alpha: float, cap: float) -> dict[str, float]:
    """Temperature-scaled source weights n^alpha, normalised, with each weight capped at ``cap``.

    Capped sources keep ``cap``; the freed mass is shared by the uncapped sources in proportion to their
    scaled counts. If the cap cannot be satisfied for every source, the uncapped (proportional) weights are used.
    """
    raw = {s: n**alpha for s, n in counts.items()}
    z = sum(raw.values())
    base = {s: v / z for s, v in raw.items()}
    weights = dict(base)
    fixed: set[str] = set()
    while True:
        over = {s for s, w in weights.items() if s not in fixed and w > cap + 1e-12}
        if not over:
            return weights
        fixed |= over
        if len(fixed) == len(base):
            return base
        free_mass = 1.0 - cap * len(fixed)
        free_raw = sum(raw[s] for s in base if s not in fixed)
        weights = {s: cap if s in fixed else free_mass * raw[s] / free_raw for s in base}


def _largest_remainder(weights: dict[str, float], n: int) -> dict[str, int]:
    """Integer allocation of ``n`` proportional to ``weights`` whose values sum exactly to ``n``."""
    total = sum(weights.values())
    exact = {s: w / total * n for s, w in weights.items()}
    alloc = {s: math.floor(v) for s, v in exact.items()}
    remainder = n - sum(alloc.values())
    order = sorted(exact, key=lambda s: (-(exact[s] - alloc[s]), s))
    for s in order[:remainder]:
        alloc[s] += 1
    return alloc


def _draw_real(
    real_b: list[Example],
    n: int,
    cfg: MixConfig,
    rng: random.Random,
    new_id: Callable[[str], str],
) -> tuple[list[Example], Counter]:
    """Draw ``n`` real examples for one bucket (R32).

    1. Allocate per capped source weights with largest-remainder rounding, drawing without replacement.
    2. Redistribute any shortfall without replacement: sources under the cap first, then the rest.
    3. Only when every source is exhausted, draw with replacement; no example is used more than
       ceil(max_upsample) times. Reuse copies get ``#up<k>`` ids.
    Any remaining shortfall is left as an undershoot; the caller logs it.
    """
    by_source: dict[str, list[Example]] = defaultdict(list)
    for ex in real_b:
        by_source[ex.source].append(ex)
    sources = sorted(by_source)
    if n <= 0 or not sources:
        return [], Counter()

    weights = _source_weights({s: len(by_source[s]) for s in sources}, cfg.alpha, cfg.source_cap)
    alloc = _largest_remainder(weights, n)

    picks: dict[str, list[Example]] = {s: [] for s in sources}
    rest: dict[str, list[Example]] = {s: list(by_source[s]) for s in sources}

    def take(s: str, k: int) -> None:
        chosen = rng.sample(rest[s], k)
        chosen_ids = {id(ex) for ex in chosen}
        rest[s] = [ex for ex in rest[s] if id(ex) not in chosen_ids]
        picks[s].extend(chosen)

    for s in sources:
        take(s, min(alloc[s], len(rest[s])))

    def taken() -> int:
        return sum(len(v) for v in picks.values())

    cap_n = cfg.source_cap * n
    for under_cap in (True, False):
        while n - taken() > 0:
            cands = [s for s in sources if rest[s] and ((len(picks[s]) < cap_n) == under_cap)]
            if not cands:
                break
            share = max(1, (n - taken()) // len(cands))
            for s in cands:
                need = n - taken()
                if need <= 0:
                    break
                k = min(share, need, len(rest[s]))
                if k > 0:
                    take(s, k)

    out: list[Example] = [ex for s in sources for ex in picks[s]]
    shortfall = n - len(out)
    if shortfall > 0 and not any(rest[s] for s in sources):
        limit = math.ceil(cfg.max_upsample)
        uses = {id(ex): 1 for ex in out}
        avail = [ex for s in sources for ex in by_source[s]] if limit > 1 else []
        while shortfall > 0 and avail:
            i = rng.randrange(len(avail))
            ex = avail[i]
            uses[id(ex)] += 1
            out.append(dataclasses.replace(ex, id=new_id(ex.id)))
            if uses[id(ex)] >= limit:
                avail[i] = avail[-1]
                avail.pop()
            shortfall -= 1

    return out, Counter(ex.source for ex in out)


def _draw_synthetic(syn_b: list[Example], n: int, cfg: MixConfig, rng: random.Random) -> list[Example]:
    """Draw ``n`` synthetic examples: negative_share as zero-span negatives (half hard), the rest positives.

    Shortfalls are filled from the other pool: missing negatives with positives, missing positives with
    leftover negatives.
    """
    negatives = [ex for ex in syn_b if not ex.spans]
    hard = [ex for ex in negatives if ex.is_hard_negative]
    plain = [ex for ex in negatives if not ex.is_hard_negative]
    positives = [ex for ex in syn_b if ex.spans]

    neg_target = round(n * cfg.negative_share)
    hard_target = neg_target // 2
    plain_target = neg_target - hard_target
    chosen = rng.sample(hard, min(hard_target, len(hard)))
    chosen += rng.sample(plain, min(plain_target, len(plain)))
    chosen += rng.sample(positives, min(n - len(chosen), len(positives)))

    taken = {id(ex) for ex in chosen}
    short = n - len(chosen)
    if short > 0:
        leftover = [ex for ex in negatives if id(ex) not in taken]
        chosen += rng.sample(leftover, min(short, len(leftover)))
    return chosen


def _dup_id(base: str, used: set[str], serial: Counter) -> str:
    while True:
        serial[base] += 1
        candidate = f"{base}#up{serial[base]}"
        if candidate not in used:
            used.add(candidate)
            return candidate


def _upsample(
    mix: list[Example],
    cfg: MixConfig,
    rng: random.Random,
    new_id: Callable[[str], str],
) -> list[Example]:
    """Duplicate real examples for under-represented real-annotated labels.

    Mentions are counted over the whole mix. For each label, duplicates are added until the mention count
    reaches ``min_label_mentions`` or the pool of real examples containing the label reaches
    ``int(len(cands) * max_upsample)``. The pool includes duplicates added for earlier labels.
    """
    out = list(mix)
    originals = list(mix)
    counts: Counter = Counter(sp.label for ex in out for sp in ex.spans)
    for label in UPSAMPLE_LABELS:
        cands = [ex for ex in originals if not ex.is_synthetic and any(sp.label == label for sp in ex.spans)]
        if not cands:
            continue
        pool_cap = int(len(cands) * cfg.max_upsample)
        pool = sum(1 for ex in out if not ex.is_synthetic and any(sp.label == label for sp in ex.spans))
        while counts[label] < cfg.min_label_mentions and pool < pool_cap:
            src = rng.choice(cands)
            dup = dataclasses.replace(src, id=new_id(src.id))
            out.append(dup)
            counts.update(sp.label for sp in dup.spans)
            pool += 1  # every candidate contains the label, so the pool grows by one
    return out


def _check_bucket(bucket: str, st: dict[str, Any], cfg: MixConfig) -> None:
    if st["actual"] < st["target"]:
        logger.warning(
            "mix bucket %s undershoot: target %d, actual %d",
            bucket,
            st["target"],
            st["actual"],
        )
    real_sources = st["per_source"]
    # The cap applies to real rows only, so shares are taken over the real count, not the bucket total.
    if st["real"] and len(real_sources) > 1:
        shares = {s: c / st["real"] for s, c in real_sources.items()}
        if any(sh > cfg.source_cap + 1e-9 for sh in shares.values()):
            logger.warning(
                "mix bucket %s source cap %.2f breached; actual shares %s",
                bucket,
                cfg.source_cap,
                {s: round(sh, 4) for s, sh in sorted(shares.items())},
            )


def build_mix(
    real: list[Example],
    synthetic: list[Example],
    cfg: MixConfig,
    exclude_hashes: set[str],
) -> list[Example]:
    """Build the training mix. Deterministic for a given config seed and input order.

    Per-bucket stats of the last call are available as ``build_mix.stats``: bucket -> target, actual (before
    upsampling), per-source real counts, real and synthetic counts.
    """
    rng = random.Random(cfg.seed)

    seen: set[str] = set()
    real_pool: list[Example] = []
    syn_pool: list[Example] = []
    for pool, examples in ((real_pool, real), (syn_pool, synthetic)):
        for ex in examples:
            h = text_hash(ex.text)
            if h in exclude_hashes or h in seen:
                continue
            seen.add(h)
            pool.append(ex)

    used_ids = {ex.id for ex in real_pool + syn_pool}
    serial: Counter = Counter()

    def new_id(base: str) -> str:
        return _dup_id(base, used_ids, serial)

    real_by_b: dict[str, list[Example]] = defaultdict(list)
    syn_by_b: dict[str, list[Example]] = defaultdict(list)
    for ex in real_pool:
        real_by_b[bucket_of(ex)].append(ex)
    for ex in syn_pool:
        syn_by_b[bucket_of(ex)].append(ex)

    buckets = sorted(cfg.lang_mix)
    targets = {b: round(cfg.total * cfg.lang_mix[b]) for b in buckets}

    mix: list[Example] = []
    syn_count: dict[str, int] = {}
    stats: dict[str, dict[str, Any]] = {}
    for b in buckets:
        t = targets[b]
        syn_b = syn_by_b[b]
        real_b = real_by_b[b]
        if b == "mixed":
            n_syn = min(len(syn_b), t)
        else:
            n_syn = min(len(syn_b), round(t * cfg.synthetic_cap))
        n_real = t - n_syn
        if n_real > 0 and not real_b:
            n_syn = min(len(syn_b), t)
            n_real = 0
        real_rows, per_source = _draw_real(real_b, n_real, cfg, rng, new_id) if n_real > 0 else ([], Counter())
        chosen_syn = _draw_synthetic(syn_b, n_syn, cfg, rng)
        syn_count[b] = len(chosen_syn)
        rows = real_rows + chosen_syn
        mix.extend(rows)
        stats[b] = {
            "target": t,
            "actual": len(rows),
            "real": len(real_rows),
            "synthetic": len(chosen_syn),
            "per_source": dict(sorted(per_source.items())),
        }
        _check_bucket(b, stats[b], cfg)

    total = len(mix)
    if total and sum(syn_count.values()) / total > cfg.synthetic_cap + 0.01:
        shares = {b: c / total for b, c in syn_count.items() if c}
        raise InfeasibleMixError(shares, cfg.synthetic_cap)

    mix = _upsample(mix, cfg, rng, new_id)
    rng.shuffle(mix)
    build_mix.stats = stats
    return mix


build_mix.stats = {}  # type: ignore[attr-defined]
