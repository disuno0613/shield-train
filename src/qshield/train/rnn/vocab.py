"""Word and character vocabularies for the rnn taggers.

Ids 0 and 1 are reserved for ``PAD`` and ``UNK``, so the dicts in ``Vocab`` start at 2. Words are looked up
lowercased; characters keep their case, because case is the main PERSON/ORG signal. ``build_vocab`` assigns ids
by descending count, then by the string, so the same input always gives the same vocabulary.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAD = 0
UNK = 1
FIRST_ID = 2


@dataclass(frozen=True)
class Vocab:
    """Word and character ids. Embedding tables need ``len(words) + 2`` and ``len(chars) + 2`` rows."""

    words: dict[str, int] = field(default_factory=dict)
    chars: dict[str, int] = field(default_factory=dict)
    max_chars: int = 30

    def encode(self, batch: Sequence[Sequence[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``word_ids [B,T]``, ``char_ids [B,T,C]`` and ``lengths [B]``, all int64.

        Padding is ``PAD``. ``C`` is the longest truncated word in the batch. Every sentence must be non-empty.
        """
        if any(len(sentence) == 0 for sentence in batch):
            raise ValueError("every sentence must contain at least one token")
        batch_size = len(batch)
        max_len = max((len(s) for s in batch), default=0)
        width = max((min(len(w), self.max_chars) for s in batch for w in s), default=1)

        word_ids = np.full((batch_size, max_len), PAD, dtype=np.int64)
        char_ids = np.full((batch_size, max_len, width), PAD, dtype=np.int64)
        lengths = np.zeros(batch_size, dtype=np.int64)
        for b, sentence in enumerate(batch):
            lengths[b] = len(sentence)
            for t, word in enumerate(sentence):
                word_ids[b, t] = self.words.get(word.lower(), UNK)
                for c, char in enumerate(word[: self.max_chars]):
                    char_ids[b, t, c] = self.chars.get(char, UNK)
        return word_ids, char_ids, lengths

    def save(self, path: Path) -> None:
        """Write the vocabulary as UTF-8 JSON."""
        payload = {"words": self.words, "chars": self.chars, "max_chars": self.max_chars}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Vocab:
        """Read a vocabulary written by ``save``."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            words={str(k): int(v) for k, v in payload["words"].items()},
            chars={str(k): int(v) for k, v in payload["chars"].items()},
            max_chars=int(payload["max_chars"]),
        )


def _ranked(counts: Counter[str], limit: int | None = None) -> dict[str, int]:
    """Number the items by descending count, then by the string, starting at ``FIRST_ID``."""
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None:
        ordered = ordered[:limit]
    return {item: FIRST_ID + i for i, (item, _) in enumerate(ordered)}


def build_vocab(
    sentences: Sequence[Sequence[str]],
    *,
    min_freq: int = 2,
    max_words: int = 100_000,
    max_chars: int = 30,
) -> Vocab:
    """Count words (lowercased) and characters (case kept) and keep the frequent ones.

    A word must occur at least ``min_freq`` times and only the ``max_words`` most frequent are kept. Characters
    are counted only inside the first ``max_chars`` of each word, the part that ``encode`` looks at.
    """
    word_counts: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    for sentence in sentences:
        for word in sentence:
            word_counts[word.lower()] += 1
            char_counts.update(word[:max_chars])

    frequent = Counter({w: n for w, n in word_counts.items() if n >= min_freq})
    return Vocab(
        words=_ranked(frequent, limit=max_words),
        chars=_ranked(char_counts),
        max_chars=max_chars,
    )
