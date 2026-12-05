"""Unlabelled corpus for the character LM and fastText: Wikipedia sentences, plus a kk_informal copy of kk text.

Sentences whose ``text_hash`` is in ``exclude_hashes`` (every dev and test text) are dropped, both as
originals and as transliterated copies. The Wikipedia shards are read from local parquet files. The
download is isolated in ``wikipedia_files`` so tests can inject local files instead.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pyarrow.parquet as pq

from qshield.data.schema import text_hash
from qshield.data.translit import transliterate
from qshield.text.script import detect_script

WIKI_REPO = "wikimedia/wikipedia"
WIKI_REVISION = "refs/convert/parquet"
WIKI_DUMP = "20231101"

_PARAGRAPH_SPLIT = re.compile(r"\n+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_MIN_CHARS = 20
_MAX_CHARS = 1000


def wikipedia_files(lang: str) -> list[Path]:
    """Download the Hub parquet shards of ``wikimedia/wikipedia`` ``20231101.<lang>``."""
    from huggingface_hub import HfApi, hf_hub_download

    prefix = f"{WIKI_DUMP}.{lang}/"
    names = sorted(
        name
        for name in HfApi().list_repo_files(WIKI_REPO, repo_type="dataset", revision=WIKI_REVISION)
        if name.startswith(prefix) and name.endswith(".parquet")
    )
    if not names:
        raise FileNotFoundError(f"no parquet shards for {WIKI_DUMP}.{lang} in {WIKI_REPO}")
    return [
        Path(hf_hub_download(WIKI_REPO, name, repo_type="dataset", revision=WIKI_REVISION))
        for name in names
    ]


def _sentences(files: Iterable[Path]) -> Iterator[str]:
    """Yield whitespace-normalised sentences from the ``text`` column of each parquet file."""
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
            for article in batch.column("text").to_pylist():
                for paragraph in _PARAGRAPH_SPLIT.split(article or ""):
                    for sentence in _SENTENCE_BREAK.split(paragraph):
                        text = " ".join(sentence.split())
                        if _MIN_CHARS <= len(text) <= _MAX_CHARS:
                            yield text


def build_unlabeled(
    langs: list[str],
    out_path: str | Path,
    chars_per_lang: int,
    exclude_hashes: set[str],
    rng: random.Random,
    *,
    files: Callable[[str], Iterable[Path]] | None = None,
) -> Path:
    """Write one JSON object per line ``{"text", "lang", "script"}`` and return ``out_path``.

    Each language is filled up to ``chars_per_lang`` characters of original text. Every kk sentence also
    gets a kk_informal transliterated copy. ``files`` maps a language to its local parquet shards; it
    defaults to ``wikipedia_files``, which downloads from the Hub.
    """
    get_files = files if files is not None else wikipedia_files
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(f, text: str, lang: str) -> None:
        f.write(json.dumps({"text": text, "lang": lang, "script": detect_script(text)}, ensure_ascii=False) + "\n")

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for lang in langs:
            used = 0
            for sentence in _sentences(get_files(lang)):
                if used >= chars_per_lang:
                    break
                if text_hash(sentence) in exclude_hashes:
                    continue
                emit(f, sentence, lang)
                used += len(sentence)
                if lang == "kk":
                    copy, _ = transliterate(sentence, "kk_informal", rng)
                    if text_hash(copy) not in exclude_hashes:
                        emit(f, copy, "kk")
    return out_path
