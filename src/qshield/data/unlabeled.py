"""Unlabelled corpus for the character LM and fastText: Wikipedia sentences, plus a kk_informal copy of kk text.

Sentences whose ``text_hash`` is in ``exclude_hashes`` (every dev and test text) are dropped, both as
originals and as transliterated copies. The Wikipedia shards are read from local parquet files. The
download is isolated in ``wikipedia_files`` so tests can inject local files instead.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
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


def source_version(dataset_dir: str | Path) -> str:
    """The version of a built dataset directory: the ``version`` in its ``stats.json``, else the directory name."""
    dataset_dir = Path(dataset_dir)
    stats_path = dataset_dir / "stats.json"
    if stats_path.is_file():
        version = json.loads(stats_path.read_text(encoding="utf-8")).get("version")
        if isinstance(version, str) and version:
            return version
    return dataset_dir.name


def write_unlabeled_stats(unlabeled_path: str | Path, version: str, source_dataset: str, excluded_texts: int) -> Path:
    """Write ``stats.json`` beside ``unlabeled_path`` in the manifest format ``qshield.aws.storage`` reads.

    The manifest lists the corpus file with its ``sha256`` and ``size``; ``stats.json`` itself is not listed.
    Returns the path of the written ``stats.json``.
    """
    unlabeled_path = Path(unlabeled_path)
    content = unlabeled_path.read_bytes()
    by_lang: Counter[str] = Counter()
    rows = 0
    for line in content.decode("utf-8").splitlines():
        if line.strip():
            rows += 1
            by_lang[str(json.loads(line).get("lang", "unknown"))] += 1
    stats = {
        "version": version,
        "source_dataset": source_dataset,
        "excluded_texts": excluded_texts,
        "unlabeled": {"rows": rows, "by_lang": dict(sorted(by_lang.items()))},
        "files": {
            unlabeled_path.name: {
                "rows": rows,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size": len(content),
            }
        },
    }
    stats_path = unlabeled_path.parent / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats_path
