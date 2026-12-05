import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from qshield.data.schema import text_hash
from qshield.data.unlabeled import build_unlabeled

KK_EXCLUDED = "Бұл мәтін тест жиынында бар және шығу керек."
KK_KEPT = "Алматы қаласы Қазақстанның ірі қаласы болып табылады."
EN_KEPT = "The river runs through the old town and into the sea."


def _write_parquet(path: Path, texts: list[str]) -> Path:
    table = pa.table({"id": [str(i) for i in range(len(texts))], "text": texts})
    pq.write_table(table, path)
    return path


def test_unlabeled_excludes_hashes_and_copies_kk_informal(tmp_path):
    kk_file = _write_parquet(tmp_path / "kk.parquet", [KK_EXCLUDED + " " + KK_KEPT])
    en_file = _write_parquet(tmp_path / "en.parquet", [EN_KEPT])
    files = {"kk": [kk_file], "en": [en_file]}

    out = build_unlabeled(
        langs=["kk", "en"],
        out_path=tmp_path / "unlabeled.jsonl",
        chars_per_lang=10_000,
        exclude_hashes={text_hash(KK_EXCLUDED)},
        rng=random.Random(0),
        files=lambda lang: files[lang],
    )

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    texts = [r["text"] for r in rows]
    # The excluded sentence is dropped from the original stream and its copy is never written.
    assert not any(text_hash(t) == text_hash(KK_EXCLUDED) for t in texts)
    assert any(r["text"] == EN_KEPT and r["lang"] == "en" for r in rows)
    # The kk sentence is kept, and a kk_informal (ASCII) copy of it is added.
    assert any(r["text"] == KK_KEPT and r["lang"] == "kk" for r in rows)
    copies = [r for r in rows if r["lang"] == "kk" and r["text"] != KK_KEPT]
    assert copies and all(r["text"].isascii() and r["script"] == "latn" for r in copies)
