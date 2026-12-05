"""Content-addressed cache for LLM replies, so a rebuild never pays Bedrock twice.

The key is ``sha256(json.dumps([model_id, system, user]))``. Each entry is one UTF-8 JSON file at
``<cache_dir>/<key[:2]>/<key>.json``. Writes go to a temp file in the same directory and then
``os.replace``, so a reader never sees a partial entry. Temp files end in ``.tmp`` and are never read.
An empty or whitespace-only reply is never written, and an entry holding one is treated as a miss.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from qshield.data.llm_gen import LLMClient


def cache_key(model_id: str, system: str, user: str) -> str:
    return hashlib.sha256(json.dumps([model_id, system, user]).encode("utf-8")).hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class CachingClient:
    """``LLMClient`` that serves replies from ``cache_dir`` and calls ``inner`` only on a miss.

    On a miss in ``cache_dir``, an entry found in ``seed_dir`` (for example a cache downloaded as a job
    input) is copied into ``cache_dir`` and served without calling ``inner``. Safe to call from threads.
    """

    def __init__(
        self,
        inner: LLMClient,
        cache_dir: Path,
        model_id: str,
        seed_dir: Path | None = None,
    ) -> None:
        self._inner = inner
        self._cache_dir = Path(cache_dir)
        self._model_id = model_id
        self._seed_dir = Path(seed_dir) if seed_dir is not None else None
        self._lock = threading.Lock()
        self._keys: set[str] = set()
        self.hits = 0
        self.misses = 0

    def _path(self, root: Path, key: str) -> Path:
        return root / key[:2] / f"{key}.json"

    def _read_valid(self, path: Path, system: str, user: str) -> str | None:
        """Return the stored response, or None if the file is absent, unreadable, malformed or for another request."""
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        response = data.get("response")
        if not isinstance(response, str) or not response.strip():
            return None
        if data.get("model_id") != self._model_id or data.get("system") != system or data.get("user") != user:
            return None
        return response

    def complete(self, system: str, user: str) -> str:
        key = cache_key(self._model_id, system, user)
        with self._lock:
            self._keys.add(key)
        target = self._path(self._cache_dir, key)
        # A corrupt or mismatched entry is a miss: it is refetched and overwritten below.
        cached = self._read_valid(target, system, user)
        if cached is None and self._seed_dir is not None:
            cached = self._read_valid(self._path(self._seed_dir, key), system, user)
            if cached is not None:
                # Write from validated fields, never raw seed bytes, so no corruption is persisted.
                entry = {"system": system, "user": user, "model_id": self._model_id, "response": cached}
                _write_atomic(target, json.dumps(entry, ensure_ascii=False))
        if cached is not None:
            with self._lock:
                self.hits += 1
            return cached
        with self._lock:
            self.misses += 1
        response = self._inner.complete(system, user)
        # An empty or whitespace-only reply is returned but never stored: it would be served forever.
        if response.strip():
            entry = {"system": system, "user": user, "model_id": self._model_id, "response": response}
            _write_atomic(target, json.dumps(entry, ensure_ascii=False))
        return response

    def stats(self) -> dict[str, Any]:
        with self._lock:
            keys = "\n".join(sorted(self._keys))
            return {
                "hits": self.hits,
                "misses": self.misses,
                "keys_sha256": hashlib.sha256(keys.encode("utf-8")).hexdigest(),
            }
