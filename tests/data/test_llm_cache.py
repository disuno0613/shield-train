import hashlib
import json
import re

import pytest

import qshield.data.llm_cache as llm_cache
from qshield.data.build import build_dataset, load_build_config
from qshield.data.llm_cache import CachingClient

SMOKE = "configs/dataset/smoke.yaml"


def _key(model_id: str, system: str, user: str) -> str:
    return hashlib.sha256(json.dumps([model_id, system, user]).encode("utf-8")).hexdigest()


class CountingFake:
    def __init__(self, out):
        self.out = out
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return self.out


class RaisingFake:
    def complete(self, system, user):
        raise AssertionError("inner client must not be called")


class EchoFake:
    """Echoes the values the prompt asks for, so every value occurs verbatim in the reply."""

    def complete(self, system, user):
        values = json.loads(re.search(r"character for character: (\[.*\])", user).group(1))
        return json.dumps({"text": "Сообщение: " + " ; ".join(values)}, ensure_ascii=False)


def test_cache_hit_skips_inner(tmp_path):
    inner = CountingFake('{"text": "..."}')
    c = CachingClient(inner, tmp_path, "m")
    c.complete("s", "u")
    c.complete("s", "u")
    assert inner.calls == 1 and c.hits == 1 and c.misses == 1


def test_cache_key_includes_model_id(tmp_path):
    inner = CountingFake('{"text": "..."}')
    CachingClient(inner, tmp_path, "m1").complete("s", "u")
    CachingClient(inner, tmp_path, "m2").complete("s", "u")
    assert inner.calls == 2


def test_cache_file_layout_and_format(tmp_path):
    c = CachingClient(CountingFake('{"text": "Привет"}'), tmp_path, "m")
    c.complete("sys", "usr")
    key = _key("m", "sys", "usr")
    path = tmp_path / key[:2] / f"{key}.json"
    raw = path.read_bytes()
    assert "Привет".encode("utf-8") in raw  # ensure_ascii=False, UTF-8 on disk
    assert json.loads(raw.decode("utf-8")) == {
        "system": "sys", "user": "usr", "model_id": "m", "response": '{"text": "Привет"}',
    }


def test_partial_write_not_served(tmp_path):
    key = _key("m", "s", "u")
    (tmp_path / key[:2]).mkdir()
    (tmp_path / key[:2] / f"{key}.json.tmp").write_text("{truncated", encoding="utf-8")
    inner = CountingFake('{"text": "fresh"}')
    assert CachingClient(inner, tmp_path, "m").complete("s", "u") == '{"text": "fresh"}'
    assert inner.calls == 1


def test_failed_write_leaves_no_tmp_file(tmp_path, monkeypatch):
    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(llm_cache.os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        CachingClient(CountingFake("x"), tmp_path, "m").complete("s", "u")
    assert list(tmp_path.rglob("*.tmp")) == []
    assert list(tmp_path.rglob("*.json")) == []


def test_seed_dir_served_and_copied(tmp_path):
    seed, cache = tmp_path / "seed", tmp_path / "cache"
    CachingClient(CountingFake('{"text": "x"}'), seed, "m").complete("s", "u")
    inner = CountingFake('{"text": "y"}')
    c = CachingClient(inner, cache, "m", seed_dir=seed)
    assert c.complete("s", "u") == '{"text": "x"}'
    assert inner.calls == 0 and c.hits == 1
    key = _key("m", "s", "u")
    assert (cache / key[:2] / f"{key}.json").exists()


def test_stats_record_keys_sha256(tmp_path):
    c = CachingClient(CountingFake("x"), tmp_path, "m")
    c.complete("a", "1")
    c.complete("b", "2")
    c.complete("a", "1")
    keys = sorted({_key("m", "a", "1"), _key("m", "b", "2")})
    stats = c.stats()
    assert stats == {
        "hits": 1,
        "misses": 2,
        "keys_sha256": hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest(),
    }


def test_cached_rebuild_is_byte_identical(tmp_path):
    # Build 1 fills the cache through a fake client. Build 2 uses the same cache and a client that raises
    # on every call, so every prompt must be a cache hit. Both builds must write identical realistic and
    # train files (R42).
    cache_dir = tmp_path / "cache"

    def cfg_for(name):
        cfg = load_build_config(SMOKE, out_root=tmp_path / name)
        cfg.llm.enabled = True
        cfg.llm.model_id = "fake-model"
        cfg.llm.n_train = 30
        cfg.llm.n_test = 12
        cfg.llm.cache_dir = str(cache_dir)
        return cfg

    first = build_dataset(cfg_for("a"), llm_client=EchoFake())
    second = build_dataset(cfg_for("b"), llm_client=RaisingFake())
    for name in ("train.jsonl", "test_realistic.jsonl"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    stats = json.loads((second / "stats.json").read_text(encoding="utf-8"))
    assert stats["llm"]["cache"]["misses"] == 0 and stats["llm"]["cache"]["hits"] > 0
    assert all(not p.name.endswith(".tmp") for p in cache_dir.rglob("*"))


@pytest.mark.parametrize("bad", [
    "",
    "{not json",
    '["a list"]',
    '{"system": "s", "user": "u", "model_id": "m"}',
    '{"system": "s", "user": "u", "model_id": "m", "response": 5}',
    '{"system": "s", "user": "OTHER", "model_id": "m", "response": "stale"}',
])
def test_corrupt_cache_entry_refetched_and_overwritten(tmp_path, bad):
    key = _key("m", "s", "u")
    (tmp_path / key[:2]).mkdir()
    target = tmp_path / key[:2] / f"{key}.json"
    target.write_text(bad, encoding="utf-8")
    inner = CountingFake('{"text": "fresh"}')
    c = CachingClient(inner, tmp_path, "m")
    assert c.complete("s", "u") == '{"text": "fresh"}'
    assert inner.calls == 1 and c.misses == 1
    assert json.loads(target.read_text(encoding="utf-8"))["response"] == '{"text": "fresh"}'


def test_corrupt_seed_entry_ignored_and_not_persisted(tmp_path):
    seed, cache = tmp_path / "seed", tmp_path / "cache"
    key = _key("m", "s", "u")
    (seed / key[:2]).mkdir(parents=True)
    (seed / key[:2] / f"{key}.json").write_text("{truncated", encoding="utf-8")
    inner = CountingFake('{"text": "fresh"}')
    c = CachingClient(inner, cache, "m", seed_dir=seed)
    assert c.complete("s", "u") == '{"text": "fresh"}'
    assert inner.calls == 1
    stored = json.loads((cache / key[:2] / f"{key}.json").read_text(encoding="utf-8"))
    assert stored == {"system": "s", "user": "u", "model_id": "m", "response": '{"text": "fresh"}'}


def test_seed_entry_for_other_request_is_a_miss(tmp_path):
    seed, cache = tmp_path / "seed", tmp_path / "cache"
    key = _key("m", "s", "u")
    (seed / key[:2]).mkdir(parents=True)
    (seed / key[:2] / f"{key}.json").write_text(
        json.dumps({"system": "s", "user": "OTHER", "model_id": "m", "response": "stale"}), encoding="utf-8")
    inner = CountingFake('{"text": "fresh"}')
    assert CachingClient(inner, cache, "m", seed_dir=seed).complete("s", "u") == '{"text": "fresh"}'
    assert inner.calls == 1


def test_empty_reply_is_returned_but_never_cached(tmp_path):
    inner = CountingFake("  \n")
    c = CachingClient(inner, tmp_path, "m")
    assert c.complete("s", "u") == "  \n"
    assert c.complete("s", "u") == "  \n"
    assert inner.calls == 2
    assert not list(tmp_path.rglob("*.json"))


def test_empty_cached_entry_is_a_miss(tmp_path):
    key = _key("m", "s", "u")
    (tmp_path / key[:2]).mkdir()
    target = tmp_path / key[:2] / f"{key}.json"
    target.write_text(json.dumps({"system": "s", "user": "u", "model_id": "m", "response": ""}), encoding="utf-8")
    inner = CountingFake('{"text": "fresh"}')
    assert CachingClient(inner, tmp_path, "m").complete("s", "u") == '{"text": "fresh"}'
    assert inner.calls == 1
    assert json.loads(target.read_text(encoding="utf-8"))["response"] == '{"text": "fresh"}'


def test_truncated_bedrock_reply_is_not_cached(tmp_path):
    from qshield.data.llm_gen import BedrockClient

    def reply(text, stop):
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "stopReason": stop,
            "usage": {"inputTokens": 1, "outputTokens": 1},
        }

    class Runtime:
        def __init__(self, replies):
            self.replies = list(replies)
            self.calls = 0

        def converse(self, **kwargs):
            self.calls += 1
            return self.replies.pop(0)

    runtime = Runtime([reply('{"text": "cu', "max_tokens"), reply('{"text": "ok"}', "end_turn")])
    inner = BedrockClient("m", "eu-central-1", client=runtime, sleep=lambda s: None)
    client = CachingClient(inner, tmp_path / "cache", "m")

    # The cut-off reply is blank, so it is returned but never written to the cache.
    assert client.complete("sys", "usr") == ""
    assert not list((tmp_path / "cache").rglob("*.json"))
    # The next request for the same prompt calls Bedrock again instead of replaying the cut-off reply.
    assert client.complete("sys", "usr") == '{"text": "ok"}'
    assert runtime.calls == 2
    assert inner.counters()["llm_truncated"] == 1

