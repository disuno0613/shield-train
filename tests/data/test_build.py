import inspect
import dataclasses
import json
import random
import re
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

import qshield.data.build as build_module
from qshield.cli import app
from qshield.data.build import TranslitConfig, build_dataset, load_build_config
from qshield.data.schema import read_jsonl, text_hash
from qshield.data.synth.templates import load_templates
from qshield.data.synth.values import ValueFactory, ValuePools
from qshield.labels import ALL_LABELS
from qshield.text.tokenize import make_example, pretokenize, spans_to_bio

SMOKE = "configs/dataset/smoke.yaml"


class FakeLLM:
    """Echoes the values the prompt asks for, so every value occurs verbatim in the reply."""

    def complete(self, system: str, user: str) -> str:
        values = json.loads(re.search(r"character for character: (\[.*\])", user).group(1))
        return json.dumps({"text": "Сообщение: " + " ; ".join(values)}, ensure_ascii=False)


def test_smoke_build(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    out = build_dataset(cfg, llm_client=FakeLLM())
    names = {p.name for p in out.iterdir()}
    assert {"train.jsonl", "dev.jsonl", "test_kk_latn.jsonl", "test_synthetic.jsonl", "stats.json", "README.md"} <= names
    train = list(read_jsonl(out / "train.jsonl"))
    test_h = {text_hash(e.text) for f in out.glob("test_*.jsonl") for e in read_jsonl(f)}
    assert not {text_hash(e.text) for e in train} & test_h  # no leakage
    assert all(e.tags == spans_to_bio(pretokenize(e.text), e.spans) for e in train)  # tags consistent
    assert any(e.script == "latn" and e.lang == "kk" for e in train)  # transliteration applied


def test_deterministic(tmp_path):
    a = build_dataset(load_build_config(SMOKE, out_root=tmp_path / "a"), llm_client=FakeLLM())
    b = build_dataset(load_build_config(SMOKE, out_root=tmp_path / "b"), llm_client=FakeLLM())
    assert (a / "train.jsonl").read_bytes() == (b / "train.jsonl").read_bytes()


def test_cli_check_rules():
    r = CliRunner().invoke(app, ["check-rules", "иин 990621412497"])
    assert "IIN" in r.output


def test_dev_and_test_do_not_overlap_train(tmp_path):
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path), llm_client=FakeLLM())
    train_h = {text_hash(e.text) for e in read_jsonl(out / "train.jsonl")}
    dev_h = {text_hash(e.text) for e in read_jsonl(out / "dev.jsonl")}
    assert dev_h and not dev_h & train_h


def test_stats_carry_mix_prefilter_and_git(tmp_path):
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path), llm_client=FakeLLM())
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert {"build_mix", "prefilter_drops", "config", "seed", "git_head", "files"} <= stats.keys()
    assert set(stats["prefilter_drops"]) == set(stats["config"]["sources"])
    assert stats["build_mix"] and all({"target", "actual", "per_source"} <= b.keys() for b in stats["build_mix"].values())
    assert all(len(v["sha256"]) == 64 for v in stats["files"].values())


def test_git_head_falls_back_to_unknown(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(build_module.subprocess, "run", no_git)
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path), llm_client=FakeLLM())
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["git_head"] == "unknown"


def test_load_build_config_overrides(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    assert cfg.out_root == tmp_path
    assert cfg.sources == ["collection3", "conll2003", "fewnerd", "kaznerd", "nerel"]
    assert cfg.mix.total == 400


def test_llm_enabled_writes_realistic_and_leaves_no_leak(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    cfg.llm = dataclasses.replace(cfg.llm, enabled=True, n_train=30, n_test=12)
    out = build_dataset(cfg, llm_client=FakeLLM())
    assert (out / "test_realistic.jsonl").exists()
    realistic = list(read_jsonl(out / "test_realistic.jsonl"))
    assert realistic and all(e.source == "llm" for e in realistic)
    train_h = {text_hash(e.text) for e in read_jsonl(out / "train.jsonl")}
    assert not train_h & {text_hash(e.text) for e in realistic}


def test_llm_test_and_train_styles_must_be_disjoint(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    cfg.llm = dataclasses.replace(cfg.llm, enabled=True, train_styles=["chat"], test_styles=["chat", "email"])
    with pytest.raises(ValueError, match="styles"):
        build_dataset(cfg, llm_client=FakeLLM())


def test_llm_topics_must_be_disjoint(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    cfg.llm = dataclasses.replace(cfg.llm, enabled=True, train_topics=["bank"], test_topics=["bank"])
    with pytest.raises(ValueError, match="topics"):
        build_dataset(cfg, llm_client=FakeLLM())


def test_llm_enabled_without_model_id_raises(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    cfg.llm = dataclasses.replace(cfg.llm, enabled=True, model_id=None)
    with pytest.raises(ValueError, match=re.escape("set llm.model_id to a Bedrock inference profile id")):
        build_dataset(cfg)


def test_train_rows_duplicating_eval_text_leave_no_copies(tmp_path):
    # Append the kaznerd test sentences to the kaznerd train file, so two train rows (ids
    # kaznerd-train-3 and kaznerd-train-4) carry dev/test text. Every translit and lowercase copy
    # of them must be absent from train (R39).
    raw = tmp_path / "raw"
    shutil.copytree(Path("tests/fixtures/raw"), raw)
    train_file = raw / "kaznerd" / "train.txt"
    train_file.write_text(
        train_file.read_text(encoding="utf-8") + (raw / "kaznerd" / "test.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    cfg = load_build_config(SMOKE, out_root=tmp_path / "out", raw_root=raw, dev_fraction=0.0)
    cfg.translit = TranslitConfig(kk_share=1.0, ru_share=0.0, entity_only_share=0.0, lowercase_share=1.0)
    out = build_dataset(cfg, llm_client=FakeLLM())

    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["train_eval_overlap_drops"] >= 2
    duplicated = ("kaznerd-train-3", "kaznerd-train-4")
    for ex in read_jsonl(out / "train.jsonl"):
        assert not any(ex.id == base or ex.id.startswith(base + "#") for base in duplicated), ex.id


def test_synthetic_render_gives_up_instead_of_looping(tmp_path, monkeypatch):
    # A render that never yields a labelled span must raise, not spin forever (R40).
    def no_spans(template, factory, rng):
        return make_example("plain text", [], id="x", lang="en", script="latn", source="synthetic",
                            is_synthetic=True, is_augmented=False, annotated_labels=ALL_LABELS)

    monkeypatch.setattr(build_module, "render", no_spans)
    rng = random.Random(0)
    pools = ValuePools.load(Path("resources"), "train")
    templates = load_templates(Path("resources/templates"), "en", "train")
    with pytest.raises(ValueError, match="could not reach 3 train mentions"):
        build_module._render_synthetic(templates, ValueFactory(pools, rng), rng, 3, 0, "train")


def _raw_copy(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    shutil.copytree(Path("tests/fixtures/raw"), raw)
    return raw


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def test_dev_and_test_texts_are_disjoint(tmp_path):
    # The fewnerd test rows are appended to fewnerd train, so the same texts can land in dev (hash split)
    # and in test_fewnerd. The builder must drop them from dev.
    raw = _raw_copy(tmp_path)
    _append(raw / "fewnerd" / "train.txt", "\n" + (raw / "fewnerd" / "test.txt").read_text(encoding="utf-8"))
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path / "out", raw_root=raw, dev_fraction=0.5),
                        llm_client=FakeLLM())
    dev_h = {text_hash(e.text) for e in read_jsonl(out / "dev.jsonl")}
    test_h = {text_hash(e.text) for f in out.glob("test_*.jsonl") for e in read_jsonl(f)}
    assert dev_h and not dev_h & test_h
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["dev_test_overlap_drops"] > 0


def test_ids_unique_within_every_output_file(tmp_path):
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path), llm_client=FakeLLM())
    for path in sorted(out.glob("*.jsonl")):
        ids = [e.id for e in read_jsonl(path)]
        assert len(ids) == len(set(ids)), path.name


def test_eval_dedup_keeps_first_id_per_text():
    def ex(id_: str, text: str):
        return make_example(text, [], id=id_, lang="en", script="latn", source="synthetic",
                            is_synthetic=True, is_augmented=False, annotated_labels=ALL_LABELS)

    rows = [ex("b", "Same text"), ex("a", "Same  TEXT"), ex("c", "Other")]
    kept, dropped = build_module._dedup_by_text(rows)
    assert [e.id for e in kept] == ["a", "c"]
    assert dropped == 1


def test_stats_count_dev_test_overlap_and_eval_dedup(tmp_path):
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path), llm_client=FakeLLM())
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert isinstance(stats["dev_test_overlap_drops"], int)
    assert isinstance(stats["eval_dedup_drops"], int)


def test_prefilter_does_not_drop_eval_rows(tmp_path):
    # R27: the unannotated-pattern prefilter runs on train only. A fewnerd test row with a dd.mm.yyyy date
    # (DATE is not annotated by fewnerd) must stay in test_fewnerd.
    raw = _raw_copy(tmp_path)
    _append(raw / "fewnerd" / "test.txt", "\nMeeting\tO\non\tO\n01.02.1985\tO\nwith\tO\nIvan\tB-person-artist\n")
    out = build_dataset(load_build_config(SMOKE, out_root=tmp_path / "out", raw_root=raw), llm_client=FakeLLM())
    texts = [e.text for e in read_jsonl(out / "test_fewnerd.jsonl")]
    assert any("01.02.1985" in t for t in texts)


class FakeConverseRuntime:
    """Bedrock-shaped runtime: echoes the requested values, truncates the first reply, reports usage."""

    def __init__(self):
        self.calls = 0

    def converse(self, **kwargs):
        self.calls += 1
        user = kwargs["messages"][0]["content"][0]["text"]
        values = json.loads(re.search(r"character for character: (\[.*\])", user).group(1))
        text = json.dumps({"text": "Сообщение: " + " ; ".join(values)}, ensure_ascii=False)
        stop = "end_turn"
        if self.calls == 1:
            text, stop = text[: len(text) // 2], "max_tokens"  # cut mid-JSON, so the parse drops it
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "stopReason": stop,
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        }


def test_llm_stats_report_truncation_and_token_usage(tmp_path):
    cfg = load_build_config(SMOKE, out_root=tmp_path)
    cfg.llm = dataclasses.replace(cfg.llm, enabled=True, n_train=6, n_test=0, concurrency=1)
    runtime = FakeConverseRuntime()
    client = build_module.BedrockClient("m", "eu-central-1", client=runtime, sleep=lambda s: None)
    out = build_dataset(cfg, llm_client=client)
    train = json.loads((out / "stats.json").read_text(encoding="utf-8"))["llm"]["train"]
    assert runtime.calls == 6
    assert train["llm_truncated"] == 1
    assert train["bad_json"] == 1  # the truncated reply is dropped by the parse
    assert train["llm_input_tokens"] == 60
    assert train["llm_output_tokens"] == 30


def test_config_and_client_defaults_agree_on_max_tokens():
    from qshield.data.llm_gen import BedrockClient

    default = inspect.signature(BedrockClient).parameters["max_tokens"].default
    assert build_module.LLMConfig().max_tokens == default == 4096


def test_resolved_bedrock_client_gets_configured_model_region_and_max_tokens(monkeypatch):
    calls = []

    class Recorder:
        def __init__(self, model_id, region, **kwargs):
            calls.append({"model_id": model_id, "region": region, **kwargs})

    monkeypatch.setattr(build_module, "BedrockClient", Recorder)  # no real boto3 client in tests
    cfg = load_build_config(Path("configs/dataset/smoke-llm.yaml"))
    cfg.llm = dataclasses.replace(cfg.llm, max_tokens=777)
    build_module._resolve_llm_client(cfg, None)
    assert calls == [
        {"model_id": "global.amazon.ergo-1.0", "region": "eu-central-1", "max_tokens": 777, "max_pool_connections": 10}
    ]


def test_resolved_bedrock_client_pool_follows_concurrency(monkeypatch):
    calls = []

    class Recorder:
        def __init__(self, model_id, region, **kwargs):
            calls.append(kwargs["max_pool_connections"])

    monkeypatch.setattr(build_module, "BedrockClient", Recorder)
    cfg = load_build_config(Path("configs/dataset/smoke-llm.yaml"))
    cfg.llm = dataclasses.replace(cfg.llm, concurrency=32)
    build_module._resolve_llm_client(cfg, None)
    cfg.llm = dataclasses.replace(cfg.llm, concurrency=4)
    build_module._resolve_llm_client(cfg, None)
    assert calls == [32, 10]
