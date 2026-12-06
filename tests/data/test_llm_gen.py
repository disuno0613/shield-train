import dataclasses
import inspect
import json
import random
import re
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from qshield.data.llm_gen import (
    FATAL_ERROR_CODES,
    RETRY_ERROR_CODES,
    BedrockClient,
    PromptSpec,
    build_request,
    generate,
    make_specs,
    recover_spans,
)
from qshield.data.synth.values import ValueFactory, ValuePools
from qshield.labels import ALL_LABELS

RES = Path(__file__).resolve().parents[2] / "resources"


class Fake:
    def __init__(self, out):
        self.out = out
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.out


def test_recover_all_occurrences_and_specials():
    text = "Позвоните +7 (701) 123-45-67, повторяю: +7 (701) 123-45-67"
    spans = recover_spans(text, [("NUM_ID", "+7 (701) 123-45-67")])
    assert len(spans) == 2 and all(text[s.start:s.end] == "+7 (701) 123-45-67" for s in spans)


def test_altered_value_dropped():
    assert recover_spans("Мой ИИН 990621412497", [("NUM_ID","99 06 21 412 497")]) is None


def test_generate_skips_bad_json():
    spec = PromptSpec("ru","chat","hr",[("PERSON","Айгерим Сапарова")])
    good = list(generate(Fake('{"text": "Напиши письмо для Айгерим Сапарова"}'), [spec], random.Random(0)))
    bad = list(generate(Fake("not json"), [spec], random.Random(0)))
    assert len(good) == 1 and good[0].source == "llm" and bad == []


def test_overlap_longer_value_wins():
    text = "Айгерим Сапарова и Айгерим"
    spans = recover_spans(text, [("PERSON", "Айгерим"), ("PERSON", "Айгерим Сапарова")])
    assert [text[s.start:s.end] for s in spans] == ["Айгерим Сапарова", "Айгерим"]
    assert spans[1].start == text.rindex("Айгерим")


def test_unlabelled_value_is_found_but_not_labelled():
    text = "Почта mail@x.kz, ИИН 990621412497"
    spans = recover_spans(text, [(None, "mail@x.kz"), ("NUM_ID", "990621412497")])
    assert [(text[s.start:s.end], s.label) for s in spans] == [("990621412497", "NUM_ID")]


def test_labelled_inside_unlabelled_returns_none():
    text = "Почта 990621412497@mail.kz, ИИН 990621412497"
    assert recover_spans(text, [(None, "990621412497@mail.kz"), ("NUM_ID", "990621412497")]) is None


def test_partial_overlap_between_labelled_values_returns_none():
    text = "Счёт KZ12 3456 7890 и 3456 7890"
    assert recover_spans(text, [("NUM_ID", "KZ12 3456"), ("NUM_ID", "3456 7890")]) is None


def test_iin_inside_iban_longer_value_wins():
    text = "Счёт KZ99990621412497 для 990621412497"
    spans = recover_spans(text, [("NUM_ID", "KZ99990621412497"), ("NUM_ID", "990621412497")])
    assert [(text[s.start:s.end], s.label) for s in spans] == [
        ("KZ99990621412497", "NUM_ID"), ("990621412497", "NUM_ID"),
    ]
    assert spans[1].start == text.rindex("990621412497")


def test_iin_inside_iban_sample_kept():
    text = "Счёт KZ99990621412497 для 990621412497"
    spec = PromptSpec("ru", "chat", "bank", [("NUM_ID", "KZ99990621412497"), ("NUM_ID", "990621412497")])
    examples = list(generate(Fake(f'{{"text": "{text}"}}'), [spec], random.Random(0)))
    assert len(examples) == 1 and generate.stats.kept == 1 and generate.stats.overlap == 0


def test_generate_counts_overlap_drops():
    spec = PromptSpec("ru", "chat", "bank", [(None, "990621412497@mail.kz"), ("NUM_ID", "990621412497")])
    fake = Fake('{"text": "Почта 990621412497@mail.kz, ИИН 990621412497"}')
    assert list(generate(fake, [spec], random.Random(0))) == []
    assert generate.stats.overlap == 1 and generate.stats.missing_values == 0


def test_missing_unlabelled_value_returns_none():
    assert recover_spans("Почта other@x.kz", [(None, "mail@x.kz")]) is None


def test_generate_counts_skips():
    misaligned = PromptSpec("ru", "chat", "hr", [("NUM_ID", "456")])
    missing = PromptSpec("ru", "chat", "hr", [("PERSON", "Айгерим")])
    bad = PromptSpec("ru", "chat", "hr", [("PERSON", "Айгерим")])
    fake = Fake('{"text": "Номер 123456789"}')
    assert list(generate(fake, [misaligned], random.Random(0))) == []
    assert generate.stats.misaligned == 1 and generate.stats.kept == 0
    fake.out = '{"text": "Без имени"}'
    assert list(generate(fake, [missing], random.Random(0))) == []
    assert generate.stats.missing_values == 1
    fake.out = "not json"
    assert list(generate(fake, [bad], random.Random(0))) == []
    assert generate.stats.bad_json == 1


def test_generate_strips_code_fences():
    spec = PromptSpec("en", "chat", "travel", [("PERSON", "Aigerim Saparova")])
    out = '```json\n{"text": "Book for Aigerim Saparova"}\n```'
    examples = list(generate(Fake(out), [spec], random.Random(0)))
    assert len(examples) == 1 and examples[0].spans[0].label == "PERSON"


def test_build_request_includes_every_value_verbatim():
    spec = PromptSpec("kk", "email", "bank", [("NUM_ID", "KZ12 3456 7890"), (None, "a.b@mail.ru")])
    system, user = build_request(spec)
    assert "KZ12 3456 7890" in user and "a.b@mail.ru" in user
    assert "email" in user and "bank" in user and '{"text"' in system + user


def test_bedrock_model_id_has_no_default():
    assert inspect.signature(BedrockClient).parameters["model_id"].default is inspect.Parameter.empty


class FakeRuntime:
    def __init__(self, failures, code="ThrottlingException"):
        self.failures = failures
        self.code = code
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.failures:
            raise ClientError({"Error": {"Code": self.code, "Message": "x"}}, "Converse")
        return {"output": {"message": {"content": [{"text": '{"text": "ok"}'}]}}}


def test_bedrock_backoff_on_throttling():
    runtime, sleeps = FakeRuntime(2), []
    # The upper bound of each jitter window: the backoff sequence is 1.0, 2.0.
    client = BedrockClient(model_id="test-model", region="eu-central-1", client=runtime, sleep=sleeps.append,
                           uniform=lambda lo, hi: hi)
    assert client.complete("sys", "usr") == '{"text": "ok"}'
    assert sleeps == [1.0, 2.0]
    assert runtime.calls[0]["modelId"] == "test-model"
    assert runtime.calls[0]["messages"][0]["content"][0]["text"] == "usr"


def test_bedrock_gives_up_after_max_retries():
    runtime, sleeps = FakeRuntime(10), []
    client = BedrockClient("m", "eu-central-1", client=runtime, sleep=sleeps.append, max_retries=3)
    with pytest.raises(ClientError):
        client.complete("sys", "usr")
    assert len(runtime.calls) == 4 and len(sleeps) == 3


def test_bedrock_other_errors_propagate_without_retry():
    runtime, sleeps = FakeRuntime(1, code="AccessDeniedException"), []
    client = BedrockClient("m", "eu-central-1", client=runtime, sleep=sleeps.append)
    with pytest.raises(ClientError):
        client.complete("sys", "usr")
    assert len(runtime.calls) == 1 and sleeps == []


@pytest.fixture(scope="module")
def factory_pools():
    return ValuePools.load(RES, "train")


def _specs(pools, seed, n=200):
    factory = ValueFactory(pools, random.Random(seed))
    return make_specs(factory, n, ["kk", "ru", "en", "mixed"], ["chat", "email"], ["hr", "bank"],
                      random.Random(seed + 1))


def test_make_specs_is_deterministic(factory_pools):
    assert _specs(factory_pools, 7) == _specs(factory_pools, 7)


def test_make_specs_negatives_have_no_labels_and_positives_have_one(factory_pools):
    specs = _specs(factory_pools, 3)
    assert any(s.hard_negative for s in specs) and any(not s.hard_negative for s in specs)
    for spec in specs:
        labels = {label for label, _ in spec.values}
        assert labels <= ALL_LABELS | {None}
        if spec.hard_negative:
            assert labels == {None}
        else:
            assert labels - {None}


def test_make_specs_contract_values_carry_keyword(factory_pools):
    keywords = ("договор", "келісімшарт", "contract")
    checked = 0
    for spec in _specs(factory_pools, 11, n=400):
        for label, value in spec.values:
            if label == "CONTRACT_ID":
                checked += 1
                assert value.lower().startswith(keywords), value
    assert checked > 0


def test_make_specs_rejects_empty_lists(factory_pools):
    factory = ValueFactory(factory_pools, random.Random(0))
    with pytest.raises(ValueError):
        make_specs(factory, 5, [], ["chat"], ["hr"], random.Random(0))


class ScrambledEcho:
    """Echoes the prompt's values after a per-prompt delay, so parallel replies arrive out of spec order."""

    def complete(self, system, user):
        time.sleep((len(user) % 5) * 0.002)
        values = json.loads(re.search(r"character for character: (\[.*\])", user).group(1))
        return json.dumps({"text": "Сообщение: " + " ; ".join(values)}, ensure_ascii=False)


def _parallel_specs(n):
    factory = ValueFactory(ValuePools.load(RES, "train"), random.Random(7))
    return make_specs(factory, n, ["kk", "ru", "en"], ["chat", "email"], ["bank"], random.Random(7))


def test_generate_parallel_equals_serial():
    specs = _parallel_specs(40)
    serial = list(generate(ScrambledEcho(), specs, random.Random(0)))
    serial_stats = dataclasses.asdict(generate.stats)
    parallel = list(generate(ScrambledEcho(), specs, random.Random(0), max_workers=8))
    assert serial and parallel == serial
    assert dataclasses.asdict(generate.stats) == serial_stats


def test_generate_parallel_stats_counted_in_order():
    specs = _parallel_specs(20)
    fake = Fake('{"text": "Без имени"}')
    assert list(generate(fake, specs, random.Random(0), max_workers=4)) == []
    assert generate.stats.missing_values == 20 and generate.stats.kept == 0


@pytest.mark.parametrize("code", sorted(RETRY_ERROR_CODES))
def test_bedrock_retries_transient_codes(code):
    runtime, sleeps = FakeRuntime(1, code), []
    client = BedrockClient(model_id="m", region="eu-central-1", client=runtime, sleep=sleeps.append,
                           uniform=lambda lo, hi: hi)
    assert client.complete("sys", "usr") == '{"text": "ok"}'
    assert len(runtime.calls) == 2 and sleeps == [1.0]


def test_bedrock_built_client_caps_botocore_retries(monkeypatch):
    captured = {}

    def fake_client(service, **kwargs):
        captured["service"] = service
        captured["config"] = kwargs["config"]
        return object()

    monkeypatch.setattr("qshield.data.llm_gen.boto3.client", fake_client)
    BedrockClient(model_id="m", region="eu-central-1", max_pool_connections=32)
    config = captured["config"]
    assert captured["service"] == "bedrock-runtime"
    assert config.retries == {"mode": "standard", "total_max_attempts": 2}
    assert config.max_pool_connections == 32


@pytest.mark.parametrize("code", sorted(FATAL_ERROR_CODES))
def test_bedrock_auth_errors_raise_immediately(code):
    runtime, sleeps = FakeRuntime(5, code), []
    client = BedrockClient(model_id="m", region="eu-central-1", client=runtime, sleep=sleeps.append)
    with pytest.raises(ClientError):
        client.complete("sys", "usr")
    assert len(runtime.calls) == 1 and sleeps == []


def test_bedrock_full_jitter_bounds():
    windows, sleeps = [], []

    def record(lo, hi):
        windows.append((lo, hi))
        return lo

    runtime = FakeRuntime(3)
    client = BedrockClient(model_id="m", region="eu-central-1", client=runtime, sleep=sleeps.append,
                           base_delay=0.5, uniform=record)
    client.complete("sys", "usr")
    assert windows == [(0.0, 0.5), (0.0, 1.0), (0.0, 2.0)]
    assert sleeps == [0.0, 0.0, 0.0]


class FlakyEcho(ScrambledEcho):
    """Fails the call whose prompt carries ``bad_value``, like a single Bedrock error."""

    def __init__(self, bad_value):
        self.bad_value = bad_value

    def complete(self, system, user):
        if self.bad_value in user:
            raise RuntimeError("boom")
        return super().complete(system, user)


def test_generate_parallel_survives_one_error_and_matches_serial():
    specs = _parallel_specs(40)
    bad = specs[3].values[0][1]
    serial = list(generate(FlakyEcho(bad), specs, random.Random(0)))
    serial_stats = dataclasses.asdict(generate.stats)
    parallel = list(generate(FlakyEcho(bad), specs, random.Random(0), max_workers=8))
    assert parallel == serial
    assert dataclasses.asdict(generate.stats) == serial_stats
    assert generate.stats.llm_errors == 1


def test_generate_error_rate_above_threshold_raises():
    specs = _parallel_specs(60)
    with pytest.raises(RuntimeError, match="error rate"):
        list(generate(_Raising(), specs, random.Random(0)))


class _Raising:
    def complete(self, system, user):
        raise RuntimeError("down")


def test_generate_auth_error_reraises_at_once():
    class Denied:
        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "x"}}, "Converse")

    client = Denied()
    with pytest.raises(ClientError):
        list(generate(client, _parallel_specs(5), random.Random(0)))
    assert client.calls == 1


def test_generate_all_calls_failed_raises_below_min_calls():
    # Three calls are far below min_calls_for_rate, but a run where every call failed must not return silently.
    with pytest.raises(RuntimeError, match="all 3 LLM calls failed"):
        list(generate(_Raising(), _parallel_specs(3), random.Random(0)))


def test_generate_partial_failures_below_min_calls_do_not_raise():
    specs = _parallel_specs(10)
    bad = specs[2].values[0][1]
    kept = list(generate(FlakyEcho(bad), specs, random.Random(0)))
    assert kept and generate.stats.llm_errors == 1


class _CodedFailures(ScrambledEcho):
    """Raises the given exception for the prompt that carries each value, echoes the rest."""

    def __init__(self, failures):
        self.failures = failures

    def complete(self, system, user):
        for value, exc in self.failures.items():
            if value in user:
                raise exc
        return super().complete(system, user)


def test_generate_counts_error_codes():
    specs = _parallel_specs(40)
    failures = {
        specs[3].values[0][1]: ClientError({"Error": {"Code": "ValidationException", "Message": "x"}}, "Converse"),
        specs[5].values[0][1]: ClientError({"Error": {"Code": "ValidationException", "Message": "x"}}, "Converse"),
        specs[7].values[0][1]: RuntimeError("socket reset"),
    }
    list(generate(_CodedFailures(failures), specs, random.Random(0)))
    assert generate.stats.llm_errors == 3
    assert generate.stats.llm_error_codes == {"ValidationException": 2, "RuntimeError": 1}


def test_error_abort_message_names_codes_and_samples():
    specs = _parallel_specs(10)
    with pytest.raises(RuntimeError) as excinfo:
        list(generate(_Boom(), specs, random.Random(0), min_calls_for_rate=5))
    message = str(excinfo.value)
    assert "RuntimeError" in message and "boom" in message
    assert 'errors: {"RuntimeError": 5}' in message


class _Boom:
    def complete(self, system, user):
        raise RuntimeError("boom")


def test_error_samples_hold_one_entry_per_code():
    specs = _parallel_specs(40)
    failures = {
        specs[3].values[0][1]: ClientError({"Error": {"Code": "ValidationException", "Message": "bad input"}}, "Converse"),
        specs[5].values[0][1]: ClientError({"Error": {"Code": "ValidationException", "Message": "other input"}}, "Converse"),
        specs[7].values[0][1]: RuntimeError("socket reset"),
    }
    list(generate(_CodedFailures(failures), specs, random.Random(0)))
    samples = generate.stats.llm_error_samples
    assert set(samples) == {"ValidationException", "RuntimeError"}
    assert samples["ValidationException"].endswith("bad input") and "other input" not in samples["ValidationException"]
    assert samples["RuntimeError"] == "socket reset"


def test_llm_error_codes_reach_stats_json(tmp_path):
    import dataclasses

    from qshield.data.build import build_dataset, load_build_config

    class EchoEverySeventh(ScrambledEcho):
        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            if self.calls % 7 == 0:
                raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "x"}}, "Converse")
            return super().complete(system, user)

    cfg = load_build_config(Path("configs/dataset/smoke.yaml"), out_root=tmp_path, version="codes")
    cfg.llm = dataclasses.replace(cfg.llm, enabled=True, n_train=14, n_test=0, concurrency=1)
    out = build_dataset(cfg, llm_client=EchoEverySeventh())
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["llm"]["train"]["llm_error_codes"] == {"ThrottlingException": 2}
    assert stats["llm"]["train"]["llm_errors"] == 2


def _reply(text, *, stop="end_turn", reasoning=None, inp=10, out=20):
    """A Converse response shaped like a reasoning model's: an optional reasoningContent block, then text."""
    content = []
    if reasoning is not None:
        content.append({"reasoningContent": {"reasoningText": {"text": reasoning, "signature": "sig"}}})
    content.append({"text": text})
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": {"inputTokens": inp, "outputTokens": out, "totalTokens": inp + out},
    }


class ScriptedRuntime:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def test_bedrock_joins_only_text_blocks_and_skips_reasoning():
    runtime = ScriptedRuntime([_reply('{"text": "ok"}', reasoning="first I will consider the values")])
    client = BedrockClient("m", "eu-central-1", client=runtime, sleep=lambda s: None)
    assert client.complete("sys", "usr") == '{"text": "ok"}'


def test_bedrock_request_sends_max_tokens_and_never_temperature():
    runtime = ScriptedRuntime([_reply("x")])
    client = BedrockClient("m", "eu-central-1", client=runtime, sleep=lambda s: None, max_tokens=4096)
    client.complete("sys", "usr")
    assert runtime.calls[0]["inferenceConfig"] == {"maxTokens": 4096}


def test_bedrock_default_max_tokens_is_4096():
    assert inspect.signature(BedrockClient).parameters["max_tokens"].default == 4096


def test_bedrock_counts_truncated_replies_and_tokens():
    runtime = ScriptedRuntime([
        _reply('{"text": "cut', stop="max_tokens", inp=100, out=4096),
        _reply('{"text": "whole"}', inp=50, out=30),
    ])
    client = BedrockClient("m", "eu-central-1", client=runtime, sleep=lambda s: None)
    # A truncated reply comes back blank, so the cache never stores it and the parse step drops it as bad JSON.
    assert client.complete("sys", "usr") == ""
    assert client.complete("sys", "usr") == '{"text": "whole"}'
    assert client.counters() == {"llm_truncated": 1, "llm_input_tokens": 150, "llm_output_tokens": 4126}


def test_bedrock_client_builds_pool_and_timeouts_from_argument(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)  # an empty value is read as a profile name
    client = BedrockClient("m", "eu-central-1", max_pool_connections=32)
    config = client._client.meta.config
    assert config.max_pool_connections == 32
    assert config.read_timeout == 300
    assert config.connect_timeout == 10
