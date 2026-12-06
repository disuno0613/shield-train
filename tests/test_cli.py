import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qshield import cli
from qshield.cli import app
from tests.train.conftest import tiny_dataset  # noqa: F401

SMOKE = "configs/dataset/smoke.yaml"
runner = CliRunner()


def test_build_dataset_overrides(tmp_path):
    r = runner.invoke(
        app, ["build-dataset", SMOKE, "--out-root", str(tmp_path), "--version", "t1"]
    )
    assert r.exit_code == 0, r.output
    assert (tmp_path / "t1" / "stats.json").exists()
    assert r.output.strip() == f"wrote {tmp_path / 't1'}"


def test_build_dataset_llm_cache_options_reach_config(tmp_path, monkeypatch):
    captured = {}

    def fake_build(cfg, llm_client=None, **kwargs):
        captured["cfg"] = cfg
        return tmp_path

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    cache, seed = tmp_path / "cache", tmp_path / "seed"
    r = runner.invoke(
        app,
        [
            "build-dataset",
            SMOKE,
            "--llm-cache",
            str(cache),
            "--llm-cache-seed",
            str(seed),
        ],
    )
    assert r.exit_code == 0, r.output
    assert captured["cfg"].llm.cache_dir == str(cache)
    assert captured["cfg"].llm.seed_dir == seed


def test_build_dataset_llm_cache_defaults_to_none(tmp_path, monkeypatch):
    captured = {}

    def fake_build(cfg, llm_client=None, **kwargs):
        captured["cfg"] = cfg
        return tmp_path

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    r = runner.invoke(app, ["build-dataset", SMOKE])
    assert r.exit_code == 0, r.output
    assert captured["cfg"].llm.cache_dir is None
    assert captured["cfg"].llm.seed_dir is None


def test_build_unlabeled_honours_out_root_and_version(tmp_path, monkeypatch):
    # The dataset must exist first: build-unlabeled reads its dev and test files.
    built = runner.invoke(
        app, ["build-dataset", SMOKE, "--out-root", str(tmp_path), "--version", "t2"]
    )
    assert built.exit_code == 0, built.output

    captured = {}

    def fake_unlabeled(langs, out_path, chars_per_lang, exclude, rng):
        captured["out_path"] = out_path
        out_path.write_text("", encoding="utf-8")
        return out_path

    monkeypatch.setattr(cli, "build_unlabeled", fake_unlabeled)
    r = runner.invoke(
        app,
        ["build-unlabeled", SMOKE, "--out-root", str(tmp_path), "--version", "t2"],
    )
    assert r.exit_code == 0, r.output
    assert captured["out_path"] == Path(tmp_path) / "t2" / "unlabeled.jsonl"
    assert r.output.strip() == f"wrote {tmp_path / 't2' / 'unlabeled.jsonl'}"


def test_configured_managed_server_does_not_leak_into_cli_tests(tmp_path, monkeypatch):
    """A managed-server ARN in configs/aws.local.yaml must not reach build-dataset under test."""
    smoke = Path(SMOKE).resolve()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "aws.yaml").write_text("region: eu-central-1\n", encoding="utf-8")
    (tmp_path / "configs" / "aws.local.yaml").write_text(
        "mlflow_arn: arn:aws:sagemaker:eu-central-1:123456789012:mlflow-tracking-server/qshield-mlflow\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_build(cfg, llm_client=None, **kwargs):
        captured.update(kwargs)
        return tmp_path / "out"

    monkeypatch.setattr(cli, "build_dataset", fake_build)
    r = runner.invoke(app, ["build-dataset", str(smoke)])

    assert r.exit_code == 0, r.output
    assert captured["settings"] is None


def _held_out_example(text: str):
    from qshield.data.schema import Example

    return Example(
        id=f"dev-{len(text)}",
        text=text,
        tokens=text.split(),
        token_offsets=[(0, len(text))],
        tags=["O"],
        spans=[],
        lang="en",
        script="latn",
        source="fixture",
        is_synthetic=False,
        is_augmented=False,
        annotated_labels=frozenset(),
    )


def test_build_unlabeled_dataset_dir_writes_pullable_manifest(tmp_path, monkeypatch):
    from qshield.aws.storage import _manifest_files
    from qshield.data.schema import write_jsonl

    # A built dataset elsewhere (as on SageMaker, where it arrives as an input channel).
    dataset = tmp_path / "input" / "dataset"
    write_jsonl(dataset / "dev.jsonl", [_held_out_example("held out dev text")])
    write_jsonl(dataset / "test_kaznerd.jsonl", [_held_out_example("held out test text")])
    (dataset / "stats.json").write_text('{"version": "v1"}', encoding="utf-8")

    captured = {}

    def fake_unlabeled(langs, out_path, chars_per_lang, exclude, rng):
        captured["exclude"] = exclude
        out_path.write_text(
            '{"text": "a", "lang": "en"}\n{"text": "b", "lang": "kk"}\n', encoding="utf-8"
        )
        return out_path

    monkeypatch.setattr(cli, "build_unlabeled", fake_unlabeled)
    out_root = tmp_path / "output"
    r = runner.invoke(
        app,
        [
            "build-unlabeled",
            SMOKE,
            "--dataset-dir",
            str(dataset),
            "--out-root",
            str(out_root),
            "--version",
            "v1-unlabeled",
        ],
    )
    assert r.exit_code == 0, r.output

    # Eval texts come from the dataset dir, not from out_root.
    from qshield.data.schema import text_hash

    assert captured["exclude"] == {text_hash("held out dev text"), text_hash("held out test text")}

    out_dir = out_root / "v1-unlabeled"
    assert (out_dir / "unlabeled.jsonl").is_file()
    stats_path = out_dir / "stats.json"
    assert stats_path.is_file()
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["version"] == "v1-unlabeled"
    assert stats["source_dataset"] == "v1"
    assert stats["unlabeled"]["rows"] == 2
    assert stats["unlabeled"]["by_lang"] == {"en": 1, "kk": 1}

    # The manifest must be accepted by storage: sha256 and size per listed file.
    files = _manifest_files(stats_path)
    assert set(files) == {"unlabeled.jsonl"}
    assert files["unlabeled.jsonl"]["size"] == (out_dir / "unlabeled.jsonl").stat().st_size
    assert files["unlabeled.jsonl"]["sha256"] == hashlib.sha256((out_dir / "unlabeled.jsonl").read_bytes()).hexdigest()


@pytest.mark.parametrize("with_dev,with_test", [(False, True), (True, False)])
def test_build_unlabeled_refuses_incomplete_eval_files(tmp_path, monkeypatch, with_dev, with_test):
    from qshield.data.schema import write_jsonl

    dataset = tmp_path / "dataset"
    if with_dev:
        write_jsonl(dataset / "dev.jsonl", [_held_out_example("held out dev text")])
    if with_test:
        write_jsonl(dataset / "test_kaznerd.jsonl", [_held_out_example("held out test text")])

    called = []
    monkeypatch.setattr(cli, "build_unlabeled", lambda *a, **k: called.append(a))
    out_root = tmp_path / "output"
    r = runner.invoke(
        app,
        ["build-unlabeled", SMOKE, "--dataset-dir", str(dataset), "--out-root", str(out_root), "--version", "u1"],
    )

    assert r.exit_code == 1
    assert "dev.jsonl and at least one test_*.jsonl" in r.output
    assert called == []
    assert not (out_root / "u1" / "unlabeled.jsonl").exists()


def test_cli_train_smoke(tiny_dataset, tmp_path, monkeypatch):
    from qshield.train import registry

    monkeypatch.setitem(registry.FAMILIES, "fake", "tests.train.fake_family")
    config = tmp_path / "experiment.yaml"
    config.write_text(
        "name: fake-smoke\nfamily: fake\ndataset_version: tiny\nmodel: {name: fake}\ntrain: {}\n"
        "job: {instance_types: [ml.g6.xlarge]}\n",
        encoding="utf-8",
    )
    r = runner.invoke(
        app,
        ["train", str(config), "--data", str(tiny_dataset), "--out", str(tmp_path / "model"),
         "--checkpoints", str(tmp_path / "ckpt")],
    )
    assert r.exit_code == 0, r.output
    assert (tmp_path / "model" / "metrics.json").is_file()


def test_cli_eval_regression_exit_code(tiny_dataset, tmp_path, monkeypatch):
    from qshield.train import registry, runner as train_runner

    monkeypatch.setitem(registry.FAMILIES, "fake", "tests.train.fake_family")
    config = tmp_path / "experiment.yaml"
    config.write_text(
        "name: fake-smoke\nfamily: fake\ndataset_version: tiny\nmodel: {name: fake}\ntrain: {}\n"
        "job: {instance_types: [ml.g6.xlarge]}\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    train_runner.run_training(config, tiny_dataset, model_dir, tmp_path / "ckpt")
    cases = tmp_path / "cases.yaml"
    cases.write_text(
        "- id: email_ok\n  text: \"Write to ali@example.com today.\"\n"
        "  expect: [{text: \"ali@example.com\", type: EMAIL}]\n  rules_only: true\n"
        "- id: address_missing\n  text: \"Write to ali@example.com today.\"\n"
        "  expect: [{text: \"Almaty\", type: ADDRESS}]\n  rules_only: true\n",
        encoding="utf-8",
    )
    r = runner.invoke(app, ["eval", "regression", str(model_dir), "--cases", str(cases)])
    assert r.exit_code == 1, r.output
    assert "address_missing" in r.output
    assert "email_ok" not in r.output
