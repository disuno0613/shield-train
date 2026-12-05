from pathlib import Path

from typer.testing import CliRunner

from qshield import cli
from qshield.cli import app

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
