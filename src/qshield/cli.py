"""Command-line entry points: ``qshield build-dataset``, ``build-unlabeled``, ``check-rules``,
``fetch`` and ``aws sync-outputs``."""

from __future__ import annotations

import dataclasses
import os
import random
from pathlib import Path

import typer
from botocore.exceptions import BotoCoreError, ClientError

from qshield.aws.secrets import SecretError, get_hf_token
from qshield.aws.settings import DEFAULT_CONFIG, LOCAL_CONFIG_NAME, AwsSettings, SettingsError, sync_outputs
from qshield.data import fetch as fetch_data
from qshield.data.build import build_dataset, load_build_config
from qshield.data.schema import read_jsonl, text_hash
from qshield.data.unlabeled import build_unlabeled
from qshield.rules.engine import apply_rules

app = typer.Typer(help="QShield multilingual PII NER data tooling.", no_args_is_help=True)
aws_app = typer.Typer(help="AWS MLOps helpers.", no_args_is_help=True)
app.add_typer(aws_app, name="aws")


@app.command("build-dataset")
def build_dataset_cmd(
    config: Path,
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip the LLM step and omit test_realistic."),
) -> None:
    """Build the labelled dataset described by CONFIG."""
    cfg = load_build_config(config)
    if no_llm:
        cfg.llm = dataclasses.replace(cfg.llm, enabled=False)
    out = build_dataset(cfg)
    typer.echo(f"wrote {out}")


@app.command("build-unlabeled")
def build_unlabeled_cmd(config: Path) -> None:
    """Write the unlabeled corpus next to a built dataset, excluding every dev and test text."""
    cfg = load_build_config(config)
    dataset_dir = cfg.out_root / cfg.version
    eval_files = [dataset_dir / "dev.jsonl", *sorted(dataset_dir.glob("test_*.jsonl"))]
    exclude = {text_hash(ex.text) for path in eval_files for ex in read_jsonl(path)}
    out = build_unlabeled(
        cfg.unlabeled.langs,
        dataset_dir / "unlabeled.jsonl",
        cfg.unlabeled.chars_per_lang,
        exclude,
        random.Random(cfg.seed),
    )
    typer.echo(f"wrote {out}")


@app.command("check-rules")
def check_rules(text: str) -> None:
    """Print the rule-engine entities for TEXT (no model spans), for manual inspection."""
    for ent in apply_rules(text, []):
        typer.echo(f"{ent.type}\t{ent.start}\t{ent.end}\t{ent.text}")


@app.command("fetch")
def fetch_cmd(
    sources: list[str] = typer.Argument(..., help="Sources to fetch; see fetch.SOURCES."),
    raw_root: Path = typer.Option(Path("data/raw"), "--raw-root", help="Where the loader layout is written."),
) -> None:
    """Download SOURCE... and normalise them into RAW_ROOT."""
    _load_dotenv(Path(".env"))
    unknown = [s for s in sources if s not in fetch_data.SOURCES]
    if unknown:
        typer.echo(f"error: unknown source(s) {', '.join(unknown)}; choose from {', '.join(fetch_data.SOURCES)}", err=True)
        raise typer.Exit(2)

    settings: AwsSettings | None = None
    for source in sources:
        token = None
        if fetch_data.SOURCES[source].gated:
            try:
                if settings is None:
                    settings = AwsSettings.load(require_outputs=False)
                token = get_hf_token(settings)
            except (SettingsError, SecretError) as exc:
                typer.echo(f"error: {exc}", err=True)
                raise typer.Exit(1) from None
        try:
            out = fetch_data.fetch(source, raw_root, token)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from None
        typer.echo(f"wrote {out}")


@aws_app.command("sync-outputs")
def sync_outputs_cmd(
    stack: str | None = typer.Option(None, "--stack", help="CloudFormation stack (default: configs/aws.yaml)."),
) -> None:
    """Write the outputs of the CloudFormation stack to configs/aws.local.yaml."""
    try:
        base = AwsSettings.load(require_outputs=False)
        local_path = DEFAULT_CONFIG.parent / LOCAL_CONFIG_NAME
        settings = sync_outputs(stack or base.stack_name, base.region, local_path, profile=base.profile)
    except (SettingsError, ClientError, BotoCoreError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"wrote {local_path} for stack {settings.stack_name}")


def _load_dotenv(path: Path) -> None:
    """Set KEY=VALUE pairs from ``path`` in ``os.environ`` where unset. Values are never printed.

    The file is read as UTF-8 with an optional BOM. Quoted values keep their content; unquoted
    values lose a trailing inline comment that starts at " #".
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        quote = value[:1]
        if quote in ("'", '"') and quote in value[1:]:
            value = value[1 : value.index(quote, 1)]
        else:
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key.strip(), value)


if __name__ == "__main__":
    app()
