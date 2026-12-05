"""Command-line entry points: ``qshield build-dataset``, ``build-unlabeled`` and ``check-rules``."""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import typer

from qshield.data.build import build_dataset, load_build_config
from qshield.data.schema import read_jsonl, text_hash
from qshield.data.unlabeled import build_unlabeled
from qshield.rules.engine import apply_rules

app = typer.Typer(help="QShield multilingual PII NER data tooling.", no_args_is_help=True)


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


if __name__ == "__main__":
    app()
