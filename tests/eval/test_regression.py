"""Regression set: the cases file loads, rules-only cases pass, and failures name the case."""

from __future__ import annotations

from pathlib import Path

from qshield.labels import BIO_TAGS
from qshield.eval.regression import Case, load_cases, run_regression
from qshield.text.tokenize import pretokenize

CASES_PATH = Path(__file__).resolve().parents[2] / "resources" / "regression" / "cases.yaml"


class _FakePredictor:
    """Tags every token listed in ``tags_by_token`` and leaves the rest as O."""

    def __init__(self, tags_by_token: dict[str, str]) -> None:
        self._tags = tags_by_token

    def predict(self, batch: list[list[str]]) -> list[list[str]]:
        out = []
        for tokens in batch:
            out.append([self._tags.get(tok, "O") for tok in tokens])
        assert all(tag in BIO_TAGS for row in out for tag in row)
        return out


def test_cases_file_loads():
    cases = load_cases(CASES_PATH)
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    assert any(c.rules_only for c in cases)
    assert any(not c.rules_only for c in cases)


def test_rules_only_cases_pass():
    cases = [c for c in load_cases(CASES_PATH) if c.rules_only]
    assert run_regression(None, cases) == []


def test_regression_reports_forbidden():
    case = Case(id="almaty_case", text="I live in Almaty", expect=[], forbid=["Almaty"], rules_only=False)
    predictor = _FakePredictor({"Almaty": "B-ADDRESS"})
    failures = run_regression(predictor, [case])
    assert len(failures) == 1
    assert "almaty_case" in failures[0]


def test_regression_skips_model_cases_without_predictor():
    case = Case(id="needs_model", text="dias izdibayev", expect=[{"text": "dias izdibayev", "type": "PERSON"}],
                forbid=[], rules_only=False)
    assert run_regression(None, [case]) == []


def test_regression_empty_text_does_not_call_predictor():
    class _Boom:
        def predict(self, batch):
            raise AssertionError("predictor must not run on zero-token text")

    case = Case(id="blank", text="   ", expect=[], forbid=["x"], rules_only=False)
    assert run_regression(_Boom(), [case]) == []
    assert pretokenize(case.text) == []
