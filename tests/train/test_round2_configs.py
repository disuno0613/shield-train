from pathlib import Path

from qshield.train.config import load_experiment

ROOT = Path(__file__).resolve().parents[2] / "configs" / "experiments"


def test_round2_is_round1_with_a_crf_head():
    found = {}
    for path in sorted((ROOT / "round2").glob("*.yaml")):
        cfg = load_experiment(path)
        base = load_experiment(ROOT / "round1" / f"{path.name.split('-')[0]}.yaml")
        assert (cfg.head, cfg.round, cfg.seed) == ("crf", 2, 13)
        assert (cfg.family, cfg.model, cfg.dataset_version, cfg.job) == (
            base.family, base.model, base.dataset_version, base.job)
        extra = dict(cfg.train)
        head_lr = extra.pop("head_lr", 1e-3)
        assert extra == base.train
        found[cfg.name] = float(head_lr)
    assert found == {
        "minilm-round2": 1e-3, "minilm-round2-lr1e2": 1e-2,
        "xlmr-round2": 1e-3, "xlmr-round2-lr1e2": 1e-2,
    }
