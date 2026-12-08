from pathlib import Path

from qshield.train.config import load_experiment
from qshield.train.families import rnn
from qshield.train.rnn.model import Arch

ROOT = Path(__file__).resolve().parents[2] / "configs" / "experiments"
NAMES = ["bilstm-cnn-crf", "bigru-lstm-crf", "idcnn-crf"]


def test_round1_rnn_configs_load_and_build_an_arch():
    for name in NAMES:
        cfg = load_experiment(ROOT / "round1" / f"{name}.yaml")
        assert cfg.name == name
        assert cfg.family == "rnn"
        assert cfg.head == "crf"
        model_name, arch = rnn._arch(cfg.model)
        assert model_name == name
        assert isinstance(arch, Arch)


def test_round1_rnn_arch_overrides():
    bilstm = load_experiment(ROOT / "round1" / "bilstm-cnn-crf.yaml")
    bigru = load_experiment(ROOT / "round1" / "bigru-lstm-crf.yaml")
    idcnn = load_experiment(ROOT / "round1" / "idcnn-crf.yaml")
    assert rnn._arch(bilstm.model)[1].encoder == "bilstm"
    assert rnn._arch(bilstm.model)[1].char_encoder == "cnn"
    assert rnn._arch(bigru.model)[1].encoder == "bigru"
    assert rnn._arch(bigru.model)[1].char_encoder == "lstm"
    assert rnn._arch(bigru.model)[1].hidden == 200
    assert rnn._arch(idcnn.model)[1].encoder == "idcnn"
    assert rnn._arch(idcnn.model)[1].char_encoder == "cnn"
