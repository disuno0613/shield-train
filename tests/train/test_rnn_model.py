"""Recurrent taggers: padding must not change the emissions of a word, and the shapes must hold for short words."""

from __future__ import annotations

import pytest
import torch

from qshield.labels import BIO_TAGS
from qshield.train.rnn.model import Arch, RnnTagger
from qshield.train.rnn.vocab import build_vocab

CASES = [("bilstm", "cnn"), ("bigru", "lstm"), ("idcnn", "cnn")]
SENTS = [["Иван", "Петров", "работает", "в", "Газпром"], ["a"], ["bb", "extraordinarilylongword"]]


@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_padding_does_not_change_emissions(encoder, char_encoder):
    torch.manual_seed(0)
    v = build_vocab(SENTS, min_freq=1)
    model = RnnTagger(Arch(encoder, char_encoder), len(v.words) + 2, len(v.chars) + 2, len(BIO_TAGS)).eval()

    def run(batch):
        return model(*(torch.from_numpy(a) for a in v.encode(batch)))

    together = run(SENTS)
    for i, sent in enumerate(SENTS):
        torch.testing.assert_close(together[i, : len(sent)], run([sent])[0], atol=1e-5, rtol=0)


@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_emissions_have_batch_length_and_tag_shape(encoder, char_encoder):
    v = build_vocab(SENTS, min_freq=1)
    model = RnnTagger(Arch(encoder, char_encoder), len(v.words) + 2, len(v.chars) + 2, len(BIO_TAGS)).eval()
    word_ids, char_ids, lengths = (torch.from_numpy(a) for a in v.encode(SENTS))
    emissions = model(word_ids, char_ids, lengths)
    assert emissions.shape == (len(SENTS), max(len(s) for s in SENTS), len(BIO_TAGS))


@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_single_character_words_are_accepted(encoder, char_encoder):
    v = build_vocab([["a", "b"]], min_freq=1)
    model = RnnTagger(Arch(encoder, char_encoder), len(v.words) + 2, len(v.chars) + 2, len(BIO_TAGS)).eval()
    word_ids, char_ids, lengths = (torch.from_numpy(a) for a in v.encode([["a", "b"]]))
    assert char_ids.shape[2] == 1
    assert model(word_ids, char_ids, lengths).shape == (1, 2, len(BIO_TAGS))


@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_onnx_export_matches_torch_on_new_shapes(encoder, char_encoder, tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    v = build_vocab(SENTS, min_freq=1)
    model = RnnTagger(Arch(encoder, char_encoder), len(v.words) + 2, len(v.chars) + 2, len(BIO_TAGS)).eval()
    traced = [torch.from_numpy(a) for a in v.encode(SENTS)]
    path = tmp_path / "tagger.onnx"
    torch.onnx.export(
        model,
        tuple(traced),
        str(path),
        input_names=["word_ids", "char_ids", "lengths"],
        output_names=["emissions"],
        dynamic_axes={
            "word_ids": {0: "batch", 1: "seq"},
            "char_ids": {0: "batch", 1: "seq", 2: "chars"},
            "lengths": {0: "batch"},
            "emissions": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))

    # A batch with other batch, sentence and character sizes than the traced one.
    other = [["x", "yy", "zzz", "w"], ["Иван"], ["qq"] * 5, ["a", "bb", "ccc", "dddd", "eeeee", "f"]]
    feeds = {name: arr for name, arr in zip(("word_ids", "char_ids", "lengths"), v.encode(other))}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (onnx_out,) = session.run(None, feeds)
    torch_out = model(*(torch.from_numpy(a) for a in v.encode(other))).detach().numpy()
    assert onnx_out.shape == torch_out.shape
    for b, sent in enumerate(other):
        n = len(sent)
        assert abs(onnx_out[b, :n] - torch_out[b, :n]).max() <= 1e-5


@pytest.mark.parametrize("encoder,char_encoder", CASES)
def test_zero_width_chars_are_accepted(encoder, char_encoder):
    torch.manual_seed(0)
    model = RnnTagger(Arch(encoder, char_encoder), 10, 10, len(BIO_TAGS)).eval()
    word_ids = torch.tensor([[2, 3, 0], [4, 0, 0]])
    char_ids = torch.zeros(2, 3, 0, dtype=torch.long)
    lengths = torch.tensor([2, 1])
    assert model(word_ids, char_ids, lengths).shape == (2, 3, len(BIO_TAGS))


def test_unknown_encoder_is_rejected():
    with pytest.raises(ValueError):
        Arch("transformer", "cnn")


def test_unknown_char_encoder_is_rejected():
    with pytest.raises(ValueError):
        Arch("bilstm", "gru")


def test_idcnn_activations_stay_bounded_when_conv_weights_grow():
    """Without normalisation the shared block compounds over 12 conv applications and diverged in training."""
    torch.manual_seed(0)
    v = build_vocab(SENTS, min_freq=1)
    model = RnnTagger(Arch("idcnn", "cnn"), len(v.words) + 2, len(v.chars) + 2, len(BIO_TAGS)).eval()
    with torch.no_grad():
        for conv in model.convs:
            conv.weight *= 10
    seen = []
    model.classifier.register_forward_hook(lambda module, args, out: seen.append(float(args[0].abs().max())))
    with torch.no_grad():
        model(*(torch.from_numpy(a) for a in v.encode(SENTS)))
    assert seen[0] < 100
