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


def test_unknown_encoder_is_rejected():
    with pytest.raises(ValueError):
        Arch("transformer", "cnn")


def test_unknown_char_encoder_is_rejected():
    with pytest.raises(ValueError):
        Arch("bilstm", "gru")
