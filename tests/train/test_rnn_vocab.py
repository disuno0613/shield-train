"""Word and character vocabularies and batch encoding for the rnn taggers."""

from __future__ import annotations

import numpy as np
import pytest

from qshield.train.rnn.vocab import PAD, UNK, Vocab, build_vocab


def test_words_are_lowercased_and_rare_words_are_unk():
    v = build_vocab([["Астана", "астана", "once"]])
    word_ids, _, _ = v.encode([["АСТАНА", "once", "🙂"]])
    assert word_ids[0, 0] > UNK and word_ids[0, 1] == UNK and word_ids[0, 2] == UNK


def test_chars_keep_case_and_unseen_chars_are_unk():
    v = build_vocab([["Aa"]])
    _, char_ids, _ = v.encode([["Aa🙂"]])
    assert len({int(char_ids[0, 0, 0]), int(char_ids[0, 0, 1])}) == 2
    assert char_ids[0, 0, 2] == UNK


def test_long_word_is_truncated_and_padding_is_zero():
    v = build_vocab([["x" * 50]], max_chars=30)
    word_ids, char_ids, lengths = v.encode([["x" * 50, "x"], ["x"]])
    assert char_ids.shape == (2, 2, 30) and lengths.tolist() == [2, 1]
    assert word_ids[1, 1] == PAD and not char_ids[1, 1].any()


def test_save_load_round_trip(tmp_path):
    v = build_vocab([["Қала", "қала"]])
    v.save(tmp_path / "vocab.json")
    assert Vocab.load(tmp_path / "vocab.json") == v


def test_ids_start_at_two_and_follow_count_then_string():
    v = build_vocab([["b", "a", "b", "a", "c", "c"]], min_freq=2)
    assert v.words == {"a": 2, "b": 3, "c": 4}
    assert min(v.chars.values()) == 2


def test_max_words_keeps_most_frequent_words():
    v = build_vocab([["a", "a", "a", "b", "b", "c", "c"]], min_freq=2, max_words=1)
    assert v.words == {"a": 2}


def test_encode_returns_int64_arrays_with_padding():
    v = build_vocab([["one", "two"], ["one"]], min_freq=1)
    word_ids, char_ids, lengths = v.encode([["one", "two"], ["two"]])
    assert word_ids.dtype == np.int64 and char_ids.dtype == np.int64 and lengths.dtype == np.int64
    assert word_ids.shape == (2, 2)
    assert char_ids.shape == (2, 2, 3)
    assert lengths.tolist() == [2, 1]
    assert word_ids[1, 1] == PAD


def test_encode_rejects_empty_sentence():
    v = build_vocab([["a"]], min_freq=1)
    with pytest.raises(ValueError):
        v.encode([["a"], []])


def test_vocab_is_frozen():
    v = build_vocab([["a"]], min_freq=1)
    with pytest.raises(Exception):
        v.max_chars = 5  # type: ignore[misc]
