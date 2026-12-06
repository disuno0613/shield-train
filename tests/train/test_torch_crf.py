"""Partial-label softmax and CRF losses, checked against brute-force enumeration over all paths."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qshield.labels import BIO_TAGS, TAG2ID
from qshield.train.decode import bio_transition_mask, viterbi_np
from qshield.train.torch_crf import PartialCRF, allowed_mask, partial_softmax_nll

K = 5
T = 3
TOL = 1e-5


def _random_crf(num_tags: int, seed: int) -> PartialCRF:
    torch.manual_seed(seed)
    crf = PartialCRF(num_tags).double()
    with torch.no_grad():
        crf.transitions.copy_(torch.randn(num_tags, num_tags, dtype=torch.float64) * 0.5)
        crf.start.copy_(torch.randn(num_tags, dtype=torch.float64) * 0.5)
        crf.end.copy_(torch.randn(num_tags, dtype=torch.float64) * 0.5)
    return crf


def _path_score(em: torch.Tensor, path: tuple[int, ...], crf: PartialCRF) -> torch.Tensor:
    score = crf.start[path[0]] + em[0, path[0]]
    for t in range(1, len(path)):
        score = score + crf.transitions[path[t - 1], path[t]] + em[t, path[t]]
    return score + crf.end[path[-1]]


def _brute_logz(em: torch.Tensor, allowed: torch.Tensor | None, crf: PartialCRF) -> torch.Tensor:
    """logsumexp of path scores over all K^L paths, or only over paths whose every token is allowed."""
    length, num_tags = em.shape
    scores = []
    for path in itertools.product(range(num_tags), repeat=length):
        if allowed is not None and not all(bool(allowed[t, path[t]]) for t in range(length)):
            continue
        scores.append(_path_score(em, path, crf))
    return torch.logsumexp(torch.stack(scores), dim=0)


def _brute_nll(em: torch.Tensor, allowed: torch.Tensor, crf: PartialCRF) -> torch.Tensor:
    return _brute_logz(em, None, crf) - _brute_logz(em, allowed, crf)


def _batch_nll_bruteforce(emissions, allowed, lengths, crf) -> torch.Tensor:
    per_example = [
        _brute_nll(emissions[b, :length], allowed[b, :length], crf) for b, length in enumerate(lengths)
    ]
    return torch.stack(per_example).mean()


def _mask_from_lengths(lengths: list[int], max_len: int) -> torch.Tensor:
    return torch.tensor([[t < length for t in range(max_len)] for length in lengths], dtype=torch.bool)


def _one_hot_allowed(targets: torch.Tensor, num_tags: int) -> torch.Tensor:
    return F.one_hot(targets, num_tags).bool()


def _valid_bio(tags: list[str]) -> bool:
    """Independent check of the BIO rules: I-X may only follow B-X or I-X, and never open a sequence."""
    prev: str | None = None
    for tag in tags:
        if tag.startswith("I-"):
            if prev is None or prev == "O" or prev[2:] != tag[2:]:
                return False
        prev = tag
    return True


def test_crf_nll_full_allowed_is_zero_gap() -> None:
    crf = _random_crf(K, seed=0)
    torch.manual_seed(1)
    emissions = torch.randn(2, T, K, dtype=torch.float64)
    mask = _mask_from_lengths([3, 2], T)
    allowed = torch.ones(2, T, K, dtype=torch.bool)
    assert abs(crf.nll(emissions, allowed, mask).item()) < TOL


def test_crf_nll_one_hot_matches_bruteforce() -> None:
    crf = _random_crf(K, seed=2)
    torch.manual_seed(3)
    emissions = torch.randn(2, T, K, dtype=torch.float64)
    lengths = [3, 2]
    mask = _mask_from_lengths(lengths, T)
    gold = torch.tensor([[0, 3, 1], [4, 2, 0]])
    allowed = _one_hot_allowed(gold, K)

    got = crf.nll(emissions, allowed, mask).item()
    expected = _batch_nll_bruteforce(emissions, allowed, lengths, crf).item()
    assert abs(got - expected) < TOL


def test_crf_nll_partial_matches_bruteforce() -> None:
    crf = _random_crf(K, seed=4)
    torch.manual_seed(5)
    emissions = torch.randn(2, T, K, dtype=torch.float64)
    lengths = [3, 2]
    mask = _mask_from_lengths(lengths, T)
    allowed = torch.rand(2, T, K) < 0.5
    for b in range(2):  # every token keeps at least one allowed tag
        for t in range(lengths[b]):
            if not allowed[b, t].any():
                allowed[b, t, 0] = True

    got = crf.nll(emissions, allowed, mask).item()
    expected = _batch_nll_bruteforce(emissions, allowed, lengths, crf).item()
    assert abs(got - expected) < TOL
    assert got > 0


def test_crf_nll_fully_disallowed_step_is_finite() -> None:
    crf = _random_crf(K, seed=6)
    torch.manual_seed(7)
    emissions = torch.randn(1, T, K, dtype=torch.float64, requires_grad=True)
    allowed = torch.ones(1, T, K, dtype=torch.bool)
    allowed[0, 1] = False
    mask = _mask_from_lengths([3], T)

    loss = crf.nll(emissions, allowed, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(emissions.grad).all()


def test_crf_nll_ignores_padded_positions() -> None:
    crf = _random_crf(K, seed=8)
    torch.manual_seed(9)
    emissions = torch.randn(2, T, K, dtype=torch.float64)
    allowed = torch.rand(2, T, K) < 0.6
    allowed[:, :, 0] = True
    mask = _mask_from_lengths([3, 1], T)
    before = crf.nll(emissions, allowed, mask).item()

    altered = emissions.clone()
    altered[1, 1:] = torch.randn(T - 1, K, dtype=torch.float64) * 100.0
    after = crf.nll(altered, allowed, mask).item()
    assert abs(before - after) < TOL


def test_softmax_partial() -> None:
    torch.manual_seed(10)
    logits = torch.randn(2, T, K)
    targets = torch.tensor([[0, 4, 2], [1, 3, 0]])
    allowed = _one_hot_allowed(targets, K)
    mask = _mask_from_lengths([3, 2], T)

    got = partial_softmax_nll(logits, allowed, mask).item()
    expected = F.cross_entropy(logits[mask], targets[mask]).item()
    assert abs(got - expected) < TOL


def test_softmax_partial_mixed_matches_definition() -> None:
    torch.manual_seed(11)
    logits = torch.randn(1, T, K, dtype=torch.float64)
    allowed = torch.tensor([[[True, True, False, False, False],
                             [False, False, True, False, False],
                             [True, False, True, True, False]]])
    mask = _mask_from_lengths([3], T)

    got = partial_softmax_nll(logits, allowed, mask).item()
    per_token = [
        -(torch.logsumexp(logits[0, t][allowed[0, t]], 0) - torch.logsumexp(logits[0, t], 0)).item()
        for t in range(T)
    ]
    assert abs(got - sum(per_token) / T) < TOL


def test_allowed_mask_maps_tags_and_pads() -> None:
    sets = [frozenset({"O"}), frozenset({"B-PERSON", "I-PERSON"})]
    mask = allowed_mask(sets, 4)

    assert mask.shape == (4, len(BIO_TAGS))
    assert mask.dtype == torch.bool
    assert mask[0].nonzero().flatten().tolist() == [TAG2ID["O"]]
    assert mask[1].nonzero().flatten().tolist() == sorted([TAG2ID["B-PERSON"], TAG2ID["I-PERSON"]])
    assert mask[2].all() and mask[3].all()


def test_decode_valid_bio() -> None:
    num_tags = len(BIO_TAGS)
    crf = _random_crf(num_tags, seed=12)
    rng = random.Random(13)
    torch.manual_seed(14)
    for _ in range(200):
        lengths = [rng.randint(0, 4), rng.randint(0, 4), rng.randint(1, 4)]
        max_len = max(lengths)
        emissions = torch.randn(len(lengths), max_len, num_tags, dtype=torch.float64)
        mask = _mask_from_lengths(lengths, max_len)

        paths = crf.decode(emissions, mask)
        assert len(paths) == len(lengths)
        transitions = crf.transitions.detach().numpy()
        start = crf.start.detach().numpy()
        end = crf.end.detach().numpy()
        for b, length in enumerate(lengths):
            path = paths[b]
            assert len(path) == length
            assert _valid_bio([BIO_TAGS[i] for i in path])
            expected = viterbi_np(emissions[b, :length].numpy(), transitions, start, end)
            assert path == expected


def test_viterbi_finds_best_valid_path() -> None:
    num_tags = len(BIO_TAGS)
    crf = _random_crf(num_tags, seed=15)
    rng = np.random.default_rng(16)
    transitions = crf.transitions.detach().numpy()
    start = crf.start.detach().numpy()
    end = crf.end.detach().numpy()

    for _ in range(5):
        em = rng.normal(size=(T, num_tags))
        path = viterbi_np(em, transitions, start, end)
        assert _valid_bio([BIO_TAGS[i] for i in path])

        def score(p: tuple[int, ...]) -> float:
            s = start[p[0]] + em[0, p[0]]
            for t in range(1, len(p)):
                s += transitions[p[t - 1], p[t]] + em[t, p[t]]
            return s + end[p[-1]]

        best = max(
            score(p)
            for p in itertools.product(range(num_tags), repeat=T)
            if _valid_bio([BIO_TAGS[i] for i in p])
        )
        assert abs(score(tuple(path)) - best) < TOL


def test_bio_transition_mask_marks_invalid_moves() -> None:
    mask = bio_transition_mask()
    idx = TAG2ID
    assert mask.shape == (len(BIO_TAGS), len(BIO_TAGS))
    assert np.isneginf(mask[idx["O"], idx["I-PERSON"]])
    assert np.isneginf(mask[idx["B-PERSON"], idx["I-ORG"]])
    assert np.isneginf(mask[idx["I-PERSON"], idx["I-ORG"]])
    assert mask[idx["B-PERSON"], idx["I-PERSON"]] == 0.0
    assert mask[idx["I-PERSON"], idx["I-PERSON"]] == 0.0
    assert mask[idx["O"], idx["B-ORG"]] == 0.0


def test_decode_rejects_wrong_tag_count() -> None:
    crf = PartialCRF(K)
    with pytest.raises(ValueError):
        crf.decode(torch.zeros(1, 2, K), torch.ones(1, 2, dtype=torch.bool))


def _bad_masks() -> list[torch.Tensor]:
    first_false = torch.tensor([[False, True, True]])
    gap = torch.tensor([[True, False, True]])
    left_padded = torch.tensor([[False, False, True]])
    return [first_false, gap, left_padded]


@pytest.mark.parametrize("mask", _bad_masks(), ids=["first_false", "gap", "left_padded"])
def test_nll_rejects_non_right_padded_mask(mask: torch.Tensor) -> None:
    crf = _random_crf(K, seed=17)
    emissions = torch.zeros(1, T, K, dtype=torch.float64)
    allowed = torch.ones(1, T, K, dtype=torch.bool)
    with pytest.raises(ValueError, match="right-padded"):
        crf.nll(emissions, allowed, mask)


@pytest.mark.parametrize("mask", _bad_masks(), ids=["first_false", "gap", "left_padded"])
def test_decode_rejects_non_right_padded_mask(mask: torch.Tensor) -> None:
    crf = PartialCRF(len(BIO_TAGS)).double()
    emissions = torch.zeros(1, T, len(BIO_TAGS), dtype=torch.float64)
    with pytest.raises(ValueError, match="right-padded"):
        crf.decode(emissions, mask)


def test_all_false_row_is_accepted() -> None:
    crf = _random_crf(K, seed=18)
    emissions = torch.randn(2, T, K, dtype=torch.float64)
    allowed = torch.ones(2, T, K, dtype=torch.bool)
    mask = _mask_from_lengths([0, 2], T)
    loss = crf.nll(emissions, allowed, mask)
    assert torch.isfinite(loss)
    assert abs(loss.item()) < TOL  # the all-False row contributes 0 and the other row has full allowed sets

    crf_bio = PartialCRF(len(BIO_TAGS)).double()
    paths = crf_bio.decode(torch.zeros(2, T, len(BIO_TAGS), dtype=torch.float64), mask)
    assert paths[0] == []
    assert len(paths[1]) == 2
