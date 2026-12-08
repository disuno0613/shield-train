"""Partial-label losses and a linear-chain CRF, written in log space with no external CRF package.

Disallowed tags are set to ``NEG`` (a large finite negative number) rather than ``-inf``, so a fully disallowed step
gives a large finite loss and finite gradients instead of NaN. A token whose allowed set is empty therefore gives a
finite loss of about 1e4; callers should ensure every masked token has at least one allowed tag. The CRF itself is
generic over ``num_tags``; the BIO constraints are applied only in ``PartialCRF.decode`` (via
``qshield.train.decode``).

Masks must be right-padded and contiguous: ``True`` for the first ``length`` positions of each row and ``False`` after.
A row with no ``True`` is allowed and contributes 0 to the loss and decodes to ``[]``. ``nll`` and ``decode`` raise
``ValueError`` for any other mask. Compact first-subword positions into a right-padded tensor before calling the CRF.
"""

from __future__ import annotations

import functools

import torch
from torch import nn

from qshield.labels import BIO_TAGS, TAG2ID
from qshield.train.decode import viterbi_np

NEG = -1e4


def _check_right_padded(mask: torch.Tensor) -> None:
    """Raise ``ValueError`` unless ``mask`` is ``True`` for exactly the first ``mask.sum(1)`` positions of each row."""
    lengths = mask.sum(dim=1, keepdim=True)
    expected = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0) < lengths
    if not torch.equal(mask.bool(), expected):
        raise ValueError(
            "mask must be right-padded and contiguous; compact first-subword positions before calling the CRF"
        )


def allowed_mask(sets: list[frozenset[str]], length: int) -> torch.Tensor:
    """Bool tensor ``[length, len(BIO_TAGS)]``.

    Row ``t`` marks the tags in ``sets[t]``. Rows past ``len(sets)`` are all True.
    """
    if len(sets) > length:
        raise ValueError(f"{len(sets)} token sets do not fit in length {length}")
    num_tags = len(BIO_TAGS)
    mask = torch.ones(length, num_tags, dtype=torch.bool)
    if sets:
        mask[: len(sets)] = torch.stack([_tag_row(tags) for tags in sets])
    return mask


@functools.lru_cache(maxsize=None)
def _tag_row(tags: frozenset[str]) -> torch.Tensor:
    """One row of ``allowed_mask``. Cached: there are few distinct sets and millions of tokens. Do not modify it."""
    row = torch.zeros(len(BIO_TAGS), dtype=torch.bool)
    for tag in tags:
        if tag not in TAG2ID:
            raise ValueError(f"unknown tag {tag!r}")
        row[TAG2ID[tag]] = True
    return row


def partial_softmax_nll(logits: torch.Tensor, allowed: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over masked positions of ``-(logsumexp(logits[allowed]) - logsumexp(logits))``.

    ``logits`` is ``[B, T, K]``, ``allowed`` is a bool ``[B, T, K]``, ``mask`` is a bool ``[B, T]``.
    """
    constrained = logits.masked_fill(~allowed, NEG)
    per_token = torch.logsumexp(logits, dim=-1) - torch.logsumexp(constrained, dim=-1)
    per_token = torch.where(mask, per_token, torch.zeros_like(per_token))
    return per_token.sum() / mask.sum().clamp_min(1)


class PartialCRF(nn.Module):
    """Linear-chain CRF over ``num_tags`` tags with ``transitions [K, K]``, ``start [K]`` and ``end [K]``."""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))

    def _log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward algorithm: log-sum of path scores per batch row, ``[B]``. Rows with no valid tokens give 0."""
        batch, length, _ = emissions.shape
        if length == 0:
            return torch.zeros(batch, dtype=emissions.dtype, device=emissions.device)
        alpha = self.start + emissions[:, 0]  # [B, K]
        for t in range(1, length):
            scores = alpha.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1)  # [B, prev, cur]
            new_alpha = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), new_alpha, alpha)
        log_z = torch.logsumexp(alpha + self.end, dim=1)
        return torch.where(mask.any(dim=1), log_z, torch.zeros_like(log_z))

    def nll(self, emissions: torch.Tensor, allowed: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Batch mean of ``logZ(all paths) - logZ(paths through allowed tags)``.

        ``emissions`` is ``[B, T, K]``, ``allowed`` is a bool ``[B, T, K]``, ``mask`` is a bool ``[B, T]`` and must be
        right-padded and contiguous (see the module docstring); otherwise ``ValueError`` is raised.
        """
        _check_right_padded(mask)
        log_all = self._log_partition(emissions, mask)
        log_allowed = self._log_partition(emissions.masked_fill(~allowed, NEG), mask)
        return (log_all - log_allowed).mean()

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        """BIO-constrained Viterbi per row, over the first ``mask.sum()`` positions of each row.

        ``mask`` must be right-padded and contiguous (see the module docstring); otherwise ``ValueError`` is raised.
        Requires ``num_tags == len(BIO_TAGS)``; the BIO masks are defined over that tag set.
        """
        if self.num_tags != len(BIO_TAGS):
            raise ValueError(f"decode needs {len(BIO_TAGS)} BIO tags, the CRF has {self.num_tags}")
        _check_right_padded(mask)
        em = emissions.detach().cpu().double().numpy()
        lengths = mask.sum(dim=1).tolist()
        transitions = self.transitions.detach().cpu().double().numpy()
        start = self.start.detach().cpu().double().numpy()
        end = self.end.detach().cpu().double().numpy()
        return [
            viterbi_np(em[b, :int(length)], transitions, start, end)
            for b, length in enumerate(lengths)
        ]
