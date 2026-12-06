"""BIO transition constraints and Viterbi decoding, numpy only, shared by the torch and ONNX decoders.

Invalid BIO moves get ``-inf`` in the additive masks: ``O -> I-X``, ``B-X -> I-Y`` and ``I-X -> I-Y`` for Y != X, and
start ``-> I-*``.
"""

from __future__ import annotations

import numpy as np

from qshield.labels import BIO_TAGS


def _invalid_move(prev: str, cur: str) -> bool:
    if not cur.startswith("I-"):
        return False
    return prev == "O" or prev[2:] != cur[2:]


def bio_transition_mask() -> np.ndarray:
    """``[K, K]`` additive mask over ``BIO_TAGS``: 0 for a valid move ``prev -> cur``, ``-inf`` otherwise."""
    num_tags = len(BIO_TAGS)
    mask = np.zeros((num_tags, num_tags), dtype=np.float64)
    for i, prev in enumerate(BIO_TAGS):
        for j, cur in enumerate(BIO_TAGS):
            if _invalid_move(prev, cur):
                mask[i, j] = -np.inf
    return mask


def bio_start_mask() -> np.ndarray:
    """``[K]`` additive mask for the first tag: 0 for ``O`` and ``B-*``, ``-inf`` for ``I-*``."""
    return np.array([-np.inf if tag.startswith("I-") else 0.0 for tag in BIO_TAGS], dtype=np.float64)


def viterbi_np(emissions: np.ndarray, transitions: np.ndarray, start: np.ndarray, end: np.ndarray) -> list[int]:
    """Best BIO-valid tag path for one sequence.

    ``emissions`` is ``[T, K]``, ``transitions`` is ``[K, K]`` (``prev -> cur``), ``start`` and ``end`` are ``[K]``.
    The BIO masks are added here, so callers pass the raw CRF parameters. Ties resolve to the lowest tag index.
    """
    em = np.asarray(emissions, dtype=np.float64)
    length, num_tags = em.shape
    if length == 0:
        return []

    trans = np.asarray(transitions, dtype=np.float64) + bio_transition_mask()
    init = np.asarray(start, dtype=np.float64) + bio_start_mask()
    final = np.asarray(end, dtype=np.float64)

    alpha = init + em[0]
    back = np.zeros((length, num_tags), dtype=np.int64)
    columns = np.arange(num_tags)
    for t in range(1, length):
        cand = alpha[:, None] + trans  # [prev, cur]
        back[t] = np.argmax(cand, axis=0)
        alpha = cand[back[t], columns] + em[t]

    path = [int(np.argmax(alpha + final))]
    for t in range(length - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    return path[::-1]
