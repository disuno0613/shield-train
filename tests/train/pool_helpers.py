"""Module-level callables for tests that run in real worker processes (spawn and forkserver import this module by name)."""

from __future__ import annotations

import time


def hold(seconds: float) -> float:
    """Occupy a worker for ``seconds``, as a long CRF fit would."""
    time.sleep(seconds)
    return seconds
