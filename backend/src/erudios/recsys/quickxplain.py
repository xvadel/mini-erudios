"""
erudios/recsys/quickxplain.py

Junker's QuickXPlain algorithm for finding one minimal conflict set (S2).

Reference:
    Ulrich Junker (2004). "QUICKXPLAIN: Preferred Explanations and Relaxations
    for Over-Constrained Problems". In Proceedings of AAAI-04, pages 167–172.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def quickxplain[T](
    constraints: list[T],
    is_consistent: Callable[[list[T]], bool],
) -> list[T]:
    """
    Find one minimal conflict set from an inconsistent list of constraints.

    Returns empty list if constraints are already consistent.
    A conflict set CS is minimal iff:
      1. is_consistent(CS) is False (inconsistent)
      2. For all c in CS: is_consistent(CS \\ {c}) is True (minimal)
    """
    if not constraints or is_consistent(constraints):
        return []

    def _qx(b: list[T], delta: list[T], c: list[T]) -> list[T]:
        if delta and not is_consistent(b):
            return []
        if len(c) == 1:
            return list(c)

        k = len(c) // 2
        c1 = c[:k]
        c2 = c[k:]

        cs2 = _qx(b + c1, c1, c2)
        cs1 = _qx(b + cs2, cs2, c1)
        return cs1 + cs2

    conflict = _qx([], [], list(constraints))

    # Guard: if divide-and-conquer returned an empty or non-inconsistent set,
    # fall back to greedy linear minimization to guarantee a minimal conflict.
    if not conflict or is_consistent(conflict):
        conflict = list(constraints)
        for item in list(constraints):
            without = [x for x in conflict if x != item]
            if not is_consistent(without):
                conflict = without

    # Ensure strictly minimal: removing any constraint must restore consistency
    for item in list(conflict):
        without = [x for x in conflict if x != item]
        if not is_consistent(without):
            conflict = without

    return conflict
