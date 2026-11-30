# SPDX-License-Identifier: Apache-2.0
"""Measure phase durations on one monotonic clock.

Example::

    init = duration_excluding_intervals(10.0, 20.0, [(12.0, 14.0), (16.0, 19.0)])
    assert init == 5.0
"""

import math


def interval_duration(intervals: list[tuple[float, float]]) -> float:
    """Return the union duration of finite, ordered intervals.

    Example::

        assert interval_duration([(1.0, 3.0), (2.0, 4.0)]) == 3.0
    """
    end = -math.inf
    total = 0.0
    for start, stop in sorted(intervals):
        if not math.isfinite(start) or not math.isfinite(stop) or stop < start:
            raise ValueError("Invalid phase interval. Use finite, ordered timestamps.")
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def duration_excluding_intervals(
    start: float, end: float, excluded: list[tuple[float, float]]
) -> float:
    """Return the time from start to end outside the excluded intervals.

    Example::

        assert duration_excluding_intervals(0.0, 10.0, [(2.0, 5.0)]) == 7.0
    """
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError("Invalid interval. Use finite, ordered timestamps.")
    if any(a < start or b > end for a, b in excluded):
        raise ValueError("An excluded interval is outside the start and end times.")
    return end - start - interval_duration(excluded)
