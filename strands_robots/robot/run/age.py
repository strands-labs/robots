"""How old the frames behind a run's decisions were: one sample per tick that read images, in fixed memory."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

BIN_S = 0.001  # the age histogram's resolution; a quantile is reported as its bin's upper edge
BINS = 5000  # ages from 5 s up count in the last bin, so a quantile there reads 5 s


class AgeStats:
    """Each tick that read images adds the age of its OLDEST delivered frame (``Observation.image_age_s``).

    ``late_s`` is the age above which a delivered frame counts as late (``late_frames``: one count per frame);
    ``dropped_frames`` counts the cameras a read left out because they had stopped delivering. A tick that read no
    image adds nothing, so a chunked policy replaying its chunk does not dilute the quantiles; ``image_ticks`` is the
    number of ticks they stand on. A body that reports no ages (a simulation, most drivers) leaves every field empty.
    """

    def __init__(self, late_s: float) -> None:
        self.late_s = late_s
        self.hist = np.zeros(BINS + 1, dtype=np.int64)
        self.ticks = self.late = self.dropped = 0

    def add(self, ages: Mapping[str, float | None] | None) -> None:
        """Add one tick's ``Observation.image_age_s``. Never raises: a value that is not a finite number is a dropped
        frame, and a negative age counts as 0 (a body's report must not end a run)."""
        if not isinstance(ages, Mapping) or not ages:
            return
        self.ticks += 1
        seen = [
            max(0.0, float(a))
            for a in ages.values()
            if isinstance(a, int | float) and not isinstance(a, bool) and math.isfinite(a)
        ]
        self.dropped += len(ages) - len(seen)
        self.late += sum(a > self.late_s for a in seen)
        if seen:
            self.hist[min(int(max(seen) / BIN_S), BINS)] += 1

    def quantile(self, q: float) -> float | None:
        """The ``q`` quantile of the per-tick age in seconds (nearest rank), or None with no sample."""
        n = int(self.hist.sum())
        if n == 0:
            return None
        rank = max(1, math.ceil(q * n))
        return min(float((int(np.searchsorted(np.cumsum(self.hist), rank)) + 1) * BIN_S), BINS * BIN_S)

    def result(self) -> dict[str, Any]:
        """The ``RunResult`` fields these samples fill."""
        return {
            "obs_age_p50_s": self.quantile(0.5),
            "obs_age_p99_s": self.quantile(0.99),
            "late_frames": self.late,
            "dropped_frames": self.dropped,
            "image_ticks": self.ticks,
        }
