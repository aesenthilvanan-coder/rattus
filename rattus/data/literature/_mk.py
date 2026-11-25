"""Builder helpers shared by the corpus modules.

The point of these is that a corpus row has fifteen fields and only four or
five vary within a dose-response series.  Writing the invariant ones out once
per module keeps the data readable, which is the only way a hand-entered table
of this size stays checkable.
"""

from __future__ import annotations

from functools import partial
from typing import Iterable, Sequence

from . import InVivoObs


def row(**defaults):
    """Return a constructor with these fields pre-filled."""
    return partial(InVivoObs, **defaults)


def series(
    make,
    doses: Sequence[float],
    values: Sequence[float],
    *,
    sems: Sequence[float] | None = None,
    **fixed,
) -> list[InVivoObs]:
    """One dose-response series: paired doses and values, same conditions.

    A length mismatch is a data-entry error that would otherwise silently
    truncate the series and quietly weaken the score, so it raises.
    """
    if len(doses) != len(values):
        raise ValueError(
            f"{fixed.get('endpoint', '?')}: {len(doses)} doses against "
            f"{len(values)} values"
        )
    if sems is not None and len(sems) != len(doses):
        raise ValueError(f"{fixed.get('endpoint', '?')}: sem length mismatch")
    out = []
    for i, (d, v) in enumerate(zip(doses, values)):
        out.append(make(dose_mg_kg=float(d), value=float(v),
                        sem=None if sems is None else float(sems[i]), **fixed))
    return out


def flatten(*groups: Iterable[InVivoObs]) -> list[InVivoObs]:
    out: list[InVivoObs] = []
    for g in groups:
        out.extend(g)
    return out
