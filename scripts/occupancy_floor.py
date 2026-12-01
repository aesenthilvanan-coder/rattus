#!/usr/bin/env python3
"""How well could *any* exposure model score the occupancy corpus?

An occupancy row says what fraction of one target was occupied in an animal
given one dose of one compound.  Rows often share a compound, a dose and a
route and differ only in the target, and those rows are then mutually
constrained: on the competitive model they all read the same free
concentration, so given the affinities there is a single free concentration
that explains all of them as well as they can be explained at once.

Whatever error is left at that concentration cannot be removed by any
exposure model, however good.  It is affinity error, or disagreement between
the studies the rows were taken from, and it is the floor on this domain.
Comparing the twin's occupancy error with this floor is what says whether the
remaining work is in the exposure chain or in the data.

    python scripts/occupancy_floor.py

Nothing here is fitted into the model.  The per-group concentration is
estimated and thrown away; it exists only to measure the floor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattus.data.literature import CORPUS                      # noqa: E402
from rattus.data.literature.structures import STRUCTURES       # noqa: E402
from rattus.engines.molecular import MolecularEngine           # noqa: E402


def occupancy(c_nM: float, kd_nM: float) -> float:
    return c_nM / (c_nM + kd_nM)


def best_concentration(rows, kd) -> float:
    """The single free concentration that best explains a group of rows.

    Golden-section-free ternary search on log concentration: the objective is
    unimodal in it because every term is monotone in the concentration and the
    sum of squared errors of monotone terms about fixed targets is unimodal.
    """
    lo, hi = -6.0, 6.0

    def sse(lg: float) -> float:
        c = 10.0 ** lg
        return sum((occupancy(c, kd[(r.compound, r.measure)]) - r.value) ** 2
                   for r in rows)

    for _ in range(200):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if sse(m1) < sse(m2):
            hi = m2
        else:
            lo = m1
    return 10.0 ** ((lo + hi) / 2.0)


def main() -> int:
    mol = MolecularEngine()
    rows = [r for r in CORPUS if r.endpoint.startswith("occupancy")]
    kd: dict[tuple[str, str], float] = {}
    for name in sorted({r.compound for r in rows}):
        cmp = mol.register(name, STRUCTURES[name])
        for i in mol.profile(cmp):
            kd[(name, i.target)] = i.KD_nM

    groups: dict[tuple[str, float, str], list] = {}
    for r in rows:
        groups.setdefault((r.compound, r.dose_mg_kg, r.route), []).append(r)

    print("Rows that share a compound and a dose, at the free concentration "
          "that best\nexplains them together.  'obs->fit' is the measurement "
          "against that best fit.\n")
    errs: list[float] = []
    by_target: dict[str, list[float]] = {}
    alone = 0
    for key, rs in sorted(groups.items()):
        rs = [r for r in rs if (r.compound, r.measure) in kd]
        if len(rs) < 2 or len({r.measure for r in rs}) < 2:
            alone += len(rs)
            continue
        c = best_concentration(rs, kd)
        parts = []
        for r in rs:
            fit = occupancy(c, kd[(r.compound, r.measure)])
            errs.append(abs(fit - r.value))
            by_target.setdefault(r.measure, []).append(fit - r.value)
            parts.append(f"{r.measure}:{r.value:.2f}->{fit:.2f}")
        print(f"{key[0]:15s}{key[1]:6g} mg/kg  C={c:9.2f} nM  " + "  ".join(parts))

    print()
    print(f"rows in multi-target groups        : {len(errs)}")
    print(f"best achievable mean abs error     : {np.mean(errs):.4f}")
    print(f"best achievable median abs error   : {np.median(errs):.4f}")
    print(f"within 0.10 at best                : "
          f"{np.mean([e <= 0.1 for e in errs]):.0%}")
    print(f"rows with no partner at their dose : {alone}")
    print()
    print("Signed residual by target at the best concentration.  A target "
          "whose sign is\nconsistent is one whose affinity sits wrong "
          "relative to the others, which is\nan affinity statement and not an "
          "exposure one.")
    for tgt, rs in sorted(by_target.items(), key=lambda kv: -abs(np.mean(kv[1]))):
        print(f"  {tgt:8s} n={len(rs):3d}  mean {np.mean(rs):+.3f}  "
              f"[{min(rs):+.3f}, {max(rs):+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
