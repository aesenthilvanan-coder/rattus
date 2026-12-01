#!/usr/bin/env python3
"""Does the corpus predict its own occupancy rows from its own PK rows?

No model, no simulation.  The chain is arithmetic over corpus rows plus the
affinity panel:

    Cu,brain  = Cmax_plasma * (dose / dose_at_Cmax) * fu_plasma * Kp,uu
    occupancy = Cu,brain / (Cu,brain + Kd)

Occupancy, plasma Cmax, fu and Kp,uu are four separately entered measurement
families.  Where they agree across a dose range, the corpus is triangulated
and a model that disagrees with it is wrong.  Where they do not, the corpus
over-determines itself and one of its own rows is wrong -- which matters more
than a model error, because every model is scored against those rows.

What the chain constrains is the **product** ``fu * Kp,uu * Cmax``, not any one
factor.  A failure here localises to the product; splitting it needs an
independent measurement of one factor.

Three assumptions are deliberate and each can produce a false failure, so they
are listed rather than hidden: exposure is taken as linear in dose from a
single Cmax; Cmax is used where the occupancy window's mean concentration is
the right quantity; and active metabolites are ignored, so a compound whose
metabolite occupies the same target (risperidone to 9-OH-risperidone) will
read as under-predicted.  A compound that is not a competitive antagonist --
a releaser such as amphetamine, or a substrate -- is not described by this
equation at all.

    python scripts/corpus_selfcheck.py [--tolerance 0.12]

Exit status is 0 always: this reports, it does not gate.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rattus.data.reference as R                              # noqa: E402
from rattus.data.literature import CORPUS                      # noqa: E402

_PK = ("pk.cmax_plasma", "pk.fu_plasma", "pk.kp_uu_brain")

#: Compounds whose occupancy is not governed by competitive binding at all, so
#: a mismatch here is the equation's fault and not the corpus's.
_NOT_COMPETITIVE = {
    "amphetamine": "a releaser occupies its transporter as a substrate, not by "
                   "mass-action binding at its Ki",
    "methamphetamine": "releaser, as amphetamine",
    "MDMA": "releaser, as amphetamine",
}


def collect():
    pk: dict[str, dict[str, tuple]] = defaultdict(dict)
    occ: dict[str, list[tuple]] = defaultdict(list)
    for r in CORPUS:
        if r.endpoint in _PK:
            pk[r.compound][r.endpoint] = (r.dose_mg_kg, r.value)
        elif r.endpoint.startswith("occupancy."):
            occ[r.compound].append((r.endpoint.split(".", 1)[1],
                                    r.dose_mg_kg, r.value))
    return pk, occ


def kd_nM(compound: str, target: str) -> float | None:
    entry = R.AFFINITY_PRIOR.get(compound) or {}
    pki = (entry.get("pKi") or {}).get(target)
    return 10 ** (9 - pki) if pki else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerance", type=float, default=0.12,
                    help="occupancy units of disagreement treated as agreement")
    args = ap.parse_args()

    pk, occ = collect()
    print(f"{'compound':14s} {'target':7s} {'mg/kg':>7} {'obs':>5} {'pred':>6} "
          f"{'Cu nM':>9} {'fu':>7} {'Kp,uu':>6} {'Cmax uM':>8}  verdict")
    per_compound: dict[str, list[float]] = defaultdict(list)
    skipped: dict[str, int] = defaultdict(int)
    n = 0
    for compound in sorted(occ):
        have = pk.get(compound, {})
        missing = [k for k in _PK if k not in have]
        if missing:
            skipped[f"no corpus {', '.join(k.split('.')[1] for k in missing)}"] += 1
            continue
        dose_cmax, cmax = have["pk.cmax_plasma"]
        fu = have["pk.fu_plasma"][1]
        kpuu = have["pk.kp_uu_brain"][1]
        if not dose_cmax:
            skipped["Cmax row carries no dose"] += 1
            continue
        for target, dose, obs in sorted(occ[compound]):
            kd = kd_nM(compound, target)
            if kd is None:
                skipped["no affinity for this target"] += 1
                continue
            if not dose:
                skipped["occupancy row carries no dose"] += 1
                continue
            cu = cmax * (dose / dose_cmax) * fu * kpuu * 1e3
            pred = cu / (cu + kd)
            n += 1
            note = ""
            if compound in _NOT_COMPETITIVE:
                note = "  (not competitive)"
            else:
                per_compound[compound].append(pred - obs)
            verdict = "ok" if abs(pred - obs) <= args.tolerance else "OFF"
            print(f"{compound:14s} {target:7s} {dose:7.2f} {obs:5.2f} {pred:6.2f} "
                  f"{cu:9.2f} {fu:7.3f} {kpuu:6.2f} {cmax:8.3f}  {verdict}{note}")

    print(f"\n{n} occupancy rows had the full measured PK chain available\n")
    print("BY COMPOUND -- mean signed error in occupancy units "
          "(+ = the PK rows imply more occupancy than the occupancy rows report)")
    worst = sorted(per_compound.items(),
                   key=lambda kv: -abs(sum(kv[1]) / len(kv[1])))
    for compound, errs in worst:
        mean = sum(errs) / len(errs)
        mark = "   <-- the corpus contradicts itself" if abs(mean) > args.tolerance else ""
        print(f"  {compound:14s} {mean:+6.2f}  over {len(errs)} rows{mark}")

    for compound, why in sorted(_NOT_COMPETITIVE.items()):
        if compound in occ:
            print(f"\n  {compound} excluded from the summary: {why}")

    if skipped:
        print("\nrows or compounds not testable:")
        for why, k in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"  {k:3d}  {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
