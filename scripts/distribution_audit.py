#!/usr/bin/env python3
"""Every link in the exposure chain against the corpus's own measured rows.

The occupancy decomposition says the model thinks the animal had several times
more free drug than the occupancies allow, for nearly every compound. This
walks the chain that produces that free concentration and scores each link
separately, so the error can be attributed rather than guessed at:

    dose -> plasma concentration -> unbound plasma -> unbound brain
            (volume, clearance)    (fu)              (Kp,uu)

Four of those links have measured rows in the corpus. The fifth -- distribution
volume -- has none, which is why `pk.cmax_plasma` carries the weight here: it
is the only observation that constrains how much drug is in the animal rather
than how it is distributed once there.

Only `cmax` needs a simulation; the rest is the disposition model's own
arithmetic. Pass `--no-sim` to skip it.

    python scripts/distribution_audit.py [--no-sim]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rattus.data.reference as R                                  # noqa: E402
from rattus.data.literature import CORPUS                          # noqa: E402
from rattus.data.literature.structures import STRUCTURES           # noqa: E402
from rattus.engines.molecular import MolecularEngine               # noqa: E402
from rattus.engines.pharmacokinetics import (                      # noqa: E402
    Dose, PharmacokineticsEngine, derive_disposition,
)


def measured(endpoint: str) -> dict[str, tuple[float | None, float]]:
    return {r.compound: (r.dose_mg_kg, r.value) for r in CORPUS
            if r.endpoint == endpoint and r.value is not None}


def summarise(label: str, ratios: list[float]) -> None:
    if not ratios:
        print(f"{label}: no comparable rows")
        return
    a = np.log10(np.array(ratios))
    print(f"{label}: n={len(a):2d}  geometric mean {10 ** a.mean():6.2f}x   "
          f"spread {a.std():.3f} log10   within 2x "
          f"{100 * np.mean(np.abs(a) < np.log10(2)):3.0f}%")


def disposition_for(name: str):
    cmp_ = MolecularEngine().register(name, STRUCTURES[name])
    disp = derive_disposition(cmp_, measured_fu=R.FU_PLASMA_REFERENCE.get(name))
    return cmp_, disp


def whole_body_volume_l_per_kg(cmp_, disp, bw_kg: float = 0.3) -> float:
    """Sum of V_tissue * Kp over the perfused compartments, per kg.

    This is what sets plasma concentration for a given dose, and nothing in
    the corpus measures it -- which is the point.
    """
    pk = PharmacokineticsEngine(cmp_, disp, [Dose.mg_per_kg(1.0, cmp_.mw)])
    total = sum(pk.V[t] * disp.kp.get(t, 1.0) for t in pk.V if t in disp.kp)
    return total / 1000.0 / bw_kg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sim", action="store_true",
                    help="skip the Cmax comparison, which needs one run per row")
    args = ap.parse_args()

    print("=" * 72)
    print("LINKS THE CORPUS CONSTRAINS  (disposition model arithmetic only)")
    print("=" * 72)

    for endpoint, label, attr in [
        ("pk.kp_uu_brain", "Kp,uu brain      ", lambda d: d.kp_uu_brain),
        ("pk.fu_plasma", "fu plasma        ",
         lambda d: d.fu_plasma),
        # total brain:plasma is the neutral partitioning TIMES Kp,uu -- which
        # is how `calibrate.fit_kp` forms it, and comparing `kp["brain"]`
        # alone understates the miss by the Kp,uu factor
        ("pk.kp_brain_total", "Kp brain total   ",
         lambda d: (d.kp.get("brain") or 0.0) * d.kp_uu_brain),
        ("pk.clearance", "clearance        ",
         lambda d: d.systemic_clearance_ml_min_kg()),
    ]:
        rows = measured(endpoint)
        ratios, lines = [], []
        for name in sorted(rows):
            if name not in STRUCTURES:
                continue
            _dose, value = rows[name]
            try:
                cmp_, disp = disposition_for(name)
                pred = attr(disp)
            except Exception as exc:                       # noqa: BLE001
                lines.append(f"  {name:15s} -- {type(exc).__name__}: {exc}")
                continue
            if not pred or not value:
                continue
            # fu is handed to the model as a measured override where one
            # exists, so comparing it there would be circular
            if endpoint == "pk.fu_plasma" and name in R.FU_PLASMA_REFERENCE:
                cmp2 = MolecularEngine().register(name, STRUCTURES[name])
                pred = derive_disposition(cmp2).fu_plasma
            ratios.append(pred / value)
            lines.append(f"  {name:15s} {pred:10.3f} {value:10.3f} "
                         f"{pred / value:7.2f}x")
        print(f"\n{label.strip()}  (predicted, measured, ratio)")
        for line in lines:
            print(line)
        summarise("  " + label, ratios)

    print()
    print("=" * 72)
    print("THE LINK NOTHING CONSTRAINS: whole-body distribution volume")
    print("=" * 72)
    print("No Vss row exists in the corpus, so this is shown against the")
    print("volume implied by dividing dose by the measured Cmax.  That implied")
    print("value is not a true Vss -- after an extravascular dose it is V/F at")
    print("Tmax -- so treat it as an order of magnitude, not a measurement.\n")
    cmax = measured("pk.cmax_plasma")
    print(f"  {'compound':15s} {'model V':>9} {'implied':>9}  (L/kg)")
    for name in sorted(cmax):
        if name not in STRUCTURES:
            continue
        dose, value = cmax[name]
        if not dose or not value:
            continue
        cmp_, disp = disposition_for(name)
        implied = (dose * 1000.0 / cmp_.mw) / value
        print(f"  {name:15s} {whole_body_volume_l_per_kg(cmp_, disp):9.2f} "
              f"{implied:9.2f}")

    if args.no_sim:
        print("\n(--no-sim: the Cmax comparison was skipped)")
        return 0

    print()
    print("=" * 72)
    print("PLASMA Cmax: the only observation that constrains the above")
    print("=" * 72)
    from rattus.organism import (                                  # noqa: PLC0415
        CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat,
    )
    ratios = []
    print(f"  {'compound':15s} {'mg/kg':>6} {'route':>5} {'pred uM':>9} "
          f"{'meas uM':>9} {'ratio':>7}")
    for r in sorted((r for r in CORPUS if r.endpoint == "pk.cmax_plasma"),
                    key=lambda r: r.compound):
        if r.compound not in STRUCTURES or not r.dose_mg_kg or not r.value:
            continue
        route = r.route or "ip"
        try:
            res = VirtualRat().run(
                CompoundSpec(name=r.compound, smiles=STRUCTURES[r.compound],
                             doses=[DoseSpec(mg_per_kg=r.dose_mg_kg, route=route)]),
                ExperimentConfig(duration_hours=110 / 60.0,
                                 resolution="molecular", behaviour=False,
                                 calibrate_biomechanics=False,
                                 wall_budget_s=300))
        except Exception as exc:                               # noqa: BLE001
            print(f"  {r.compound:15s} -- {type(exc).__name__}: {exc}")
            continue
        pred = res.exposure.get("plasma_cmax_uM")
        if not pred:
            continue
        ratios.append(pred / r.value)
        print(f"  {r.compound:15s} {r.dose_mg_kg:6.2f} {route:>5} {pred:9.4f} "
              f"{r.value:9.4f} {pred / r.value:7.2f}x")
    summarise("  plasma Cmax      ", ratios)
    print("\nA large ratio here with a correct Kp,uu above means the model is")
    print("wrong about how much drug is in the animal, not about how much of")
    print("it reaches the brain.  Those are different defects with different")
    print("fixes, and only this comparison separates them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
