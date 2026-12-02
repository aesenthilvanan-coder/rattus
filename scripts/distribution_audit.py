#!/usr/bin/env python3
"""Every link in the exposure chain against the corpus's own measured rows.

The occupancy decomposition says the model thinks the animal had several times
more free drug than the occupancies allow, for nearly every compound. This
walks the chain that produces that free concentration and scores each link
separately, so the error can be attributed rather than guessed at:

    dose -> plasma concentration -> unbound plasma -> unbound brain
            (volume, clearance)    (fu)              (Kp,uu)

All five links now have measured rows. Distribution volume used to have none,
and `pk.cmax_plasma` was made to carry that weight here -- which is how this
script came to report an elevenfold volume error that the first measured
`pk.vss` rows then refuted. Two rules came out of that and are enforced below:
dose over a measured peak is V/F at Tmax and is NOT a volume, and a row the
scorecard refuses (these Cmax rows are refused for unstated binding basis) may
be shown but must never be presented as a model error.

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


def whole_body_volume_l_per_kg(cmp_, disp) -> float:
    """Sum of V_tissue * Kp over the perfused compartments, per kg.

    The body weight comes from the engine that built the volumes, not from a
    default of this script's own.  It used to divide by 0.3 kg while the
    engine had laid the compartments out for 0.25, so every volume here came
    out 1.2x low -- and the quantity being checked is a ratio against a
    published volume, so a twenty per cent bias is not noise in it.  The same
    class of mistake, in the other direction, is what `twin._whole_body_vss`
    avoids by working in volume FRACTIONS, which need no body weight at all;
    the two now agree.
    """
    pk = PharmacokineticsEngine(cmp_, disp, [Dose.mg_per_kg(1.0, cmp_.mw)])
    total = sum(pk.V[t] * disp.kp.get(t, 1.0) for t in pk.V if t in disp.kp)
    total += pk.V["plasma"]
    return total / 1000.0 / pk.bw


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
    print("WHOLE-BODY DISTRIBUTION VOLUME, against measured rows")
    print("=" * 72)
    print("This link had no measurement until pk.vss, and in the meantime it")
    print("was checked against dose over a measured peak -- which is V/F at")
    print("Tmax, not a volume, and exceeds Vss by the first-pass loss times")
    print("the elimination during absorption. Reading that as a volume is how")
    print("a tenfold distribution defect came to be reported for a model")
    print("that is within 1.1x of the published rat haloperidol volume.\n")
    print("  Measured rows first: pk.vss, from primary intravenous studies.")
    print(f"  {'compound':15s} {'model':>9} {'measured':>9} {'ratio':>7}")
    vss = measured("pk.vss")
    for name in sorted(vss):
        if name not in STRUCTURES:
            continue
        _dose, value = vss[name]
        cmp_, disp = disposition_for(name)
        pred = whole_body_volume_l_per_kg(cmp_, disp)
        obs = next(r for r in CORPUS
                   if r.endpoint == "pk.vss" and r.compound == name)
        if "blood_basis" in obs.conditions:
            pred /= disp.blood_plasma_ratio
        print(f"  {name:15s} {pred:9.2f} {value:9.2f} {pred / value:6.2f}x"
              + ("  (blood basis)" if "blood_basis" in obs.conditions else ""))
    print()
    print("  And the quantity that is NOT a volume, for contrast: dose over")
    print("  the measured peak. It exceeds Vss by the first-pass loss times")
    print("  the elimination during absorption -- an order of magnitude here.")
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
    print("PLASMA Cmax -- SHOWN, NOT SCORED")
    print("=" * 72)
    print("Every row below is refused by the scorecard: an absolute plasma")
    print("concentration whose basis (total or unbound) the source does not")
    print("state cannot be compared with a simulated one, because the two")
    print("differ by the free fraction. Some of these rows are also simply")
    print("wrong -- amphetamine's is tenfold below a published measurement at")
    print("a third of the dose. Treat a large ratio here as a question about")
    print("the row, not as a model error; pk.vss above is the real check.")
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
    print("\nRead who is right, not the average. Every row with a primary")
    print("citation agrees: amphetamine 1.10x and morphine 1.97x, both of")
    print("which replaced consensus entries that were five- to elevenfold")
    print("low, plus caffeine 0.76x and sulpiride 0.86x. The large ratios")
    print("are all consensus rows, and clozapine -- cited, but serum and")
    print("dose-normalised -- is the one measured outlier left. Slowing the")
    print("ip absorption cap was swept as the shared explanation and makes")
    print("the fit worse: the geometric mean falls, the spread does not, and")
    print("caffeine goes to 0.16x. See docs/VALIDATION.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
