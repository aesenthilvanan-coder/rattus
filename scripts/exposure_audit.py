#!/usr/bin/env python3
"""How much of the occupancy error is disposition *prediction* error?

An occupancy row is a measurement of one receptor, but what it mostly tests is
the exposure chain: dose, to plasma, to unbound brain, to occupancy.  The last
step is a competitive equilibrium with a measured affinity and nothing to
tune.  The steps before it rest on three predicted quantities -- unbound
plasma fraction, unbound brain-to-plasma ratio and hepatic clearance -- whose
leave-one-out errors are 0.60, 0.23 and 1.02 log units.

For eleven of the corpus's occupancy compounds the corpus *also* carries
measured values for some of those three.  Supplying them turns the prediction
off and leaves everything else alone, so the occupancy error with and without
them separates three things that are usually reported as one number:

  * what the structure-to-disposition regressions cost,
  * what is left in the model's structure once they are right,
  * and what the data themselves cannot agree on.

Nothing here is fitted.  The measured values are read from the corpus,
supplied as inputs, and the result is printed.

    python scripts/exposure_audit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattus.data.literature import CORPUS                      # noqa: E402
from rattus.data.literature.structures import STRUCTURES       # noqa: E402
from rattus.engines.pharmacokinetics import (                  # noqa: E402
    Q_FRACTION, cardiac_output, derive_disposition,
)
from rattus.organism import (                                  # noqa: E402
    CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat,
)

_BW_KG = 0.25
_FLOW_LIMIT = 0.95


def measured_disposition() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in CORPUS:
        if r.endpoint == "pk.fu_plasma":
            out.setdefault(r.compound, {})["fu"] = r.value
        elif r.endpoint == "pk.kp_uu_brain":
            out.setdefault(r.compound, {})["kpuu"] = r.value
        elif r.endpoint == "pk.clearance":
            out.setdefault(r.compound, {})["cl"] = r.value
    return out


def clint_from_clearance(cmp, cl_ml_min_kg: float, fu: float) -> float | None:
    """Invert the well-stirred liver for an absolute intrinsic clearance, mL/min.

    The same inversion `calibrate` uses, and singular for the same reason: a
    compound cleared at hepatic blood flow carries no information about its
    metabolism, and is returned as None rather than as an enormous number.
    """
    disp = derive_disposition(cmp, bw_kg=_BW_KG)
    q_hep = cardiac_output(_BW_KG) * (Q_FRACTION["liver_arterial"]
                                      + Q_FRACTION["gut"])
    q_hep_ml_min_kg = q_hep * 60.0 / _BW_KG
    bp = max(disp.blood_plasma_ratio, 1e-6)
    cl_hep = cl_ml_min_kg - disp.cl_renal * 60.0 / _BW_KG
    if cl_hep <= 0:
        return None
    cl_blood = cl_hep / bp
    if cl_blood >= _FLOW_LIMIT * q_hep_ml_min_kg:
        return None
    fu_b = fu / bp
    clint_b = q_hep_ml_min_kg * cl_blood / (q_hep_ml_min_kg - cl_blood)
    return clint_b / max(fu_b, 1e-6) * _BW_KG      # mL/min for this animal


def occupancy_over_window(res, obs, target: str) -> float | None:
    ts = res.timeseries
    tt = np.asarray(ts.get("occupancy_time_h", []), dtype=float)
    if tt.size == 0:
        return None
    minutes = tt * 60.0
    lo, hi = obs.window_min
    inside = (minutes >= lo - 1e-9) & (minutes <= hi + 1e-9)
    if not inside.any():
        return None
    best = None
    for key, series in ts.items():
        if not key.startswith("occupancy_") or key == "occupancy_time_h":
            continue
        name, _, region = key[len("occupancy_"):].partition("@")
        if name != target or (obs.region and region != obs.region):
            continue
        arr = np.asarray(series, dtype=float)
        if arr.size == tt.size:
            best = max(best or 0.0, float(arr[inside].mean()))
    return best


def main() -> int:
    meas = measured_disposition()
    rows = [r for r in CORPUS if r.endpoint.startswith("occupancy")
            and r.compound in meas]
    rat = VirtualRat()
    cfg = ExperimentConfig(duration_hours=110 / 60.0, resolution="molecular",
                           behaviour=False, calibrate_biomechanics=False,
                           wall_budget_s=300)
    groups: dict[tuple, list] = {}
    for obs in rows:
        groups.setdefault((obs.compound, obs.dose_mg_kg, obs.route), []).append(obs)

    print("occupancy with predicted disposition, then with the corpus's own "
          "measured\nvalues supplied.  'supplied' lists which of the three were "
          "available.\n")
    print(f"{'compound':15s}{'target':7s}{'dose':>6s}{'obs':>6s}"
          f"{'pred':>7s}{'meas':>7s}  supplied")
    err_pred, err_meas = [], []
    for key in sorted(groups):
        obs_rows = sorted(groups[key], key=lambda r: r.measure)
        name, dose, route = key
        cmp_obj = rat.molecular.register(name, STRUCTURES[name])
        m = meas[name]
        fu = m.get("fu")
        clint = (clint_from_clearance(
                     cmp_obj, m["cl"],
                     fu if fu else derive_disposition(cmp_obj,
                                                      bw_kg=_BW_KG).fu_plasma)
                 if "cl" in m else None)
        doses = [DoseSpec(mg_per_kg=dose, route=route)]
        base = CompoundSpec(name=name, smiles=STRUCTURES[name], doses=doses)
        given = CompoundSpec(name=name, smiles=STRUCTURES[name], doses=doses,
                             measured_fu_plasma=fu,
                             measured_kp_uu_brain=m.get("kpuu"),
                             measured_clint_ml_min=clint)
        tags = ",".join(t for t, v in (("fu", fu), ("kpuu", m.get("kpuu")),
                                       ("CL", clint)) if v is not None) or "none"
        # One run at a time, scored and discarded: keeping the results would
        # hold every trajectory of every run in memory at once, which reached
        # two and a half gigabytes before this was restructured.
        a = rat.run(base, cfg)
        pred = {o.measure: occupancy_over_window(a, o, o.measure)
                for o in obs_rows}
        del a
        b = rat.run(given, cfg)
        got = {o.measure: occupancy_over_window(b, o, o.measure)
               for o in obs_rows}
        del b
        for o in obs_rows:
            oa, ob = pred.get(o.measure), got.get(o.measure)
            if oa is None or ob is None:
                continue
            err_pred.append(abs(oa - o.value))
            err_meas.append(abs(ob - o.value))
            print(f"{o.compound:15s}{o.measure:7s}{o.dose_mg_kg:6g}"
                  f"{o.value:6.2f}{oa:7.3f}{ob:7.3f}  {tags}", flush=True)

    print()
    print(f"rows                                  : {len(err_pred)}")
    print(f"mean abs error, predicted disposition : {np.mean(err_pred):.4f}")
    print(f"mean abs error, measured disposition  : {np.mean(err_meas):.4f}")
    print(f"median, predicted                     : {np.median(err_pred):.4f}")
    print(f"median, measured                      : {np.median(err_meas):.4f}")
    print(f"within 0.10, predicted                : "
          f"{np.mean([e <= 0.1 for e in err_pred]):.0%}")
    print(f"within 0.10, measured                 : "
          f"{np.mean([e <= 0.1 for e in err_meas]):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
