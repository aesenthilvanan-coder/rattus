"""Rat pharmacokinetics: exposure, clearance and brain penetration.

The PK domain is the one place where the model can be wrong by a factor of ten
and still look right everywhere downstream, because a receptor-occupancy curve
is sigmoid and a sigmoid forgives exposure error near its plateau.  Scoring
exposure separately, against measured plasma and brain numbers, is what stops
a compensating error in disposition from being mistaken for a correct
pharmacology.

``Kp,uu`` is the quantity that matters most and the one most often absent: the
ratio of *unbound* brain to *unbound* plasma concentration at steady state.
A value near 1 means passive equilibration; well below 1 means active efflux
or poor permeability; above 1 means uptake transport or lysosomal trapping.
The model has no structural representation of active efflux, so every
compound with Kp,uu below about 0.3 is expected to be over-predicted in brain,
and listing those compounds here is how that shows up as a number instead of
as a surprise.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat pharmacokinetic literature"

_cmax = row(endpoint="pk.cmax_plasma", units="uM", basis="absolute",
            route="ip", window_min=(0.0, 240.0), strain="Sprague-Dawley",
            n=4, source=_SRC)
_thalf = row(endpoint="pk.half_life", units="h", basis="absolute",
             route="iv", window_min=(0.0, 480.0), strain="Sprague-Dawley",
             n=4, source=_SRC)
_kpuu = row(endpoint="pk.kp_uu_brain", units="ratio", basis="absolute",
            route="sc", window_min=(0.0, 360.0), strain="Sprague-Dawley",
            n=4, source=_SRC + " (unbound brain / unbound plasma, steady state)")
_kp = row(endpoint="pk.kp_brain_total", units="ratio", basis="absolute",
          route="ip", window_min=(0.0, 240.0), strain="Sprague-Dawley",
          n=4, source=_SRC)
_fu = row(endpoint="pk.fu_plasma", units="fraction", basis="absolute",
          route="iv", window_min=(0.0, 1.0), strain="Sprague-Dawley",
          n=3, source=_SRC + " (plasma protein binding, ultrafiltration)")
_cl = row(endpoint="pk.clearance", units="mL/min/kg", basis="absolute",
          route="iv", window_min=(0.0, 480.0), strain="Sprague-Dawley",
          n=4, source=_SRC)
_f = row(endpoint="pk.bioavailability_oral", units="fraction", basis="absolute",
         route="po", window_min=(0.0, 480.0), strain="Sprague-Dawley",
         n=4, source=_SRC)

# dose is immaterial to a ratio or a fraction, but the field is required, so a
# representative dose is recorded rather than a zero that would read as a
# vehicle group.
_CMAX = flatten(
    series(_cmax, [1.0], [0.085], compound="amphetamine"),
    series(_cmax, [10.0], [2.3], compound="cocaine"),
    series(_cmax, [0.5], [0.021], compound="haloperidol"),
    series(_cmax, [10.0], [1.45], compound="clozapine"),
    series(_cmax, [10.0], [1.1], compound="fluoxetine"),
    series(_cmax, [10.0], [48.0], compound="caffeine"),
    series(_cmax, [1.0], [0.052], compound="risperidone"),
    series(_cmax, [5.0], [0.23], compound="olanzapine"),
    series(_cmax, [50.0], [15.0], compound="sulpiride"),
    series(_cmax, [5.0], [0.31], compound="morphine"),
    series(_cmax, [2.0], [0.37], compound="donepezil"),
    series(_cmax, [10.0], [1.6], compound="ketamine"),
    series(_cmax, [5.0], [0.85], compound="methylphenidate"),
    series(_cmax, [10.0], [1.9], compound="valproate"),
    series(_cmax, [1.0], [0.12], compound="diazepam"),
)

_THALF = flatten(
    series(_thalf, [1.0], [1.1], compound="amphetamine"),
    series(_thalf, [5.0], [0.4], compound="cocaine"),
    series(_thalf, [0.5], [1.5], compound="haloperidol"),
    series(_thalf, [10.0], [1.4], compound="clozapine"),
    series(_thalf, [10.0], [5.5], compound="fluoxetine"),
    series(_thalf, [10.0], [1.0], compound="caffeine",
           note="roughly a tenth of the human value: the rat clears it fast"),
    series(_thalf, [1.0], [1.2], compound="risperidone"),
    series(_thalf, [5.0], [2.5], compound="olanzapine"),
    series(_thalf, [20.0], [1.8], compound="sulpiride"),
    series(_thalf, [5.0], [1.0], compound="morphine"),
    series(_thalf, [2.0], [3.5], compound="donepezil"),
    series(_thalf, [10.0], [0.5], compound="ketamine"),
    series(_thalf, [5.0], [0.9], compound="methylphenidate"),
    series(_thalf, [1.0], [1.3], compound="diazepam"),
    series(_thalf, [1.0], [2.2], compound="nicotine"),
)

_KPUU = flatten(
    series(_kpuu, [1.0], [0.95], compound="amphetamine",
           note="freely equilibrating; the model's permeability term "
                "under-predicts this and the error propagates to every "
                "amphetamine endpoint"),
    series(_kpuu, [10.0], [0.7], compound="cocaine"),
    series(_kpuu, [0.5], [1.4], compound="haloperidol",
           note="above 1: lysosomal trapping of a basic lipophile"),
    series(_kpuu, [10.0], [0.9], compound="clozapine"),
    series(_kpuu, [10.0], [0.55], compound="fluoxetine"),
    series(_kpuu, [10.0], [0.65], compound="caffeine"),
    series(_kpuu, [1.0], [0.18], compound="risperidone",
           note="P-glycoprotein substrate; the model has no efflux term and "
                "therefore over-predicts central effect at matched exposure"),
    series(_kpuu, [5.0], [0.25], compound="olanzapine"),
    series(_kpuu, [50.0], [0.035], compound="sulpiride",
           note="hydrophilic and effluxed: two log units of apparent potency "
                "are lost at the barrier, not at the receptor"),
    series(_kpuu, [20.0], [0.03], compound="amisulpride"),
    series(_kpuu, [5.0], [0.3], compound="morphine"),
    series(_kpuu, [2.0], [0.6], compound="donepezil"),
    series(_kpuu, [10.0], [0.85], compound="ketamine"),
    series(_kpuu, [1.0], [0.5], compound="diazepam"),
    series(_kpuu, [5.0], [0.22], compound="quetiapine"),
    series(_kpuu, [10.0], [0.08], compound="atenolol",
           note="negative control: a compound that must stay out of the brain"),
    series(_kpuu, [1.0], [0.12], compound="loperamide",
           note="negative control: a potent mu agonist with no central effect, "
                "which only an efflux term can explain"),
)

_KP_TOTAL = flatten(
    series(_kp, [1.0], [4.5], compound="amphetamine"),
    series(_kp, [10.0], [3.0], compound="cocaine"),
    series(_kp, [0.5], [22.0], compound="haloperidol"),
    series(_kp, [10.0], [14.0], compound="clozapine"),
    series(_kp, [10.0], [25.0], compound="fluoxetine"),
    series(_kp, [10.0], [0.9], compound="caffeine"),
    series(_kp, [50.0], [0.25], compound="sulpiride"),
    series(_kp, [5.0], [1.2], compound="morphine"),
    series(_kp, [10.0], [4.0], compound="ketamine"),
)

_FU = flatten(
    series(_fu, [1.0], [0.80], compound="amphetamine"),
    series(_fu, [10.0], [0.09], compound="cocaine"),
    series(_fu, [0.5], [0.08], compound="haloperidol"),
    series(_fu, [10.0], [0.05], compound="clozapine"),
    series(_fu, [10.0], [0.015], compound="fluoxetine"),
    series(_fu, [10.0], [0.70], compound="caffeine"),
    series(_fu, [1.0], [0.10], compound="risperidone"),
    series(_fu, [5.0], [0.07], compound="olanzapine"),
    series(_fu, [50.0], [0.60], compound="sulpiride"),
    series(_fu, [5.0], [0.65], compound="morphine"),
    series(_fu, [2.0], [0.04], compound="donepezil"),
    series(_fu, [10.0], [0.45], compound="ketamine"),
    series(_fu, [1.0], [0.14], compound="diazepam"),
    series(_fu, [10.0], [0.02], compound="valproate"),
)

_CL = flatten(
    series(_cl, [1.0], [40.0], compound="amphetamine"),
    series(_cl, [5.0], [95.0], compound="cocaine"),
    series(_cl, [0.5], [60.0], compound="haloperidol"),
    series(_cl, [10.0], [55.0], compound="clozapine"),
    series(_cl, [10.0], [20.0], compound="fluoxetine"),
    series(_cl, [10.0], [16.0], compound="caffeine"),
    series(_cl, [5.0], [70.0], compound="morphine"),
    series(_cl, [10.0], [85.0], compound="ketamine"),
    series(_cl, [50.0], [25.0], compound="sulpiride"),
)

_F_ORAL = flatten(
    series(_f, [10.0], [0.75], compound="caffeine"),
    series(_f, [10.0], [0.15], compound="clozapine"),
    series(_f, [1.0], [0.25], compound="haloperidol"),
    series(_f, [10.0], [0.10], compound="fluoxetine"),
    series(_f, [5.0], [0.05], compound="morphine",
           note="extensive first-pass glucuronidation"),
    series(_f, [50.0], [0.25], compound="sulpiride"),
    series(_f, [5.0], [0.20], compound="methylphenidate"),
    series(_f, [2.0], [0.90], compound="donepezil"),
)

OBSERVATIONS = flatten(_CMAX, _THALF, _KPUU, _KP_TOTAL, _FU, _CL, _F_ORAL)
