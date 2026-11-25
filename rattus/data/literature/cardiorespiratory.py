"""Cardiovascular and respiratory responses in the conscious telemetered rat.

The peripheral domain is where the model's claim to be an organism rather than
a brain gets tested, and it has a property the central domains lack: the sign
of the response is often determined by a reflex rather than by the direct
drug action.  A compound that dilates vessels lowers pressure *and raises*
heart rate; a compound that raises pressure lowers heart rate.  The direct
effect and the reflex effect have opposite signs, so a model without a closed
baroreflex loop gets the heart rate wrong even when it gets the pressure right.

Conscious telemetry rather than anaesthetised preparations: anaesthesia
abolishes the reflex that makes these numbers interpretable.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of conscious telemetered rat cardiovascular literature"


def _cv(measure: str, units: str, basis: str, window=(0.0, 120.0), route="ip"):
    return row(endpoint=f"physiology.{measure}", units=units, basis=basis,
               route=route, window_min=window, strain="Sprague-Dawley",
               n=8, source=_SRC)


_HR = _cv("heart_rate", "bpm", "delta_absolute")
_MAP = _cv("mean_arterial_pressure", "mmHg", "delta_absolute")
_QT = _cv("qtc", "ms", "delta_absolute")
_RESP = _cv("respiratory_rate", "fraction", "fraction_of_vehicle")
_SPO2 = _cv("arterial_oxygen_saturation", "fraction", "absolute")

_PRESSOR = flatten(
    series(_HR, [0.5, 1.0, 2.0], [42.0, 68.0, 95.0], compound="amphetamine"),
    series(_MAP, [0.5, 1.0, 2.0], [12.0, 20.0, 29.0], compound="amphetamine",
           note="sympathomimetic: pressure and rate rise together because the "
                "drive is central and peripheral at once, so the reflex is "
                "overridden rather than engaged"),
    series(_HR, [5.0, 10.0, 20.0], [35.0, 58.0, 80.0], compound="cocaine"),
    series(_MAP, [5.0, 10.0, 20.0], [15.0, 26.0, 38.0], compound="cocaine"),
    series(_QT, [10.0, 20.0], [6.0, 14.0], compound="cocaine",
           note="local-anaesthetic sodium-channel block, not a hERG effect"),
    series(_HR, [1.0, 5.0], [25.0, 48.0], compound="methylphenidate"),
    series(_MAP, [1.0, 5.0], [8.0, 16.0], compound="methylphenidate"),
    series(_HR, [1.0, 5.0], [20.0, 40.0], compound="caffeine"),
    series(_MAP, [10.0, 30.0], [6.0, 13.0], compound="caffeine"),
    series(_HR, [0.5, 2.0], [30.0, 55.0], compound="yohimbine"),
    series(_MAP, [0.5, 2.0], [14.0, 25.0], compound="yohimbine"),
    series(_HR, [0.01, 0.05], [-25.0, -45.0], compound="phenylephrine",
           route="iv",
           note="pure alpha1 agonism: pressure up, heart rate *down* through "
                "the baroreflex, the cleanest test of a closed loop"),
    series(_MAP, [0.01, 0.05], [22.0, 40.0], compound="phenylephrine", route="iv"),
)

_DEPRESSOR = flatten(
    series(_HR, [0.1, 0.5, 1.0], [-55.0, -85.0, -105.0], compound="clonidine",
           note="alpha2 agonism: central sympatholysis drops both"),
    series(_MAP, [0.1, 0.5, 1.0], [-18.0, -30.0, -38.0], compound="clonidine"),
    series(_HR, [0.1, 0.5, 1.0], [10.0, 22.0, 34.0], compound="prazosin",
           note="alpha1 blockade: pressure falls, reflex tachycardia follows"),
    series(_MAP, [0.1, 0.5, 1.0], [-12.0, -22.0, -30.0], compound="prazosin"),
    series(_HR, [1.0, 5.0], [-45.0, -75.0], compound="propranolol"),
    series(_MAP, [1.0, 5.0], [-8.0, -15.0], compound="propranolol"),
    series(_HR, [1.0, 10.0], [-40.0, -70.0], compound="atenolol"),
    series(_HR, [0.1, 0.5, 1.0], [8.0, 20.0, 30.0], compound="haloperidol",
           note="alpha1 blockade gives reflex tachycardia on a falling pressure"),
    series(_MAP, [0.25, 1.0], [-9.0, -18.0], compound="haloperidol"),
    series(_HR, [5.0, 20.0], [26.0, 52.0], compound="clozapine",
           note="the largest tachycardia of the antipsychotics: alpha1 blockade "
                "and muscarinic blockade add"),
    series(_MAP, [5.0, 20.0], [-14.0, -26.0], compound="clozapine"),
    series(_QT, [5.0, 20.0], [5.0, 12.0], compound="clozapine"),
    series(_HR, [1.0, 5.0], [14.0, 30.0], compound="chlorpromazine"),
    series(_MAP, [1.0, 5.0], [-16.0, -28.0], compound="chlorpromazine"),
    series(_HR, [0.5, 2.0], [-20.0, -38.0], compound="morphine"),
    series(_MAP, [2.0, 8.0], [-10.0, -20.0], compound="morphine"),
    series(_HR, [1.0, 5.0], [-18.0, -35.0], compound="diazepam"),
    series(_HR, [0.1, 0.5], [-60.0, -95.0], compound="physostigmine",
           note="muscarinic bradycardia"),
    series(_HR, [0.1, 0.5], [45.0, 75.0], compound="scopolamine",
           note="vagal blockade, the mirror image of physostigmine"),
    series(_QT, [1.0, 5.0], [8.0, 18.0], compound="risperidone"),
    series(_QT, [0.5, 2.0], [10.0, 22.0], compound="dofetilide", route="iv",
           note="reference hERG blocker"),
)

_RESPIRATORY = flatten(
    series(_RESP, [2.0, 5.0, 10.0], [0.80, 0.62, 0.45], compound="morphine",
           note="respiratory depression is the dose-limiting opioid effect and "
                "the one a model must get right before any analgesia claim"),
    series(_SPO2, [5.0, 10.0], [0.92, 0.85], compound="morphine"),
    series(_RESP, [0.05, 0.2], [0.72, 0.48], compound="fentanyl"),
    series(_RESP, [0.5, 2.0], [1.05, 1.12], compound="naloxone"),
    series(_RESP, [10.0, 30.0], [1.10, 1.22], compound="caffeine"),
    series(_RESP, [5.0, 20.0], [0.88, 0.70], compound="pentobarbital"),
    series(_RESP, [1.0, 5.0], [0.94, 0.82], compound="diazepam"),
    series(_RESP, [10.0, 20.0], [1.08, 1.15], compound="ketamine",
           note="respiration is relatively preserved, unlike the barbiturates"),
)

OBSERVATIONS = flatten(_PRESSOR, _DEPRESSOR, _RESPIRATORY)
