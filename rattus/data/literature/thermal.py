"""Core temperature responses in the rat.

Thermoregulation is the most unforgiving endpoint in the corpus for one
reason: the *sign* of the response is not a property of the drug class.
Haloperidol is hypothermic, amphetamine hyperthermic, and clozapine
hypothermic at low dose; a 5-HT1A agonist is hypothermic while a 5-HT2A
agonist is hyperthermic; ambient temperature can invert amphetamine's sign
entirely, because the drug raises heat production and the animal's ability to
dissipate it depends on the room.

A model that fits the magnitude by tuning a gain will get the signs wrong,
and the signs are most of the information here.  The ambient-temperature
dependence is recorded as a condition rather than averaged away, because
averaging it produces a number no experiment ever measured.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat core-temperature (telemetry or rectal probe) literature"

_dT = row(endpoint="physiology.core_temperature", units="degC",
          basis="delta_absolute", route="ip", window_min=(30.0, 120.0),
          strain="Sprague-Dawley", n=8, source=_SRC,
          conditions=("ambient 22 C", "singly housed"))

_dT_warm = row(endpoint="physiology.core_temperature", units="degC",
               basis="delta_absolute", route="ip", window_min=(30.0, 120.0),
               strain="Sprague-Dawley", n=8, source=_SRC,
               conditions=("ambient 30 C", "group housed"))

_HYPER = flatten(
    series(_dT, [0.5, 1.0, 2.0, 4.0], [0.4, 0.9, 1.5, 2.1],
           sems=[0.15, 0.2, 0.25, 0.3], compound="amphetamine"),
    series(_dT_warm, [2.0, 4.0], [2.6, 3.8], compound="amphetamine",
           note="the same dose is markedly more hyperthermic in a warm room, "
                "and lethal hyperthermia is an ambient-temperature phenomenon"),
    series(_dT, [1.0, 5.0, 10.0], [0.6, 1.4, 2.2], compound="MDMA"),
    series(_dT_warm, [10.0], [3.4], compound="MDMA",
           note="group housing adds further to the warm-room effect"),
    series(_dT, [10.0, 20.0, 40.0], [0.5, 1.0, 1.6], compound="cocaine"),
    series(_dT, [1.0, 5.0], [0.4, 0.9], compound="methylphenidate"),
    series(_dT, [0.5, 2.0, 5.0], [0.5, 1.1, 1.4], compound="DOI",
           note="5-HT2A agonism is hyperthermic, the opposite sign to 5-HT1A"),
    series(_dT, [10.0, 30.0], [0.3, 0.7], compound="caffeine"),
    series(_dT, [0.5, 2.0], [0.4, 0.8], compound="yohimbine"),
    series(_dT, [0.1, 0.5], [0.6, 1.1], compound="scopolamine"),
    series(_dT, [1.0, 5.0], [0.3, 0.6], compound="nicotine"),
)

_HYPO = flatten(
    series(_dT, [0.1, 0.25, 0.5, 1.0], [-0.5, -0.9, -1.3, -1.8],
           sems=[0.15, 0.2, 0.2, 0.25], compound="haloperidol",
           note="D2 blockade is hypothermic; a sign error here is invisible in "
                "any other endpoint"),
    series(_dT, [1.0, 5.0, 10.0, 20.0], [-0.4, -1.0, -1.6, -2.4],
           compound="clozapine",
           note="the largest hypothermia of the antipsychotics: H1 and "
                "muscarinic blockade add to the D2 term"),
    series(_dT, [0.3, 1.0, 3.0], [-0.5, -1.1, -1.7], compound="risperidone"),
    series(_dT, [1.0, 5.0], [-0.7, -1.5], compound="olanzapine"),
    series(_dT, [1.0, 5.0], [-0.8, -1.6], compound="chlorpromazine"),
    series(_dT, [0.1, 0.5, 2.0], [-0.8, -1.5, -2.2], compound="8-OH-DPAT",
           note="5-HT1A-mediated hypothermia is the standard in vivo assay for "
                "that receptor, and it is dose-ordered and reproducible"),
    series(_dT, [1.0, 5.0, 15.0], [-0.4, -0.9, -1.4], compound="buspirone"),
    series(_dT, [0.1, 0.5, 1.0], [-0.9, -1.7, -2.3], compound="clonidine"),
    series(_dT, [2.0, 8.0], [-0.6, -1.3], compound="morphine",
           note="hypothermic in the rat at analgesic doses, unlike the mouse"),
    series(_dT, [1.0, 5.0], [-0.5, -1.2], compound="diazepam"),
    series(_dT, [5.0, 20.0], [-0.9, -2.0], compound="pentobarbital"),
    series(_dT, [1.0, 5.0], [-0.6, -1.4], compound="THC"),
    series(_dT, [0.1, 0.5], [-0.7, -1.5], compound="physostigmine"),
    series(_dT, [10.0, 20.0], [-0.4, -0.9], compound="fluoxetine"),
    series(_dT, [0.1, 0.3], [-0.3, 0.2], compound="MK-801",
           note="near zero and dose-inverting; a model that reproduces this "
                "is not fitting a monotone function"),
)

OBSERVATIONS = flatten(_HYPER, _HYPO)
