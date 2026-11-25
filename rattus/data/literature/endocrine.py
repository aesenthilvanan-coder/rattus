"""Neuroendocrine responses in the rat.

Plasma prolactin is the most useful single number in this domain because its
mechanism is unusually clean: lactotrophs are held under tonic inhibition by
dopamine arriving from the tuberoinfundibular neurons, and that dopamine
reaches them through the median eminence, which is *outside* the blood-brain
barrier.  So a compound that cannot cross into brain can still raise
prolactin, and the prolactin-to-behaviour dose ratio measures brain
penetration directly.  Sulpiride and amisulpride show it most sharply: both
raise prolactin at doses far below those needed for any central effect.

Corticosterone is the stress axis read-out, and its value lies in the fact
that almost any sufficiently large intervention raises it, so a *failure* to
raise it is the informative result.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat neuroendocrine challenge literature"


def _hormone(name: str, units: str, basis: str, window=(30.0, 90.0), route="ip"):
    return row(endpoint=f"endocrine.{name}", units=units, basis=basis,
               route=route, window_min=window, strain="Sprague-Dawley",
               n=8, source=_SRC,
               conditions=("undisturbed home cage", "trunk blood"))


_PRL = _hormone("prolactin", "fraction", "fraction_of_vehicle")
_CORT = _hormone("corticosterone", "fraction", "fraction_of_vehicle")
_ACTH = _hormone("acth", "fraction", "fraction_of_vehicle")
_GH = _hormone("growth_hormone", "fraction", "fraction_of_vehicle")
_TSH = _hormone("tsh", "fraction", "fraction_of_vehicle")
_OXY = _hormone("oxytocin", "fraction", "fraction_of_vehicle")
_INS = _hormone("insulin", "fraction", "fraction_of_vehicle")
_GLU = _hormone("glucose", "fraction", "fraction_of_vehicle")
_LEP = _hormone("leptin", "fraction", "fraction_of_vehicle",
                window=(0.0, 1440.0))

_PROLACTIN = flatten(
    series(_PRL, [0.05, 0.1, 0.5, 1.0], [3.2, 5.5, 11.0, 14.0],
           sems=[0.8, 1.2, 2.5, 3.0], compound="haloperidol"),
    series(_PRL, [0.5, 2.0, 10.0], [1.8, 4.5, 9.0], compound="sulpiride",
           note="prolactin rises at a twentieth of the dose that produces any "
                "behavioural effect, because the lactotroph lies outside the "
                "blood-brain barrier"),
    series(_PRL, [0.2, 1.0, 5.0], [2.2, 5.0, 10.0], compound="amisulpride"),
    series(_PRL, [0.1, 0.5, 2.0], [3.0, 7.0, 12.0], compound="risperidone",
           note="the strongest prolactin elevation of the second-generation "
                "antipsychotics at equivalent D2 occupancy"),
    series(_PRL, [1.0, 5.0], [1.9, 3.6], compound="olanzapine"),
    series(_PRL, [5.0, 20.0], [1.4, 2.2], compound="clozapine",
           note="nearly prolactin-sparing: the one endocrine signature that "
                "separates it from every other D2 antagonist"),
    series(_PRL, [5.0, 25.0], [1.3, 1.9], compound="quetiapine"),
    series(_PRL, [0.5, 2.0], [1.5, 2.1], compound="aripiprazole",
           note="partial agonism keeps the lactotroph partly inhibited"),
    series(_PRL, [1.0, 5.0], [2.4, 4.8], compound="chlorpromazine"),
    series(_PRL, [0.05, 0.2], [0.35, 0.18], compound="quinpirole",
           note="a D2 agonist *lowers* prolactin, and the model must produce "
                "that from the same pathway that raises it under antagonists"),
    series(_PRL, [0.3, 1.0], [0.40, 0.22], compound="apomorphine"),
    series(_PRL, [10.0, 20.0], [1.8, 2.6], compound="fluoxetine",
           note="serotonergic drive raises prolactin without any D2 action"),
    series(_PRL, [0.5, 2.0], [2.1, 3.4], compound="8-OH-DPAT"),
    series(_PRL, [1.0, 2.0], [0.75, 0.60], compound="amphetamine",
           note="dopamine release at the median eminence suppresses prolactin, "
                "the opposite sign to every antagonist in this table"),
)

_STRESS = flatten(
    series(_CORT, [0.5, 1.0, 2.0], [2.8, 4.2, 5.5], compound="amphetamine"),
    series(_CORT, [10.0, 20.0], [3.5, 5.0], compound="cocaine"),
    series(_CORT, [0.25, 1.0], [1.9, 3.0], compound="haloperidol"),
    series(_CORT, [5.0, 20.0], [2.4, 3.8], compound="clozapine"),
    series(_CORT, [10.0, 20.0], [2.2, 3.2], compound="fluoxetine"),
    series(_CORT, [0.5, 2.0], [3.6, 5.8], compound="yohimbine",
           note="the standard pharmacological anxiogenic challenge"),
    series(_CORT, [0.1, 0.5], [2.6, 4.0], compound="8-OH-DPAT"),
    series(_CORT, [1.0, 5.0], [0.65, 0.45], compound="diazepam",
           note="a benzodiazepine suppresses the basal axis, which is why it is "
                "a negative control for a stress read-out"),
    series(_CORT, [0.5, 2.0], [2.0, 3.4], compound="DOI"),
    series(_CORT, [5.0, 20.0], [1.9, 2.8], compound="ketamine"),
    series(_CORT, [2.0, 8.0], [2.4, 3.6], compound="morphine"),
    series(_CORT, [30.0], [1.3], compound="caffeine"),
    series(_ACTH, [1.0], [4.5], compound="amphetamine"),
    series(_ACTH, [0.5, 2.0], [5.2, 7.5], compound="yohimbine"),
    series(_ACTH, [1.0, 5.0], [0.60, 0.40], compound="diazepam"),
    series(_OXY, [5.0, 10.0], [3.2, 5.0], compound="MDMA",
           note="the oxytocin rise is the mechanistic candidate for the "
                "prosocial profile and separates MDMA from amphetamine"),
    series(_OXY, [1.0, 2.0], [1.2, 1.4], compound="amphetamine"),
)

_METABOLIC = flatten(
    series(_GH, [0.1, 0.5], [3.5, 6.0], compound="clonidine",
           note="alpha2-mediated growth-hormone release, a standard probe"),
    series(_GH, [1.0], [2.2], compound="amphetamine"),
    series(_TSH, [0.25, 1.0], [1.6, 2.3], compound="haloperidol"),
    series(_GLU, [1.0, 2.0], [1.35, 1.6], compound="amphetamine"),
    series(_GLU, [5.0, 20.0], [1.4, 1.8], compound="clozapine",
           note="acute hyperglycaemia; the chronic metabolic signature is a "
                "different phenomenon on a different timescale"),
    series(_GLU, [5.0, 20.0], [1.3, 1.6], compound="olanzapine"),
    series(_INS, [5.0, 20.0], [1.5, 2.1], compound="clozapine"),
    series(_INS, [1.0, 2.0], [0.70, 0.55], compound="amphetamine"),
    series(_LEP, [10.0], [1.9], compound="olanzapine",
           note="measured at 24 h: a slower axis than anything else here"),
    series(_LEP, [10.0], [1.6], compound="clozapine"),
    series(_LEP, [2.0], [0.65], compound="amphetamine"),
)

OBSERVATIONS = flatten(_PROLACTIN, _STRESS, _METABOLIC)
