"""Learning, memory and attention in the rat.

Cognition is the domain where the model is weakest and the corpus is most
necessary, for a reason that is structural rather than a matter of tuning: the
model has a value map, a plasticity rule and an action-selection step, but no
hippocampal place-coding, no working-memory buffer with a capacity, and no
representation of a task rule.  So it can be scored on endpoints that reduce
to a bias in action selection or a change in a plasticity rate, and it cannot
be scored on endpoints that require a task representation.

Both kinds are in here, and the scorecard marks the second kind
``out_of_scope`` rather than attempting them.  A model that scores nothing on
an endpoint it cannot represent is reporting correctly; a model that scores
well on such an endpoint is fitting.

The most informative rows are the dissociations.  Scopolamine impairs
acquisition without impairing retrieval of an already-learned task.
Amphetamine improves attention at low dose and impairs it at high dose, on the
same measure, in the same session.  MK-801 impairs working memory at doses
below those that disrupt locomotion.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat cognitive-pharmacology literature"


def _c(measure: str, units: str, basis: str, window=(0.0, 60.0), route="ip",
       **kw):
    return row(endpoint=f"cognition.{measure}", units=units, basis=basis,
               route=route, window_min=window, strain="Sprague-Dawley",
               n=10, source=_SRC, **kw)


_NOR = _c("novel_object_discrimination", "index", "absolute",
          window=(60.0, 65.0),
          conditions=("3 min sample", "1 h delay", "drug before sample"))
_WM = _c("delayed_alternation_accuracy", "fraction", "absolute",
         window=(20.0, 50.0),
         conditions=("T-maze", "30 s delay"))
_MWM = _c("water_maze_escape_latency", "fraction", "fraction_of_vehicle",
          window=(20.0, 50.0),
          conditions=("4 trials/day, day 3 of acquisition", "25 C water"))
_MWM_PROBE = _c("water_maze_probe_quadrant", "fraction", "absolute",
                window=(20.0, 50.0),
                conditions=("60 s probe, 24 h after last acquisition day",))
_ATTN = _c("five_choice_accuracy", "fraction", "absolute",
           window=(20.0, 50.0),
           conditions=("5-CSRTT", "1 s stimulus", "baseline-trained"))
_PREM = _c("premature_responses", "fraction", "fraction_of_vehicle",
           window=(20.0, 50.0), conditions=("5-CSRTT", "fixed 5 s ITI"))
_OMIT = _c("omissions", "fraction", "fraction_of_vehicle",
           window=(20.0, 50.0), conditions=("5-CSRTT",))
_PAVLOV = _c("conditioned_approach", "fraction", "fraction_of_vehicle",
             window=(0.0, 30.0), conditions=("lever-CS, food-US", "session 5"))
_REVERSAL = _c("reversal_errors", "fraction", "fraction_of_vehicle",
               window=(20.0, 60.0),
               conditions=("two-lever spatial reversal", "stable baseline"))
_PR = _c("progressive_ratio_breakpoint", "fraction", "fraction_of_vehicle",
         window=(0.0, 120.0), conditions=("food-reinforced", "PR schedule"))

_ACQUISITION = flatten(
    series(_NOR, [0.0], [0.42], compound="vehicle"),
    series(_NOR, [0.1, 0.3, 1.0], [0.30, 0.16, 0.04], compound="scopolamine",
           note="impairs acquisition when given before the sample phase and "
                "spares retrieval when given after it, which is the "
                "dissociation and not just an amnestic effect"),
    series(_NOR, [0.1, 0.3], [0.26, 0.12], compound="MK-801"),
    series(_NOR, [5.0, 20.0], [0.30, 0.18], compound="ketamine"),
    series(_NOR, [0.3, 1.0], [0.48, 0.52], compound="donepezil",
           note="improves a degraded index and does little to an intact one, "
                "so the baseline matters as much as the dose"),
    series(_NOR, [2.5, 5.0], [0.24, 0.10], compound="diazepam"),
    series(_NOR, [0.25], [0.34], compound="haloperidol"),
    series(_NOR, [1.0, 5.0], [0.44, 0.38], compound="clozapine"),
    series(_MWM, [0.3, 1.0], [1.35, 1.80], compound="scopolamine"),
    series(_MWM, [0.1, 0.3], [1.40, 1.90], compound="MK-801"),
    series(_MWM, [2.5], [1.55], compound="diazepam"),
    series(_MWM, [1.0], [1.05], compound="donepezil"),
    series(_MWM_PROBE, [0.0], [0.42], compound="vehicle"),
    series(_MWM_PROBE, [0.3, 1.0], [0.33, 0.27], compound="scopolamine"),
    series(_MWM_PROBE, [0.3], [0.28], compound="MK-801"),
)

_WORKING_MEMORY = flatten(
    series(_WM, [0.0], [0.82], compound="vehicle"),
    series(_WM, [0.05, 0.1, 0.3], [0.74, 0.62, 0.48], compound="MK-801",
           note="working memory falls at doses a third of those that raise "
                "locomotion, so the impairment is not a motor artefact"),
    series(_WM, [0.1, 0.3], [0.70, 0.55], compound="scopolamine"),
    series(_WM, [5.0, 20.0], [0.72, 0.58], compound="ketamine"),
    series(_WM, [0.25, 1.0], [0.78, 0.66], compound="haloperidol"),
    series(_WM, [0.5, 2.0], [0.86, 0.74], compound="amphetamine",
           note="improves at 0.5 and impairs at 2 mg/kg on the same measure, "
                "the inverted U that any monotone cognitive model must miss"),
    series(_WM, [0.3, 1.0], [0.86, 0.84], compound="donepezil"),
    series(_WM, [1.0, 3.0], [0.85, 0.80], compound="atomoxetine"),
    series(_WM, [0.05, 0.2], [0.85, 0.78], compound="clonidine"),
)

_ATTENTION = flatten(
    series(_ATTN, [0.0], [0.78], compound="vehicle"),
    series(_ATTN, [0.2, 0.5, 1.5], [0.81, 0.79, 0.68], compound="amphetamine"),
    series(_PREM, [0.2, 0.5, 1.5], [1.35, 1.90, 3.20], compound="amphetamine",
           note="impulsivity rises steeply while accuracy barely moves, so the "
                "two measures must come apart in the model as well"),
    series(_ATTN, [0.5, 2.0], [0.74, 0.66], compound="scopolamine"),
    series(_OMIT, [0.5, 2.0], [1.45, 2.10], compound="scopolamine"),
    series(_ATTN, [1.0, 3.0], [0.80, 0.81], compound="atomoxetine"),
    series(_PREM, [1.0, 3.0], [0.72, 0.55], compound="atomoxetine",
           note="lowers impulsivity, the opposite sign to amphetamine, which "
                "is the pharmacological case for a non-stimulant"),
    series(_ATTN, [1.0, 5.0], [0.79, 0.76], compound="methylphenidate"),
    series(_PREM, [1.0, 5.0], [1.10, 1.60], compound="methylphenidate"),
    series(_ATTN, [0.1, 0.3], [0.70, 0.60], compound="MK-801"),
    series(_OMIT, [0.25, 1.0], [1.60, 2.80], compound="haloperidol",
           note="omissions rise without accuracy falling, which is motor and "
                "motivational rather than attentional"),
    series(_ATTN, [0.25, 1.0], [0.76, 0.74], compound="haloperidol"),
    series(_PREM, [0.5, 2.0], [0.70, 0.50], compound="haloperidol"),
)

_MOTIVATION = flatten(
    series(_PR, [0.5, 1.0], [1.30, 1.55], compound="amphetamine",
           note="breakpoint rises: effort allocation, not motor capacity"),
    series(_PR, [0.1, 0.25, 0.5], [0.82, 0.60, 0.38], compound="haloperidol"),
    series(_PR, [5.0, 20.0], [0.88, 0.65], compound="clozapine"),
    series(_PR, [10.0], [0.92], compound="fluoxetine"),
    series(_PAVLOV, [0.5, 1.0], [1.25, 1.45], compound="amphetamine"),
    series(_PAVLOV, [0.1, 0.25], [0.80, 0.58], compound="haloperidol",
           note="D2 blockade reduces cue-driven approach, the most direct "
                "behavioural read-out of the plasticity rule the model carries"),
    series(_PAVLOV, [0.3], [0.72], compound="SCH-23390"),
    series(_REVERSAL, [0.25, 1.0], [1.30, 1.75], compound="haloperidol"),
    series(_REVERSAL, [0.5, 2.0], [1.20, 1.60], compound="amphetamine"),
    series(_REVERSAL, [1.0, 5.0], [0.90, 0.82], compound="clozapine"),
    series(_REVERSAL, [0.1, 0.3], [1.35, 1.80], compound="MK-801"),
)

OBSERVATIONS = flatten(_ACQUISITION, _WORKING_MEMORY, _ATTENTION, _MOTIVATION)
