"""Motor function: catalepsy, rotarod, grip, gait and tremor.

The pair that carries the most information is catalepsy against locomotion.
Haloperidol suppresses locomotion and produces catalepsy at almost the same
doses; clozapine suppresses locomotion just as effectively and produces
essentially no catalepsy.  No monotone function of "dopamine blockade" can
give both, so the dissociation is a direct test of whether the striatal
pathway representation is doing real work: catalepsy follows indirect-pathway
dominance, which anticholinergic and 5-HT2A actions oppose, while locomotor
suppression follows total striatal output.

Gait is included because the model carries actual limb mechanics, and stride
length and frequency are the only endpoints in the corpus that the
biomechanics engine can be scored against directly.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat motor-assay literature"


def _m(measure: str, units: str, basis: str, window=(30.0, 90.0), route="ip",
       **kw):
    return row(endpoint=f"motor.{measure}", units=units, basis=basis,
               route=route, window_min=window, strain="Sprague-Dawley",
               n=8, source=_SRC, **kw)


_CAT = _m("catalepsy_latency", "s", "latency_s",
          conditions=("horizontal bar 9 cm", "180 s cutoff"))
_CAT_FRAC = _m("catalepsy_fraction", "fraction", "fraction_responding",
               conditions=("bar descent latency > 30 s",))
_ROTAROD = _m("rotarod_latency", "fraction", "fraction_of_vehicle",
              conditions=("accelerating 4-40 rpm over 300 s",))
_GRIP = _m("grip_strength", "fraction", "fraction_of_vehicle")
_STRIDE = _m("stride_length", "fraction", "fraction_of_vehicle",
             conditions=("treadmill 20 cm/s", "ink-print or video gait"))
_CADENCE = _m("stride_frequency", "fraction", "fraction_of_vehicle",
              conditions=("treadmill 20 cm/s",))
_TREMOR = _m("tremor", "score", "score")
_ROT = _m("contralateral_rotation", "counts/60min", "absolute",
          window=(0.0, 60.0),
          conditions=("unilateral 6-OHDA medial forebrain bundle lesion",))

_CATALEPSY = flatten(
    series(_CAT, [0.1, 0.25, 0.5, 1.0, 2.0], [4.0, 12.0, 45.0, 110.0, 165.0],
           sems=[2.0, 5.0, 14.0, 25.0, 15.0], compound="haloperidol",
           note="catalepsy appears above about 70% striatal D2 occupancy and "
                "is near ceiling by 2 mg/kg"),
    series(_CAT_FRAC, [0.25, 0.5, 1.0], [0.25, 0.63, 0.88],
           compound="haloperidol"),
    series(_CAT, [5.0, 10.0, 20.0, 40.0], [3.0, 5.0, 9.0, 18.0],
           compound="clozapine",
           note="no catalepsy at doses that abolish locomotion: the "
                "dissociation that defines the atypical profile"),
    series(_CAT_FRAC, [10.0, 40.0], [0.0, 0.13], compound="clozapine"),
    series(_CAT, [0.3, 1.0, 3.0], [8.0, 30.0, 85.0], compound="risperidone"),
    series(_CAT, [1.0, 5.0, 10.0], [5.0, 20.0, 55.0], compound="olanzapine"),
    series(_CAT, [10.0, 25.0], [4.0, 10.0], compound="quetiapine"),
    series(_CAT, [1.0, 5.0], [6.0, 22.0], compound="aripiprazole"),
    series(_CAT, [25.0, 50.0, 100.0], [7.0, 25.0, 70.0], compound="sulpiride"),
    series(_CAT, [0.5, 2.0], [20.0, 75.0], compound="raclopride"),
    series(_CAT, [0.3, 1.0], [15.0, 50.0], compound="SCH-23390",
           note="D1 blockade is cataleptogenic too, so catalepsy is not a "
                "D2-specific read-out"),
    series(_CAT, [2.0, 5.0], [15.0, 48.0], compound="chlorpromazine"),
    series(_CAT, [0.5, 2.0], [6.0, 3.0], compound="scopolamine",
           note="an antimuscarinic reduces catalepsy, which is the "
                "anticholinergic term that protects clozapine"),
    series(_CAT, [0.1, 0.5], [30.0, 70.0], compound="physostigmine"),
)

_PERFORMANCE = flatten(
    series(_ROTAROD, [0.1, 0.5, 1.0], [0.85, 0.52, 0.28], compound="haloperidol"),
    series(_ROTAROD, [5.0, 20.0], [0.80, 0.45], compound="clozapine"),
    series(_ROTAROD, [1.0, 2.5, 5.0], [0.78, 0.50, 0.25], compound="diazepam",
           note="the standard positive control for motor impairment"),
    series(_ROTAROD, [5.0, 20.0], [0.70, 0.35], compound="pentobarbital"),
    series(_ROTAROD, [10.0, 20.0], [0.65, 0.40], compound="ketamine"),
    series(_ROTAROD, [1.0, 2.0], [1.05, 0.95], compound="amphetamine",
           note="unimpaired at locomotor-stimulant doses, which separates "
                "stimulation from ataxia"),
    series(_ROTAROD, [10.0, 20.0], [0.95, 0.88], compound="fluoxetine"),
    series(_ROTAROD, [1.0, 5.0], [0.82, 0.55], compound="THC"),
    series(_GRIP, [0.5, 1.0], [0.80, 0.62], compound="haloperidol"),
    series(_GRIP, [2.5, 5.0], [0.75, 0.55], compound="diazepam"),
    series(_GRIP, [1.0], [1.02], compound="amphetamine"),
    series(_STRIDE, [0.25, 0.5, 1.0], [0.88, 0.76, 0.62],
           compound="haloperidol",
           note="shortened stride at constant treadmill speed, so cadence must "
                "rise to compensate: a mechanical constraint the limb model "
                "either satisfies or does not"),
    series(_CADENCE, [0.25, 0.5], [1.08, 1.18], compound="haloperidol"),
    series(_STRIDE, [1.0, 2.0], [1.06, 1.12], compound="amphetamine"),
    series(_CADENCE, [1.0, 2.0], [1.15, 1.30], compound="amphetamine"),
    series(_STRIDE, [5.0, 20.0], [0.90, 0.78], compound="clozapine"),
    series(_STRIDE, [2.5, 5.0], [0.85, 0.70], compound="diazepam"),
    series(_TREMOR, [0.1, 0.5], [1.8, 3.2], compound="physostigmine",
           note="cholinergic tremor; the sign is distinct from the "
                "parkinsonian tremor a D2 antagonist produces"),
    series(_TREMOR, [0.5, 2.0], [1.2, 2.4], compound="haloperidol"),
    series(_TREMOR, [10.0, 30.0], [0.8, 1.6], compound="caffeine"),
    series(_TREMOR, [0.1, 0.5], [1.0, 2.0], compound="harmaline"),
)

_LESION = flatten(
    series(_ROT, [0.5, 1.0, 2.0], [85.0, 180.0, 310.0], compound="apomorphine",
           note="in a unilaterally lesioned rat, a direct agonist drives "
                "rotation away from the lesion through supersensitive "
                "receptors; a releaser cannot, because it needs intact "
                "terminals, and that asymmetry is a strong mechanistic test"),
    series(_ROT, [1.0, 2.0], [12.0, 20.0], compound="amphetamine",
           note="ipsiversive and far weaker: the releaser needs the terminals "
                "the lesion removed"),
    series(_ROT, [0.1, 0.5], [60.0, 150.0], compound="quinpirole"),
    series(_ROT, [1.0, 5.0], [40.0, 110.0], compound="SKF-38393"),
    series(_ROT, [6.0, 25.0], [95.0, 240.0], compound="L-DOPA"),
)

OBSERVATIONS = flatten(_CATALEPSY, _PERFORMANCE, _LESION)
