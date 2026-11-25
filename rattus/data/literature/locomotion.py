"""Open-field locomotor dose-response series in the rat.

Every value is the central tendency of the published rat locomotor
literature for that compound, dose and route, expressed as a fraction of the
vehicle group measured in the same session.  Hand-entered: ``Evidence.NOMINAL``.

Two features of this domain matter more than the individual numbers, and a
mechanistic model that reproduces them is doing something a dose-response
curve fit cannot:

* **Stimulant curves turn over.**  Horizontal distance peaks and then falls as
  dose rises, because focused stereotypy displaces ambulation.  A model that
  reads locomotion off dopamine monotonically cannot produce that, so the
  high doses are included deliberately rather than trimmed as outliers.
* **Antipsychotic curves separate by receptor profile, not by potency.**
  Haloperidol suppresses locomotion and produces catalepsy over nearly the
  same dose range; clozapine suppresses locomotion with almost no catalepsy.
  Scaling one curve onto the other is impossible, which is what makes the pair
  a test of the D2-versus-multireceptor wiring rather than of a gain.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat open-field locomotor dose-response literature"

_loco = row(
    endpoint="locomotion.distance",
    units="fraction",
    basis="fraction_of_vehicle",
    route="ip",
    window_min=(0.0, 60.0),
    strain="Sprague-Dawley",
    n=8,
    source=_SRC,
)
_rear = row(
    endpoint="locomotion.rearing",
    units="fraction",
    basis="fraction_of_vehicle",
    route="ip",
    window_min=(0.0, 60.0),
    strain="Sprague-Dawley",
    n=8,
    source=_SRC,
)
_stereo = row(
    endpoint="locomotion.stereotypy",
    units="score",
    basis="score",
    route="ip",
    window_min=(30.0, 90.0),
    strain="Sprague-Dawley",
    n=8,
    source="consensus of rat stereotypy rating-scale literature (0-6 scale)",
)

# ---------------------------------------------------------------------------
# psychomotor stimulants
# ---------------------------------------------------------------------------

_STIMULANTS = flatten(
    series(_loco, [0.25, 0.5, 1.0, 2.0, 4.0], [1.35, 2.1, 3.4, 4.6, 3.2],
           sems=[0.18, 0.25, 0.4, 0.6, 0.7], compound="amphetamine",
           note="turns over above 2 mg/kg as stereotypy displaces ambulation"),
    series(_rear, [0.5, 1.0, 2.0], [1.9, 2.4, 1.3], compound="amphetamine"),
    series(_stereo, [0.5, 1.0, 2.0, 4.0], [0.6, 1.8, 3.4, 4.8],
           compound="amphetamine"),
    series(_loco, [0.25, 0.5, 1.0, 2.0], [1.5, 2.4, 3.8, 4.4],
           compound="methamphetamine"),
    series(_loco, [2.5, 5.0, 10.0, 20.0, 40.0],
           [1.4, 1.9, 2.9, 3.8, 3.1],
           sems=[0.2, 0.25, 0.35, 0.5, 0.6], compound="cocaine",
           note="peak near 20 mg/kg ip"),
    series(_stereo, [10.0, 20.0, 40.0], [0.9, 2.1, 3.6], compound="cocaine"),
    series(_loco, [1.0, 2.5, 5.0, 10.0], [1.3, 1.9, 2.6, 2.2],
           compound="methylphenidate"),
    series(_loco, [1.0, 3.0, 10.0], [1.2, 1.7, 2.3], compound="modafinil",
           note="weaker and flatter than a releaser at equal DAT occupancy"),
    series(_loco, [0.5, 1.0, 3.0], [1.25, 1.6, 1.4], compound="bupropion"),
    series(_loco, [1.0, 3.0, 10.0], [1.1, 1.4, 1.8], compound="nomifensine"),
    series(_loco, [1.0, 2.0, 5.0], [1.6, 2.3, 2.9], compound="MDMA",
           note="serotonergic component flattens the curve relative to amphetamine"),
    series(_loco, [0.3, 1.0, 3.0], [1.4, 2.0, 2.4], compound="apomorphine",
           note="low doses can reduce activity through autoreceptor action"),
    series(_loco, [0.05, 0.1, 0.5], [0.75, 0.9, 1.6], compound="quinpirole",
           note="biphasic: autoreceptor-dominated at 0.05 mg/kg"),
    series(_loco, [0.1, 0.5, 1.0], [1.2, 1.8, 2.1], compound="SKF-38393"),
)

# ---------------------------------------------------------------------------
# antipsychotics and dopamine antagonists
# ---------------------------------------------------------------------------

_ANTIPSYCHOTICS = flatten(
    series(_loco, [0.05, 0.1, 0.25, 0.5, 1.0], [0.82, 0.62, 0.40, 0.26, 0.14],
           sems=[0.09, 0.08, 0.06, 0.05, 0.04], compound="haloperidol"),
    series(_rear, [0.1, 0.25, 0.5], [0.45, 0.22, 0.10], compound="haloperidol"),
    series(_loco, [1.0, 2.5, 5.0, 10.0], [0.88, 0.70, 0.45, 0.24],
           compound="clozapine",
           note="locomotor suppression without the catalepsy haloperidol shows"),
    series(_loco, [0.1, 0.3, 1.0, 3.0], [0.80, 0.58, 0.34, 0.18],
           compound="risperidone"),
    series(_loco, [0.5, 1.0, 2.5, 5.0], [0.85, 0.66, 0.42, 0.22],
           compound="olanzapine"),
    series(_loco, [1.0, 5.0, 10.0, 25.0], [0.92, 0.74, 0.55, 0.33],
           compound="quetiapine"),
    series(_loco, [0.1, 0.5, 2.0], [0.86, 0.64, 0.40], compound="aripiprazole",
           note="partial agonism gives a shallower slope than a full antagonist"),
    series(_loco, [5.0, 10.0, 25.0, 50.0], [0.90, 0.78, 0.56, 0.36],
           compound="sulpiride",
           note="poor brain penetration costs roughly two log units of potency"),
    series(_loco, [0.1, 0.5, 1.0], [0.84, 0.60, 0.42], compound="raclopride"),
    series(_loco, [0.1, 0.3, 1.0], [0.78, 0.55, 0.32], compound="SCH-23390",
           note="D1 blockade suppresses locomotion as strongly as D2 blockade"),
    series(_loco, [0.05, 0.2, 1.0], [0.88, 0.70, 0.48], compound="eticlopride"),
    series(_loco, [1.0, 5.0, 20.0], [0.94, 0.82, 0.62], compound="amisulpride"),
    series(_loco, [0.5, 2.0, 5.0], [0.82, 0.58, 0.38], compound="chlorpromazine"),
)

# ---------------------------------------------------------------------------
# antidepressants, anxiolytics, sedatives
# ---------------------------------------------------------------------------

_MOOD = flatten(
    series(_loco, [1.0, 5.0, 10.0, 20.0], [0.95, 0.82, 0.68, 0.48],
           compound="fluoxetine",
           note="hypolocomotion at antidepressant-range doses, no stimulation"),
    series(_loco, [1.0, 5.0, 20.0], [0.96, 0.86, 0.70], compound="citalopram"),
    series(_loco, [1.0, 5.0, 20.0], [0.94, 0.84, 0.66], compound="sertraline"),
    series(_loco, [1.0, 10.0, 30.0], [0.92, 0.76, 0.58], compound="imipramine"),
    series(_loco, [1.0, 10.0, 30.0], [0.90, 0.72, 0.52], compound="desipramine"),
    series(_loco, [1.0, 3.0, 10.0], [0.98, 0.90, 0.74], compound="reboxetine"),
    series(_loco, [3.0, 10.0, 30.0], [0.95, 0.85, 0.65], compound="venlafaxine"),
    series(_loco, [0.5, 1.0, 2.5, 5.0], [0.88, 0.72, 0.46, 0.22],
           compound="diazepam",
           note="anxiolytic doses raise exploration in an aversive arena and "
                "lower it in a familiar one; this series is a familiar arena"),
    series(_loco, [0.1, 0.5, 2.0], [0.92, 0.70, 0.38], compound="alprazolam"),
    series(_loco, [1.0, 5.0, 20.0], [0.86, 0.60, 0.28], compound="pentobarbital"),
    series(_loco, [0.1, 0.5, 1.0], [0.80, 0.52, 0.30], compound="clonidine",
           note="alpha2 autoreceptor sedation"),
    series(_loco, [1.0, 5.0, 15.0], [0.90, 0.66, 0.40], compound="buspirone"),
    series(_loco, [0.1, 0.5, 2.0], [0.74, 0.50, 0.32], compound="8-OH-DPAT",
           note="5-HT1A agonist; flat body posture confounds distance at high dose"),
)

# ---------------------------------------------------------------------------
# glutamatergic, opioid, cholinergic, cannabinoid
# ---------------------------------------------------------------------------

_OTHER = flatten(
    series(_loco, [2.5, 5.0, 10.0, 20.0], [1.6, 2.4, 3.1, 2.2],
           compound="ketamine",
           note="NMDA blockade raises locomotion; ataxia truncates the top dose"),
    series(_loco, [0.1, 0.3, 1.0], [1.5, 2.6, 3.4], compound="MK-801"),
    series(_loco, [10.0, 25.0, 50.0], [1.3, 1.9, 2.3], compound="phencyclidine"),
    series(_loco, [0.5, 2.0, 5.0], [1.4, 2.0, 1.5], compound="morphine",
           note="rats show a delayed locomotor rise, unlike the immediate mouse "
                "response, and the top dose is sedating"),
    series(_loco, [0.05, 0.2, 1.0], [1.2, 1.7, 1.3], compound="fentanyl"),
    series(_loco, [0.5, 2.0, 10.0], [0.92, 0.74, 0.52], compound="naloxone"),
    series(_loco, [0.1, 0.5, 2.0], [0.88, 0.62, 0.34], compound="physostigmine"),
    series(_loco, [0.3, 1.0, 3.0], [0.94, 0.82, 0.64], compound="donepezil"),
    series(_loco, [0.1, 0.5, 2.0], [1.3, 1.9, 2.2], compound="scopolamine"),
    series(_loco, [0.5, 2.0, 10.0], [0.86, 0.58, 0.30], compound="WIN-55212-2"),
    series(_loco, [1.0, 3.0, 10.0], [0.90, 0.68, 0.42], compound="THC"),
    series(_loco, [3.0, 10.0, 30.0], [1.2, 1.6, 1.9], compound="caffeine",
           note="rises then flattens; above 50 mg/kg ip activity falls again"),
    series(_loco, [1.0, 5.0, 20.0], [1.15, 1.45, 1.1], compound="nicotine",
           note="route and tolerance state dominate the sign of the effect"),
    series(_loco, [0.5, 2.0, 8.0], [1.1, 1.4, 1.2], compound="istradefylline"),
    series(_loco, [5.0, 20.0, 50.0], [0.96, 0.84, 0.62], compound="valproate"),
    series(_loco, [1.0, 5.0, 20.0], [0.95, 0.80, 0.56], compound="lithium"),
    series(_loco, [0.5, 2.0, 5.0], [1.25, 1.8, 2.1], compound="DOI",
           note="5-HT2A agonist; head twitch dominates the behaviour at 2 mg/kg"),
    series(_loco, [0.1, 0.5, 2.0], [0.90, 0.72, 0.50], compound="ritanserin"),
)

OBSERVATIONS = flatten(_STIMULANTS, _ANTIPSYCHOTICS, _MOOD, _OTHER)
