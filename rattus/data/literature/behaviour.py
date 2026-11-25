"""Discrete behavioural signs and the standard rat test batteries.

The signs in this module are chosen for one property: each is close to
*pathognomonic* for a receptor.  Head twitch means 5-HT2A agonism.  Wet dog
shakes mean 5-HT2A or opioid withdrawal.  Yawning means D3 agonism.  Flat body
posture and forepaw treading mean 5-HT1A agonism.  Catalepsy means striatal D2
blockade above about 70% occupancy.  Penile grooming means 5-HT2C.  Because
each maps to a receptor rather than to a transmitter, they collectively test
whether the model's receptor-level resolution is real or decorative: a model
that tracks only "serotonin" cannot produce head twitch from DOI while not
producing it from fluoxetine, which raises serotonin far more.

The test batteries are included with their confounds stated, because they are
the endpoints most often reported without them.  Prepulse inhibition is
meaningless without the startle amplitude it was computed from; forced-swim
immobility is confounded by any drug that changes locomotion; elevated-plus-maze
entries are confounded by the same.  Where a battery has a locomotor confound,
the locomotor endpoint is in the corpus for the same compound and dose, so the
scorecard can be asked whether the model reproduces the dissociation rather
than only the headline number.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat behavioural pharmacology literature"


def _b(measure: str, units: str, basis: str, window=(0.0, 60.0), route="ip",
       **kw):
    return row(endpoint=f"behaviour.{measure}", units=units, basis=basis,
               route=route, window_min=window, strain="Sprague-Dawley",
               n=8, source=_SRC, **kw)


_HTR = _b("head_twitch", "counts/30min", "absolute", window=(0.0, 30.0))
_WDS = _b("wet_dog_shake", "counts/30min", "absolute", window=(0.0, 30.0))
_YAWN = _b("yawn", "counts/30min", "absolute", window=(0.0, 30.0))
_FBP = _b("flat_body_posture", "score", "score", window=(10.0, 40.0))
_TREAD = _b("forepaw_treading", "score", "score", window=(10.0, 40.0))
_GROOM = _b("grooming", "fraction", "fraction_of_vehicle")
_PPI = _b("prepulse_inhibition", "fraction", "absolute", window=(10.0, 40.0),
          conditions=("77 dB prepulse", "120 dB pulse", "100 ms interval"))
_STARTLE = _b("startle_amplitude", "fraction", "fraction_of_vehicle",
              window=(10.0, 40.0))
_EPM = _b("open_arm_time", "fraction", "absolute", window=(20.0, 25.0),
          conditions=("5 min test", "elevated plus maze", "300 lux"))
_FST = _b("immobility_time", "s", "absolute", window=(30.0, 35.0),
          conditions=("5 min swim", "day 2 of a 2-day protocol", "25 C water"))
_SOCIAL = _b("social_interaction", "fraction", "fraction_of_vehicle",
             window=(0.0, 10.0),
             conditions=("unfamiliar weight-matched partner", "low light"))
_FREEZE = _b("freezing", "fraction", "absolute", window=(0.0, 5.0),
             conditions=("contextual fear retrieval, 24 h after conditioning",))
_SELFADMIN = _b("self_administration", "fraction", "fraction_of_vehicle",
                window=(0.0, 120.0), route="iv",
                conditions=("fixed ratio 1", "2 h session"))

_HALLUCINOGEN_SIGNS = flatten(
    series(_HTR, [0.1, 0.25, 0.5, 1.0, 2.5], [8.0, 22.0, 38.0, 52.0, 45.0],
           sems=[3.0, 5.0, 7.0, 9.0, 10.0], compound="DOI",
           note="the standard 5-HT2A agonist signature; turns over at the top "
                "dose through 5-HT2C and autoreceptor recruitment"),
    series(_HTR, [0.1, 0.5], [12.0, 30.0], compound="psilocin"),
    series(_HTR, [0.05, 0.2], [15.0, 35.0], compound="LSD"),
    series(_HTR, [10.0, 20.0], [2.0, 3.0], compound="fluoxetine",
           note="raises serotonin an order of magnitude and produces almost no "
                "head twitch, because the sign needs direct 5-HT2A agonism"),
    series(_HTR, [1.0, 2.0], [1.0, 2.0], compound="amphetamine"),
    series(_HTR, [5.0, 10.0], [4.0, 7.0], compound="MDMA"),
    series(_HTR, [0.5, 2.0], [1.0, 1.0], compound="ritanserin",
           note="a 5-HT2A antagonist produces none and blocks DOI's"),
    series(_WDS, [0.5, 2.0], [14.0, 26.0], compound="DOI"),
    series(_WDS, [1.0, 5.0], [6.0, 12.0], compound="MDMA"),
    series(_WDS, [10.0], [4.0], compound="fluoxetine"),
    series(_YAWN, [0.03, 0.1, 0.3], [9.0, 18.0, 11.0], compound="quinpirole",
           note="D3-mediated and biphasic: postsynaptic D2 action suppresses "
                "the yawn the autoreceptor action produced"),
    series(_YAWN, [0.1, 0.5], [12.0, 20.0], compound="apomorphine"),
    series(_YAWN, [0.1, 0.5], [1.0, 0.0], compound="physostigmine"),
    series(_FBP, [0.1, 0.5, 2.0], [1.4, 2.6, 3.4], compound="8-OH-DPAT",
           note="with forepaw treading, the defining 5-HT1A syndrome"),
    series(_TREAD, [0.1, 0.5, 2.0], [1.2, 2.4, 3.2], compound="8-OH-DPAT"),
    series(_FBP, [5.0, 15.0], [0.8, 1.6], compound="buspirone"),
    series(_GROOM, [0.5, 2.0], [2.2, 3.4], compound="DOI"),
    series(_GROOM, [1.0, 2.0], [2.8, 4.2], compound="amphetamine"),
    series(_GROOM, [0.25, 1.0], [0.55, 0.30], compound="haloperidol"),
)

_SENSORIMOTOR_GATING = flatten(
    series(_PPI, [0.0], [0.62], compound="vehicle",
           note="the untreated value; every drug row below is read against it"),
    series(_PPI, [0.5, 1.0, 2.0], [0.48, 0.34, 0.22], compound="amphetamine",
           note="PPI disruption is the standard dopaminergic model of a gating "
                "deficit and is reversed by antipsychotics"),
    series(_STARTLE, [1.0, 2.0], [1.15, 1.25], compound="amphetamine",
           note="startle amplitude *rises* while PPI falls, which is what makes "
                "the PPI change interpretable rather than an amplitude artefact"),
    series(_PPI, [0.1, 0.3], [0.40, 0.26], compound="MK-801"),
    series(_PPI, [5.0, 20.0], [0.45, 0.30], compound="ketamine"),
    series(_PPI, [0.5, 2.0], [0.44, 0.30], compound="DOI"),
    series(_PPI, [0.1, 0.5], [0.64, 0.66], compound="haloperidol",
           note="little effect on its own in a normal animal, which is why the "
                "assay is run as a reversal rather than as a main effect"),
    series(_PPI, [1.0, 5.0], [0.63, 0.65], compound="clozapine"),
    series(_STARTLE, [0.25, 1.0], [0.82, 0.60], compound="haloperidol"),
    series(_STARTLE, [5.0, 20.0], [0.78, 0.55], compound="clozapine"),
    series(_STARTLE, [1.0, 5.0], [0.70, 0.45], compound="diazepam"),
)

_AFFECT = flatten(
    series(_EPM, [0.0], [0.22], compound="vehicle"),
    series(_EPM, [0.5, 1.0, 2.5], [0.34, 0.44, 0.38], compound="diazepam",
           note="turns over as sedation takes over from anxiolysis, and the "
                "locomotor row for the same doses is what distinguishes them"),
    series(_EPM, [0.1, 0.5], [0.30, 0.38], compound="alprazolam"),
    series(_EPM, [5.0, 15.0], [0.26, 0.31], compound="buspirone",
           note="a weaker and slower effect than a benzodiazepine, which is the "
                "pharmacological fact behind its clinical profile"),
    series(_EPM, [0.5, 2.0], [0.14, 0.08], compound="yohimbine"),
    series(_EPM, [1.0, 2.0], [0.16, 0.11], compound="amphetamine",
           note="stimulants reduce open-arm time while increasing total "
                "activity: the ratio and the raw count disagree, deliberately"),
    series(_EPM, [10.0, 20.0], [0.19, 0.16], compound="fluoxetine",
           note="acute SSRI is anxiogenic in the rat; the anxiolytic effect "
                "requires repeated dosing, which this corpus does not cover"),
    series(_EPM, [0.5, 2.0], [0.17, 0.12], compound="DOI"),
    series(_FST, [0.0], [185.0], compound="vehicle"),
    series(_FST, [10.0, 20.0], [130.0, 105.0], compound="imipramine"),
    series(_FST, [10.0, 30.0], [140.0, 115.0], compound="desipramine"),
    series(_FST, [10.0, 20.0], [150.0, 128.0], compound="fluoxetine"),
    series(_FST, [1.0, 2.0], [120.0, 95.0], compound="amphetamine",
           note="a false positive: the immobility fall is locomotor, and the "
                "corpus carries the locomotor row that proves it"),
    series(_FST, [5.0, 20.0], [135.0, 110.0], compound="ketamine"),
    series(_FST, [0.25, 0.5], [215.0, 240.0], compound="haloperidol",
           note="immobility rises, which is motor, not affective"),
    series(_SOCIAL, [0.5, 2.0], [1.30, 1.45], compound="diazepam"),
    series(_SOCIAL, [5.0, 10.0], [1.55, 1.80], compound="MDMA"),
    series(_SOCIAL, [0.5, 2.0], [0.70, 0.52], compound="yohimbine"),
    series(_SOCIAL, [1.0], [0.75], compound="amphetamine"),
    series(_SOCIAL, [0.25], [0.60], compound="haloperidol"),
    series(_FREEZE, [0.0], [0.55], compound="vehicle"),
    series(_FREEZE, [1.0, 2.5], [0.38, 0.26], compound="diazepam"),
    series(_FREEZE, [0.1, 0.3], [0.30, 0.18], compound="MK-801"),
    series(_FREEZE, [0.5, 2.0], [0.68, 0.76], compound="yohimbine"),
)

_REINFORCEMENT = flatten(
    series(_SELFADMIN, [0.05, 0.1, 0.25], [1.0, 1.6, 1.3],
           compound="cocaine",
           note="unit dose in mg/kg/infusion; the inverted-U is the standard "
                "finding and is a property of the reinforcement schedule, not "
                "of the pharmacology alone"),
    series(_SELFADMIN, [0.01, 0.03], [1.2, 1.5], compound="amphetamine"),
    series(_SELFADMIN, [0.03, 0.1], [1.1, 1.4], compound="morphine"),
    series(_SELFADMIN, [0.01, 0.03], [1.1, 1.2], compound="nicotine"),
    series(_SELFADMIN, [0.25, 1.0], [0.95, 1.0], compound="fluoxetine",
           note="not self-administered, which is the negative control that "
                "stops a model from predicting reinforcement from any "
                "monoamine elevation"),
)

OBSERVATIONS = flatten(_HALLUCINOGEN_SIGNS, _SENSORIMOTOR_GATING, _AFFECT,
                       _REINFORCEMENT)
