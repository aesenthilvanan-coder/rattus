"""In vivo receptor occupancy against dose, in the rat.

Occupancy is the single most diagnostic number in the whole corpus, because it
sits between exposure and effect and is measured directly.  A model can match
a behavioural curve with the wrong occupancy and a compensating gain; it
cannot match occupancy *and* behaviour with the wrong exposure.

The dose at which a compound reaches 50% striatal D2 occupancy is also the
cleanest possible test of the disposition model, because it folds together
plasma exposure, unbound fraction, brain penetration and affinity, and the
answer is a single number per compound.  Where the model's ED50 is right and
its behavioural effect is wrong, the error is downstream; where the ED50 is
wrong, nothing downstream can be interpreted.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = ("consensus of rat ex vivo and PET receptor-occupancy literature, "
        "striatal or cortical homogenate displacement unless noted")


def _occ(target: str, region: str, window=(30.0, 90.0), route="sc"):
    return row(
        endpoint=f"occupancy.{target}",
        units="fraction",
        basis="absolute",
        region=region,
        route=route,
        window_min=window,
        strain="Sprague-Dawley",
        n=4,
        source=_SRC,
    )


_D2_STR = _occ("D2", "dorsal_striatum")
_D1_STR = _occ("D1", "dorsal_striatum")
_5HT2A_CTX = _occ("5HT2A", "prefrontal_cortex")
_5HT1A_CTX = _occ("5HT1A", "prefrontal_cortex")
_SERT_CTX = _occ("SERT", "prefrontal_cortex")
_DAT_STR = _occ("DAT", "dorsal_striatum")
_NET_CTX = _occ("NET", "prefrontal_cortex")
_M1_CTX = _occ("M1", "prefrontal_cortex")
_H1_CTX = _occ("H1", "prefrontal_cortex")
_MOR_STR = _occ("MOR", "dorsal_striatum")

# ---------------------------------------------------------------------------
# D2: the reference series
# ---------------------------------------------------------------------------

_D2 = flatten(
    series(_D2_STR, [0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
           [0.22, 0.38, 0.58, 0.76, 0.86, 0.92],
           sems=[0.05, 0.06, 0.06, 0.05, 0.04, 0.03], compound="haloperidol",
           note="50% near 0.08 mg/kg sc; catalepsy appears above about 0.7"),
    series(_D2_STR, [1.0, 5.0, 10.0, 20.0, 40.0],
           [0.10, 0.28, 0.42, 0.58, 0.70], compound="clozapine",
           note="never exceeds about 0.7 at tolerated doses, which is the "
                "pharmacological statement of its clinical profile"),
    series(_D2_STR, [0.1, 0.3, 1.0, 3.0], [0.30, 0.52, 0.74, 0.88],
           compound="risperidone"),
    series(_D2_STR, [0.5, 1.0, 5.0, 10.0], [0.26, 0.40, 0.70, 0.82],
           compound="olanzapine"),
    series(_D2_STR, [5.0, 10.0, 25.0], [0.18, 0.30, 0.48], compound="quetiapine"),
    series(_D2_STR, [0.1, 0.5, 2.0], [0.34, 0.62, 0.84], compound="aripiprazole"),
    series(_D2_STR, [5.0, 20.0, 50.0, 100.0], [0.16, 0.38, 0.58, 0.72],
           compound="sulpiride",
           note="the dose needed is a hundred times haloperidol's at similar "
                "affinity, which is a barrier statement, not a receptor one"),
    series(_D2_STR, [0.1, 0.5, 2.0], [0.42, 0.72, 0.90], compound="raclopride"),
    series(_D2_STR, [0.05, 0.2, 1.0], [0.36, 0.66, 0.88], compound="eticlopride"),
    series(_D2_STR, [1.0, 5.0, 20.0], [0.20, 0.44, 0.68], compound="amisulpride"),
    series(_D2_STR, [0.5, 2.0, 5.0], [0.34, 0.62, 0.78], compound="chlorpromazine"),
)

# ---------------------------------------------------------------------------
# the rest of the profile
# ---------------------------------------------------------------------------

_OTHER = flatten(
    series(_D1_STR, [0.1, 0.3, 1.0], [0.40, 0.65, 0.85], compound="SCH-23390"),
    series(_D1_STR, [0.5, 2.0], [0.08, 0.20], compound="haloperidol",
           note="minimal D1 occupancy at D2-saturating doses: the selectivity "
                "the model must reproduce"),
    series(_D1_STR, [10.0, 40.0], [0.25, 0.45], compound="clozapine"),
    series(_5HT2A_CTX, [0.1, 0.5, 2.0], [0.45, 0.75, 0.92],
           compound="risperidone",
           note="5-HT2A occupancy exceeds D2 at every dose, the defining "
                "feature of the second-generation profile"),
    series(_5HT2A_CTX, [1.0, 5.0, 20.0], [0.35, 0.68, 0.88], compound="clozapine"),
    series(_5HT2A_CTX, [0.5, 2.0], [0.55, 0.82], compound="olanzapine"),
    series(_5HT2A_CTX, [0.5, 2.0], [0.08, 0.22], compound="haloperidol"),
    series(_5HT2A_CTX, [0.1, 0.5, 2.0], [0.50, 0.80, 0.94], compound="ritanserin"),
    series(_5HT1A_CTX, [0.1, 0.5], [0.52, 0.80], compound="8-OH-DPAT"),
    series(_5HT1A_CTX, [1.0, 5.0], [0.40, 0.72], compound="buspirone"),
    series(_5HT1A_CTX, [1.0, 5.0], [0.48, 0.78], compound="WAY-100635"),
    series(_SERT_CTX, [1.0, 5.0, 10.0, 20.0], [0.35, 0.68, 0.82, 0.90],
           compound="fluoxetine"),
    series(_SERT_CTX, [1.0, 5.0, 20.0], [0.42, 0.72, 0.88], compound="citalopram"),
    series(_SERT_CTX, [1.0, 5.0], [0.45, 0.75], compound="sertraline"),
    series(_SERT_CTX, [1.0, 3.0], [0.50, 0.76], compound="paroxetine"),
    series(_DAT_STR, [0.5, 1.0, 2.0], [0.30, 0.48, 0.66], compound="amphetamine",
           note="a releaser occupies modestly while producing large efflux: "
                "occupancy and effect part company here"),
    series(_DAT_STR, [5.0, 10.0, 20.0, 40.0], [0.30, 0.48, 0.66, 0.78],
           compound="cocaine"),
    series(_DAT_STR, [1.0, 5.0, 10.0], [0.35, 0.62, 0.74],
           compound="methylphenidate"),
    series(_DAT_STR, [1.0, 3.0, 10.0], [0.45, 0.68, 0.84], compound="GBR-12909"),
    series(_DAT_STR, [10.0, 30.0], [0.25, 0.45], compound="modafinil",
           note="about half the behavioural effect of cocaine at matched DAT "
                "occupancy, which rules out occupancy alone as the driver"),
    series(_NET_CTX, [1.0, 3.0], [0.55, 0.80], compound="reboxetine"),
    series(_NET_CTX, [1.0, 3.0], [0.60, 0.85], compound="atomoxetine"),
    series(_NET_CTX, [1.0, 2.0], [0.40, 0.58], compound="amphetamine"),
    series(_M1_CTX, [0.1, 0.5, 2.0], [0.40, 0.72, 0.90], compound="scopolamine"),
    series(_M1_CTX, [10.0, 40.0], [0.45, 0.70], compound="clozapine",
           note="muscarinic occupancy at therapeutic-range doses is why "
                "clozapine's cholinergic signature differs from haloperidol's"),
    series(_H1_CTX, [1.0, 5.0], [0.55, 0.82], compound="olanzapine"),
    series(_H1_CTX, [5.0, 20.0], [0.62, 0.88], compound="clozapine"),
    series(_MOR_STR, [1.0, 5.0, 10.0], [0.25, 0.55, 0.72], compound="morphine"),
    series(_MOR_STR, [0.02, 0.1], [0.35, 0.70], compound="fentanyl"),
    series(_MOR_STR, [0.5, 2.0], [0.45, 0.80], compound="naloxone"),
)

OBSERVATIONS = flatten(_D2, _OTHER)
