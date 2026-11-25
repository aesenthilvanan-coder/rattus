"""Microdialysis dose-response series: extracellular transmitter in the awake rat.

This is the domain where a mechanistic model earns its keep or does not,
because the measurement sits directly on top of the quantity the transmitter
engine integrates.  There is nowhere to hide a fitted behavioural gain.

Values are peak percent of the animal's own pre-drug baseline, over the stated
window, in the stated region.  Hand-entered consensus: ``Evidence.NOMINAL``.

Three contrasts in here are structural rather than quantitative, and they are
the ones worth failing on:

* **Releaser versus blocker.**  Amphetamine's striatal dopamine rise is several
  times a blocker's at matched DAT occupancy, because carrier-mediated efflux
  adds a term that uptake inhibition does not have.  Any model that treats
  both as "DAT inhibition" collapses this.
* **Region beats dose.**  Methylphenidate and amphetamine raise prefrontal
  dopamine far more, relative to baseline, than striatal dopamine, because
  cortical dopamine is cleared largely by NET.  A model wired with DAT
  everywhere predicts the opposite ordering.
* **Selectivity survives to the synapse.**  Fluoxetine moves serotonin an
  order of magnitude and leaves dopamine within noise; cocaine moves all three
  modestly.  The two cannot be distinguished by potency, only by profile.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of awake-rat microdialysis dose-response literature"


def _d(transmitter: str, region: str, window=(0.0, 120.0), route="ip"):
    return row(
        endpoint=f"dialysis.{transmitter}",
        units="percent",
        basis="percent_of_baseline",
        region=region,
        route=route,
        window_min=window,
        strain="Sprague-Dawley",
        n=6,
        source=_SRC,
        note="peak of the post-dose series, no-net-flux uncorrected",
    )


_DA_STR = _d("dopamine", "dorsal_striatum")
_DA_NAC = _d("dopamine", "nucleus_accumbens")
_DA_PFC = _d("dopamine", "prefrontal_cortex")
_HT_PFC = _d("serotonin", "prefrontal_cortex")
_HT_HIP = _d("serotonin", "hippocampus")
_NE_PFC = _d("noradrenaline", "prefrontal_cortex")
_NE_HIP = _d("noradrenaline", "hippocampus")
_ACH_PFC = _d("acetylcholine", "prefrontal_cortex")
_ACH_HIP = _d("acetylcholine", "hippocampus")
_GLU_PFC = _d("glutamate", "prefrontal_cortex")
_HIS_PFC = _d("histamine", "prefrontal_cortex")

# ---------------------------------------------------------------------------
# releasers: carrier-mediated efflux on top of uptake block
# ---------------------------------------------------------------------------

_RELEASERS = flatten(
    series(_DA_STR, [0.25, 0.5, 1.0, 2.0, 4.0], [185, 320, 650, 1150, 1900],
           sems=[25, 40, 80, 150, 300], compound="amphetamine"),
    series(_DA_NAC, [0.5, 1.0, 2.0], [380, 760, 1350], compound="amphetamine"),
    series(_DA_PFC, [0.5, 1.0, 2.0], [280, 520, 880], compound="amphetamine",
           note="cortical dopamine is cleared largely by NET, so a compound with "
                "NET affinity raises it disproportionately"),
    series(_NE_PFC, [0.5, 1.0, 2.0], [320, 580, 940], compound="amphetamine"),
    series(_HT_PFC, [1.0, 2.0], [135, 180], compound="amphetamine"),
    series(_DA_STR, [0.25, 0.5, 1.0], [260, 520, 980], compound="methamphetamine"),
    series(_HT_PFC, [1.0, 3.0, 10.0], [310, 620, 1250], compound="MDMA"),
    series(_DA_NAC, [3.0, 10.0], [220, 380], compound="MDMA",
           note="serotonin-preferring: the dopamine term is secondary"),
    series(_NE_PFC, [1.0, 3.0], [260, 480], compound="MDMA"),
    series(_DA_STR, [1.0, 5.0], [430, 1100], compound="phentermine"),
    series(_HT_PFC, [1.0, 3.0], [280, 560], compound="fenfluramine"),
)

# ---------------------------------------------------------------------------
# uptake blockers
# ---------------------------------------------------------------------------

_BLOCKERS = flatten(
    series(_DA_NAC, [2.5, 5.0, 10.0, 20.0, 40.0], [150, 210, 320, 440, 560],
           sems=[20, 25, 40, 60, 80], compound="cocaine",
           note="plateaus: with efflux absent, the ceiling is set by release rate"),
    series(_DA_STR, [10.0, 20.0, 40.0], [250, 350, 430], compound="cocaine"),
    series(_HT_PFC, [10.0, 20.0], [230, 310], compound="cocaine"),
    series(_NE_PFC, [10.0, 20.0], [240, 330], compound="cocaine"),
    series(_DA_PFC, [10.0, 20.0], [210, 290], compound="cocaine"),
    series(_DA_PFC, [1.0, 2.5, 5.0, 10.0], [160, 230, 310, 420],
           compound="methylphenidate"),
    series(_DA_STR, [1.0, 5.0, 10.0], [135, 210, 280], compound="methylphenidate",
           note="cortex exceeds striatum at every dose, the reverse of the "
                "ordering a DAT-only model gives"),
    series(_NE_PFC, [1.0, 5.0], [180, 260], compound="methylphenidate"),
    series(_HT_PFC, [1.0, 5.0, 10.0, 20.0], [180, 310, 420, 560],
           sems=[20, 35, 50, 70], compound="fluoxetine"),
    series(_HT_HIP, [5.0, 10.0], [280, 390], compound="fluoxetine"),
    series(_DA_PFC, [10.0, 20.0], [118, 135], compound="fluoxetine",
           note="within noise of baseline: selectivity survives to the synapse"),
    series(_HT_PFC, [1.0, 5.0, 20.0], [190, 330, 520], compound="citalopram"),
    series(_HT_PFC, [1.0, 5.0, 20.0], [185, 320, 480], compound="sertraline"),
    series(_HT_PFC, [1.0, 3.0, 10.0], [160, 240, 360], compound="paroxetine"),
    series(_NE_PFC, [1.0, 3.0, 10.0], [210, 320, 470], compound="reboxetine"),
    series(_NE_PFC, [1.0, 10.0, 30.0], [195, 350, 520], compound="desipramine"),
    series(_DA_PFC, [10.0, 30.0], [145, 190], compound="desipramine",
           note="NET blockade raises cortical dopamine because NET clears it"),
    series(_HT_PFC, [3.0, 10.0, 30.0], [170, 260, 390], compound="venlafaxine"),
    series(_NE_PFC, [10.0, 30.0], [185, 290], compound="venlafaxine"),
    series(_DA_NAC, [5.0, 20.0], [150, 230], compound="bupropion"),
    series(_NE_PFC, [5.0, 20.0], [165, 250], compound="bupropion"),
    series(_DA_PFC, [10.0, 30.0], [135, 185], compound="atomoxetine"),
    series(_NE_PFC, [1.0, 3.0], [230, 340], compound="atomoxetine"),
    series(_DA_NAC, [10.0, 30.0], [140, 190], compound="modafinil"),
    series(_DA_NAC, [1.0, 3.0, 10.0], [160, 240, 330], compound="GBR-12909"),
)

# ---------------------------------------------------------------------------
# receptor-mediated changes in transmitter level
# ---------------------------------------------------------------------------

_RECEPTOR = flatten(
    series(_DA_STR, [0.1, 0.25, 0.5, 1.0], [135, 170, 195, 215],
           compound="haloperidol",
           note="autoreceptor blockade raises release and blocks the brake; "
                "the ceiling is low because uptake is intact"),
    series(_DA_PFC, [0.1, 0.5], [145, 185], compound="haloperidol"),
    series(_ACH_PFC, [0.1, 0.5], [120, 150], compound="haloperidol"),
    series(_DA_PFC, [5.0, 10.0, 20.0], [195, 280, 360], compound="clozapine",
           note="disproportionate cortical rise: 5-HT2A and alpha2 blockade "
                "add to the D2 term"),
    series(_DA_NAC, [5.0, 10.0], [140, 175], compound="clozapine"),
    series(_ACH_PFC, [5.0, 10.0], [230, 340], compound="clozapine",
           note="muscarinic and serotonergic actions make this the largest "
                "cortical acetylcholine rise of any antipsychotic"),
    series(_NE_PFC, [5.0, 10.0], [220, 310], compound="clozapine"),
    series(_DA_PFC, [0.3, 1.0], [165, 230], compound="risperidone"),
    series(_DA_PFC, [1.0, 5.0], [180, 260], compound="olanzapine"),
    series(_ACH_PFC, [1.0, 5.0], [160, 220], compound="olanzapine"),
    series(_DA_STR, [10.0, 50.0], [130, 170], compound="sulpiride"),
    series(_DA_NAC, [0.05, 0.2], [72, 55], compound="quinpirole",
           note="autoreceptor agonism lowers extracellular dopamine, which no "
                "behavioural model can produce from occupancy alone"),
    series(_HT_PFC, [0.1, 0.5], [62, 45], compound="8-OH-DPAT",
           note="raphe 5-HT1A autoreceptor agonism suppresses cortical release"),
    series(_HT_PFC, [1.0, 5.0], [150, 210], compound="WAY-100635",
           note="autoreceptor blockade, the mirror image of 8-OH-DPAT"),
    series(_NE_PFC, [0.05, 0.2], [55, 38], compound="clonidine"),
    series(_NE_PFC, [0.5, 2.0], [185, 280], compound="yohimbine"),
    series(_ACH_HIP, [0.3, 1.0, 3.0], [150, 215, 310], compound="donepezil",
           note="an esterase inhibitor raises the pool without touching release"),
    series(_ACH_PFC, [0.3, 1.0], [140, 195], compound="donepezil"),
    series(_ACH_HIP, [0.1, 0.5], [180, 290], compound="physostigmine"),
    series(_ACH_PFC, [0.1, 0.5], [165, 240], compound="scopolamine",
           note="autoreceptor blockade raises acetylcholine while blocking "
                "its postsynaptic action: concentration and effect dissociate"),
    series(_GLU_PFC, [0.1, 0.3], [160, 240], compound="MK-801"),
    series(_GLU_PFC, [5.0, 20.0], [145, 210], compound="ketamine"),
    series(_DA_PFC, [10.0, 20.0], [155, 220], compound="ketamine"),
    series(_DA_NAC, [2.0, 8.0], [175, 280], compound="morphine",
           note="disinhibition of VTA dopamine cells through mu receptors on "
                "GABA interneurons"),
    series(_DA_NAC, [0.5, 2.0], [145, 210], compound="nicotine"),
    series(_DA_NAC, [3.0, 10.0, 30.0], [125, 150, 175], compound="caffeine"),
    series(_HIS_PFC, [1.0, 5.0], [155, 230], compound="thioperamide"),
    series(_DA_NAC, [0.5, 2.0], [135, 185], compound="THC"),
)

OBSERVATIONS = flatten(_RELEASERS, _BLOCKERS, _RECEPTOR)
