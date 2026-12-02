"""Measured single-unit firing rates in the rat basal ganglia.

This domain had NO rows at all until now, which is worth stating plainly: the
circuit layer has fifty-one nodes whose resting rates are written into the
model as constants, and nothing in the corpus had ever checked one of them.
A test asserting the *direction* of one drug response was the whole of its
scoring, and that test turned out to assert something the rat literature does
not support.

Two kinds of row here, and the difference matters:

**Resting rates**, entered against `vehicle`.  These audit the model's INPUTS
rather than its predictions, and that distinction has to be kept: every node's
resting rate is a constant, and the engine solves for the bias that makes
those constants an exact fixed point, so a resting row cannot be failed by the
dynamics.  What it can do -- and did -- is catch a constant that disagrees
with the literature.  Three of the first five were out by twofold or more,
with no citation anywhere for the values they replaced.  Having been
corrected, these rows now hold the constants in place: change one and the row
fails, which is what a provenance test is for.

**Fold changes under haloperidol**, which test the pathway. These carry a
caveat that cannot be designed away: the awake-animal measurements were made
in a behaving rat, where a D2 antagonist produces akinesia and the cortical
drive onto the striatum collapses with it. This model simulates a resting
organism with a fixed cortical drive, so a measured striatal rate fall of two
thirds is NOT a prediction it can be expected to reproduce -- the measurement
contains a behavioural loop the model does not close. The rows are entered
anyway, with the state recorded, because a disagreement with a reason is
worth more than an absence.

Anaesthesia is recorded for the same reason. Pallidal and subthalamic
responses to dopaminergic drugs are markedly attenuated under chloral hydrate
(Bergstrom, Bromley & Walters 1984 showed apomorphine's pallidal effect nearly
disappears), so a rate measured in an anaesthetised preparation and one
measured awake are not the same quantity.
"""

from __future__ import annotations

from ...core.provenance import Evidence
from ._mk import flatten, row, series

_YAEL = ("Yael D, Zeef DH, Sand D, Moran A, Katz DB, Cohen D, Temel Y, "
         "Bar-Gad I. Haloperidol-induced changes in neuronal activity in the "
         "striatum of the freely moving rat. Front Syst Neurosci 2013;7:110. "
         "DOI 10.3389/fnsys.2013.00110. PMID 24379762")
_KREISS = ("Kreiss DS, Mastropietro CW, Rawji SS, Walters JR. The response of "
           "subthalamic nucleus neurons to dopamine receptor stimulation in a "
           "rodent model of Parkinson's disease. J Neurosci "
           "1997;17(17):6807-6819. PMID 9254691")
_HOLLERMAN = ("Hollerman JR, Grace AA. Subthalamic nucleus cell firing in the "
              "6-OHDA-treated rat: basal activity and response to "
              "haloperidol. Brain Res 1992;590(1-2):291-299. PMID 1422838")
_DARBIN = ("Darbin O, Jin X, von Wrangel C, Schwabe K, Nambu A, Naritoku DK, "
           "Krauss JK, Alam M. Relationship between entropy of spike timing "
           "and firing rate in the basal ganglia. Int J Neural Syst "
           "2016;26(2):1550038. PMID 26711712")
_BURKHARDT = ("Burkhardt JM, Constantinidis C, Anstrom KK, Roberts DCS, "
              "Woodward DJ. Synchronous oscillations and phase reorganization "
              "in the basal ganglia during akinesia induced by high-dose "
              "haloperidol. Eur J Neurosci 2007;26(7):1912-1924. "
              "PMID 17897397")

# The cell class is part of the ENDPOINT, not a condition, because the corpus
# keys a row by (compound, endpoint, dose, route, region, window) -- three
# striatal cell types measured in the same animals under the same drug would
# otherwise collapse onto one key and two of the three would be silently lost.
# It also matches the corpus's own `domain.measure` convention: the measure
# says what to read, and "the fast-spiking interneurons" is what to read.
def _rate(cell: str):
    return row(endpoint=f"electro.firing_rate_{cell}", units="Hz",
               basis="absolute", route="sc", window_min=(0.0, 60.0),
               evidence=Evidence.MEASURED, strain="Sprague-Dawley",
               note="a resting rate: the route is immaterial at a dose of "
                    "zero and is recorded only because the field is required")


def _fold(cell: str):
    return row(endpoint=f"electro.firing_rate_{cell}", units="fold",
               basis="fraction_of_baseline", window_min=(10.0, 60.0),
               evidence=Evidence.MEASURED, strain="Sprague-Dawley")

#: Resting rates, no drug.  The model's own node constants are in brackets
#: where they differ, because that difference is the point of the row.
_RESTING = flatten(
    # striatum, awake and freely moving: the only state in which a medium
    # spiny neuron's rate means what it usually means
    series(_rate("msn"), [0.0], [1.9], compound="vehicle", region="dorsal_striatum",
           citation=_YAEL, source="Yael et al. 2013 (awake, freely moving)",
           conditions=("awake", "cell:msn"),
           note="1.9 +/- 0.4 Hz, pooled projection neurons; the study "
                "classified direct and indirect populations but did not "
                "report their rates separately"),
    series(_rate("fsi"), [0.0], [17.5], compound="vehicle", region="dorsal_striatum",
           citation=_YAEL, source="Yael et al. 2013 (awake, freely moving)",
           conditions=("awake", "cell:fsi"),
           note="17.5 +/- 2.6 Hz, fast-spiking interneurons"),
    series(_rate("tan"), [0.0], [4.2], compound="vehicle", region="dorsal_striatum",
           citation=_YAEL, source="Yael et al. 2013 (awake, freely moving)",
           conditions=("awake", "cell:tan"),
           note="4.2 +/- 0.3 Hz, tonically active (cholinergic) neurons"),
    series(_rate("stn"), [0.0], [9.3], compound="vehicle",
           region="subthalamic_nucleus", citation=_KREISS,
           source="Kreiss et al. 1997 (locally anaesthetised, immobilised, "
                  "no general anaesthetic)",
           conditions=("unanaesthetised", "cell:stn"),
           note="9.3 +/- 0.8 Hz over 55 cells, range 1.8-29.4. Under chloral "
                "hydrate the same nucleus gives 8.3 +/- 7.5 Hz (Hollerman & "
                "Grace 1992), so the two states agree on the mean and differ "
                "enormously in spread"),
    series(_rate("epn"), [0.0], [21.96], compound="vehicle",
           region="entopeduncular_nucleus", citation=_DARBIN,
           source="Darbin et al. 2016 (urethane 1.4 g/kg)",
           conditions=("urethane", "cell:epn"),
           note="21.96 Hz, range 15.21-28.23, in 14 control rats. This is "
                "the rodent homologue of the primate internal pallidum, and "
                "it is the ONE row here the model was deliberately not "
                "corrected to: it was recorded under urethane, which "
                "depresses basal ganglia output firing, while the striatal "
                "rows above are awake and the model simulates a resting awake "
                "animal. Substituting an anaesthetised rate into an awake "
                "circuit would mix two states, so the node keeps 45 Hz and "
                "this row stands at 2.05x as an open disagreement. What it "
                "needs is an awake rodent entopeduncular rate"),
)

#: What a D2 antagonist measurably does to those rates.
_HALOPERIDOL = flatten(
    series(_fold("msn"), [0.2], [0.32], compound="haloperidol", route="sc",
           region="dorsal_striatum", citation=_YAEL,
           source="Yael et al. 2013 (0.05 mg per rat, subcutaneous)",
           conditions=("awake", "cell:msn", "akinetic"),
           note="1.9 -> 0.6 Hz, and 24 of 30 projection neurons fell. THE "
                "MODEL CANNOT BE EXPECTED TO REPRODUCE THIS: the measurement "
                "is made in an akinetic animal whose cortical drive onto the "
                "striatum has collapsed, and this model holds cortical drive "
                "fixed. Local disinhibition of the indirect pathway, which is "
                "what the model computes, raises these cells; the behaving "
                "animal's rate is dominated by the loss of their input. The "
                "dose is given as 0.2 mg/kg for a 250 g rat from the paper's "
                "0.05 mg per animal"),
    series(_fold("fsi"), [0.2], [0.37], compound="haloperidol", route="sc",
           region="dorsal_striatum", citation=_YAEL,
           source="Yael et al. 2013", conditions=("awake", "cell:fsi"),
           note="17.5 -> 6.5 Hz, all 15 cells fell; same akinesia caveat"),
    series(_fold("tan"), [0.2], [1.50], compound="haloperidol", route="sc",
           region="dorsal_striatum", citation=_YAEL,
           source="Yael et al. 2013", conditions=("awake", "cell:tan"),
           note="4.2 -> 6.3 Hz, 37 of 42 cells rose. A cholinergic increase "
                "under D2 blockade is the one striatal response here that is "
                "a local pharmacological effect rather than a behavioural "
                "one: D2 receptors on cholinergic interneurons are "
                "inhibitory, so blocking them releases them"),
    series(_fold("stn"), [0.2], [0.975], compound="haloperidol", route="iv",
           region="subthalamic_nucleus", citation=_HOLLERMAN,
           source="Hollerman & Grace 1992 (cumulative iv, chloral hydrate)",
           conditions=("chloral_hydrate", "cell:stn", "intact"),
           note="97.5 +/- 34.9% of baseline at 0.2 mg/kg cumulative and 94.2 "
                "+/- 47.6% at 0.8 mg/kg: NO significant mean change in intact "
                "rats. The often-quoted increase belongs to the 6-OHDA "
                "LESIONED group, where 53% of cells rose by at least 20% "
                "against 7% of control cells. Quoting the lesioned figure as "
                "the intact one is the mistake this row exists to prevent"),
    series(_fold("gpe"), [0.5], [1.0], compound="haloperidol", route="sc",
           region="globus_pallidus", citation=_BURKHARDT,
           source="Burkhardt et al. 2007 (awake, chronically implanted)",
           conditions=("awake", "cell:gpe", "rate_unchanged"),
           note="'this oscillatory pattern was not accompanied by consistent "
                "changes in the firing RATE of either CPu or GPe neurons'. "
                "The measured signature of high-dose haloperidol in the "
                "pallidum is a 6-8 Hz oscillation, not a rate change, and an "
                "older study found only 'a moderate reduction in neuronal "
                "activity but only after administration of fairly high "
                "doses' (Bergstrom, Bromley & Walters 1982, PMID 7083021). "
                "THIS CONTRADICTS THE TEXTBOOK INDIRECT-PATHWAY STORY, in "
                "which pallidal firing should fall substantially, and it is "
                "the row that corrected this project's own test"),
)

OBSERVATIONS = flatten(_RESTING, _HALOPERIDOL)
