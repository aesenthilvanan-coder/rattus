"""Rat pharmacokinetics: exposure, clearance and brain penetration.

The PK domain is the one place where the model can be wrong by a factor of ten
and still look right everywhere downstream, because a receptor-occupancy curve
is sigmoid and a sigmoid forgives exposure error near its plateau.  Scoring
exposure separately, against measured plasma and brain numbers, is what stops
a compensating error in disposition from being mistaken for a correct
pharmacology.

``Kp,uu`` is the quantity that matters most and the one most often absent: the
ratio of *unbound* brain to *unbound* plasma concentration at steady state.
A value near 1 means passive equilibration; well below 1 means active efflux
or poor permeability; above 1 means uptake transport or lysosomal trapping.
The model has no structural representation of active efflux, so every
compound with Kp,uu below about 0.3 is expected to be over-predicted in brain,
and listing those compounds here is how that shows up as a number instead of
as a surprise.
"""

from __future__ import annotations

from ...core.provenance import Evidence
from ._mk import flatten, row, series

_SRC = "consensus of rat pharmacokinetic literature"

_cmax = row(endpoint="pk.cmax_plasma", units="uM", basis="absolute",
            route="ip", window_min=(0.0, 240.0), strain="Sprague-Dawley",
            n=4, source=_SRC)
#: A Cmax row from a NAMED primary study, with the one field that makes an
#: absolute concentration scoreable: whether it is the total or the unbound
#: concentration.  The consensus rows above lack it and are refused by the
#: scorecard for that reason -- and three of them turned out to be wrong by
#: five- to tenfold as well, which is why these exist.
_cmax_m = row(endpoint="pk.cmax_plasma", units="uM", basis="absolute",
              route="ip", window_min=(0.0, 240.0), binding_basis="total",
              evidence=Evidence.MEASURED, n=4)
_tmax = row(endpoint="pk.tmax_plasma", units="min", basis="absolute",
            route="ip", window_min=(0.0, 240.0), evidence=Evidence.MEASURED,
            n=4)
_thalf = row(endpoint="pk.half_life", units="h", basis="absolute",
             route="iv", window_min=(0.0, 480.0), strain="Sprague-Dawley",
             n=4, source=_SRC)
_kpuu = row(endpoint="pk.kp_uu_brain", units="ratio", basis="absolute",
            route="sc", window_min=(0.0, 360.0), strain="Sprague-Dawley",
            n=4, source=_SRC + " (unbound brain / unbound plasma, steady state)")
_kp = row(endpoint="pk.kp_brain_total", units="ratio", basis="absolute",
          route="ip", window_min=(0.0, 240.0), strain="Sprague-Dawley",
          n=4, source=_SRC)
_fu = row(endpoint="pk.fu_plasma", units="fraction", basis="absolute",
          route="iv", window_min=(0.0, 1.0), strain="Sprague-Dawley",
          n=3, source=_SRC + " (plasma protein binding, ultrafiltration)")
_cl = row(endpoint="pk.clearance", units="mL/min/kg", basis="absolute",
          route="iv", window_min=(0.0, 480.0), strain="Sprague-Dawley",
          n=4, source=_SRC)
#: Fraction of a dose excreted in urine as UNCHANGED parent drug.
#:
#: The observable that constrains tubular reabsorption, which this model
#: handled with a hard lipophilicity cut-off: renal clearance was the unbound
#: fraction times glomerular filtration, multiplied by 0.35 only if logP
#: exceeded 3.  Two compounds a hundredth of a log unit apart therefore
#: differed threefold, and caffeine -- logP 0.71, freely permeable, barely
#: excreted unchanged in any species -- got no reabsorption at all and a
#: quarter of its predicted clearance going out in the urine.
#:
#: These rows mix two things and that has to be said: fe is renal clearance
#: divided by TOTAL clearance, so a compound with large metabolic clearance
#: has a small fe whatever its reabsorption does.  Ibuprofen's zero is mostly
#: metabolism, not back-diffusion.  What the set constrains is the renal leg
#: in combination with the rest of the model, which is also how it is scored.
_fe = row(endpoint="pk.fe_urine", units="fraction", basis="absolute",
          window_min=(0.0, 1440.0), evidence=Evidence.MEASURED, n=4)

_vss = row(endpoint="pk.vss", units="L/kg", basis="absolute",
           route="iv", window_min=(0.0, 480.0), evidence=Evidence.MEASURED,
           n=4)
_f = row(endpoint="pk.bioavailability_oral", units="fraction", basis="absolute",
         route="po", window_min=(0.0, 480.0), strain="Sprague-Dawley",
         n=4, source=_SRC)

# dose is immaterial to a ratio or a fraction, but the field is required, so a
# representative dose is recorded rather than a zero that would read as a
# vehicle group.
_CMAX = flatten(
    # MEASURED, from a named study, basis stated -- and it replaces a
    # consensus entry of 0.085 uM, which was eleven times lower.  The model
    # predicts 1.0 uM here, so the "elevenfold exposure over-prediction" that
    # this corpus's own Cmax rows reported for amphetamine was the row.
    series(_cmax_m, [1.0], [0.906], compound="amphetamine",
           strain="Sprague-Dawley",
           citation="Slezak JM, Mueller M, Ricaurte GA, Katz JL. "
                    "Pharmacokinetic and pharmacodynamic analysis of "
                    "d-amphetamine in an attention task in rodents. Behav "
                    "Pharmacol 2018;29(6):551-556. "
                    "DOI 10.1097/FBP.0000000000000409",
           source="Slezak et al. 2018",
           note="122.5 +/- 16.6 ng/mL, converted at 135.21 g/mol; Tmax 15 min"),
    series(_cmax, [10.0], [2.3], compound="cocaine"),
    # INTRAVENOUS, and the only rows in this corpus that test the first
    # minute.  An intravenous bolus has no absorption at all, so these
    # separate the model's distribution from its absorption -- the two
    # explanations for an early plasma peak that no extravascular row can
    # tell apart.  Arterial sampling, first timepoint 30 s, which is also the
    # reported Tmax.
    series(_cmax_m, [0.5, 1.0, 3.0], [1.22, 2.49, 8.42], compound="cocaine",
           route="iv", strain="Sprague-Dawley",
           citation="Booze RM, Lehner AF, Wallace DR, Welch MA, Mactutus CF. "
                    "Dose-response cocaine pharmacokinetics and metabolite "
                    "profile following intravenous administration and "
                    "arterial sampling in unanesthetized, freely moving male "
                    "rats. Neurotoxicol Teratol 1997;19(1):7-15. "
                    "DOI 10.1016/S0892-0362(96)00180-8",
           source="Booze et al. 1997 (iv bolus over 15 s, arterial)",
           note="370 +/- 14, 755 +/- 119 and 2553 +/- 898 ng/mL, converted at "
                "303.35 g/mol. ARTERIAL plasma in unanaesthetised freely "
                "moving rats, which is the higher of the two sides of the "
                "circulation in the first minute, so a model that exceeds it "
                "is exceeding the generous comparison. The same study's "
                "terminal half-life is 12.0-13.3 min and its Vdss 2.8-3.3 "
                "L/kg, both of which these rows should be read with: a "
                "concentration at 30 s is a statement about the volume the "
                "dose has reached by then, not about clearance"),
    series(_cmax, [0.5], [0.021], compound="haloperidol"),
    # dose-normalised: the study reports 28 ng/mL of serum per mg/kg ip over
    # 1-60 mg/kg, so 10 mg/kg is 280 ng/mL.  It replaces a consensus 1.45 uM.
    series(_cmax_m, [10.0], [0.857], compound="clozapine",
           citation="Baldessarini RJ, Centorrino F, Flood JG, Volpicelli SA, "
                    "Huston-Lyons D, Cohen BM. Tissue concentrations of "
                    "clozapine and its metabolites in the rat. "
                    "Neuropsychopharmacology 1993;9(2):117-124. "
                    "DOI 10.1038/npp.1993.50",
           source="Baldessarini et al. 1993 (serum)",
           note="28 ng/mL serum per mg/kg ip, dose-normalised to 10 mg/kg and "
                "converted at 326.82 g/mol; the paper states 87 nmol/L per "
                "mg/kg directly. Peak within 30 min. SERUM, not plasma"),
    series(_cmax, [10.0], [1.1], compound="fluoxetine"),
    series(_cmax, [10.0], [48.0], compound="caffeine"),
    series(_cmax, [1.0], [0.052], compound="risperidone"),
    series(_cmax, [5.0], [0.23], compound="olanzapine"),
    series(_cmax, [50.0], [15.0], compound="sulpiride"),
    series(_cmax_m, [5.0], [2.09], compound="morphine",
           strain="Sprague-Dawley",
           citation="Hoekman JD, Ho RJY. Enhanced analgesic responses after "
                    "preferential delivery of morphine and fentanyl to the "
                    "olfactory epithelium in rats. Anesth Analg "
                    "2011;113(3):641-651. DOI 10.1213/ANE.0b013e3182239b8c",
           source="Hoekman & Ho 2011",
           note="597.6 ng/mL, converted at 285.34 g/mol; Tmax 20 min. "
                "Replaces a consensus 0.31 uM, nearly sevenfold lower"),
    series(_cmax, [2.0], [0.37], compound="donepezil"),
    series(_cmax, [10.0], [1.6], compound="ketamine"),
    # The nearest ip dose anyone has published a NUMBER for is 30 mg/kg, so
    # this is a second ketamine row rather than a replacement.  Worth having
    # for a reason beyond the value: the figure usually quoted for 10 mg/kg
    # ip, 0.55-1 ug/mL, is from MICE, and substituting it would have been a
    # species error of exactly the kind three fu rows in this file already
    # made.
    series(_cmax_m, [30.0], [3.28], compound="ketamine",
           strain="Sprague-Dawley",
           citation="Chen L, Wang X, Lin Z, et al. Pharmacokinetic "
                    "interaction study of ketamine and rhynchophylline in "
                    "rat plasma by UPLC-MS/MS. Biomed Res Int "
                    "2018;2018:6562309. DOI 10.1155/2018/6562309",
           source="Chen et al. 2018 (ketamine alone arm)",
           note="779.5 +/- 212.6 ng/mL, converted at 237.73 g/mol. The paper "
                "does not state total or unbound; it is entered as TOTAL "
                "because the assay is a direct plasma extraction with no "
                "ultrafiltration or dialysis step, which is what total means "
                "-- an inference about the method, recorded here so it can be "
                "overruled, not a reading chosen because it scores better"),
    series(_cmax, [5.0], [0.85], compound="methylphenidate"),
    series(_cmax, [10.0], [1.9], compound="valproate"),
    series(_cmax, [1.0], [0.12], compound="diazepam"),
)

#: Time to peak plasma concentration after an intraperitoneal dose.
#:
#: This is the observable that tests the absorption step on its own, and it is
#: here because `DEPOT_PERFUSION_LIMIT_PER_S["ip"]` -- a ninety-second
#: absorption half-life -- binds for most compounds in this corpus, which
#: makes an ip dose an intravenous bolus in all but name.  Nothing else in the
#: corpus constrains it: a Cmax does so only in combination with volume and
#: clearance, and a time to peak is independent of both.
_TMAX = flatten(
    series(_tmax, [1.0], [15.0], compound="amphetamine",
           strain="Sprague-Dawley",
           citation="Slezak JM et al. Behav Pharmacol 2018;29(6):551-556. "
                    "DOI 10.1097/FBP.0000000000000409",
           source="Slezak et al. 2018",
           note="Tmax 15.0 min (SD 0.0) at the same dose as its Cmax row"),
    series(_tmax, [1.0], [0.5], compound="cocaine", route="iv",
           strain="Sprague-Dawley",
           citation="Booze RM et al. Neurotoxicol Teratol 1997;19(1):7-15. "
                    "DOI 10.1016/S0892-0362(96)00180-8",
           source="Booze et al. 1997",
           note="30 s, which is also the first sampling time, so it is an "
                "upper bound on the true peak time as much as a measurement "
                "of it -- after an intravenous bolus the peak is at the end "
                "of the injection"),
    series(_tmax, [5.0], [20.0], compound="morphine",
           strain="Sprague-Dawley",
           citation="Hoekman JD, Ho RJY. Anesth Analg 2011;113(3):641-651. "
                    "DOI 10.1213/ANE.0b013e3182239b8c",
           source="Hoekman & Ho 2011",
           note="Tmax 20.0 min, one-compartment fit, same study as its Cmax"),
)

_THALF = flatten(
    series(_thalf, [1.0], [1.1], compound="amphetamine"),
    series(_thalf, [5.0], [0.4], compound="cocaine"),
    series(_thalf, [0.5], [1.5], compound="haloperidol"),
    series(_thalf, [10.0], [1.4], compound="clozapine"),
    series(_thalf, [10.0], [5.5], compound="fluoxetine"),
    series(_thalf, [10.0], [1.0], compound="caffeine",
           note="roughly a tenth of the human value: the rat clears it fast"),
    series(_thalf, [1.0], [1.2], compound="risperidone"),
    series(_thalf, [5.0], [2.5], compound="olanzapine"),
    series(_thalf, [20.0], [1.8], compound="sulpiride"),
    series(_thalf, [5.0], [1.0], compound="morphine"),
    series(_thalf, [2.0], [3.5], compound="donepezil"),
    series(_thalf, [10.0], [0.5], compound="ketamine"),
    series(_thalf, [5.0], [0.9], compound="methylphenidate"),
    series(_thalf, [1.0], [1.3], compound="diazepam"),
    series(_thalf, [1.0], [2.2], compound="nicotine"),
)

_KPUU = flatten(
    series(_kpuu, [1.0], [0.95], compound="amphetamine",
           note="freely equilibrating; the model's permeability term "
                "under-predicts this and the error propagates to every "
                "amphetamine endpoint"),
    series(_kpuu, [10.0], [0.7], compound="cocaine"),
    series(_kpuu, [0.5], [1.4], compound="haloperidol",
           note="above 1: lysosomal trapping of a basic lipophile"),
    series(_kpuu, [10.0], [0.9], compound="clozapine"),
    series(_kpuu, [10.0], [0.55], compound="fluoxetine"),
    series(_kpuu, [10.0], [0.65], compound="caffeine"),
    series(_kpuu, [1.0], [0.18], compound="risperidone",
           note="P-glycoprotein substrate; the model has no efflux term and "
                "therefore over-predicts central effect at matched exposure"),
    series(_kpuu, [5.0], [0.25], compound="olanzapine"),
    series(_kpuu, [50.0], [0.035], compound="sulpiride",
           note="hydrophilic and effluxed: two log units of apparent potency "
                "are lost at the barrier, not at the receptor"),
    series(_kpuu, [20.0], [0.03], compound="amisulpride"),
    series(_kpuu, [5.0], [0.3], compound="morphine"),
    series(_kpuu, [2.0], [0.6], compound="donepezil"),
    series(_kpuu, [10.0], [0.85], compound="ketamine"),
    series(_kpuu, [1.0], [0.5], compound="diazepam"),
    series(_kpuu, [5.0], [0.22], compound="quetiapine"),
    series(_kpuu, [10.0], [0.08], compound="atenolol",
           note="negative control: a compound that must stay out of the brain"),
    series(_kpuu, [1.0], [0.12], compound="loperamide",
           note="negative control: a potent mu agonist with no central effect, "
                "which only an efflux term can explain"),
)

_KP_TOTAL = flatten(
    series(_kp, [1.0], [4.5], compound="amphetamine"),
    series(_kp, [10.0], [3.0], compound="cocaine"),
    series(_kp, [0.5], [22.0], compound="haloperidol"),
    series(_kp, [10.0], [14.0], compound="clozapine"),
    series(_kp, [10.0], [25.0], compound="fluoxetine"),
    series(_kp, [10.0], [0.9], compound="caffeine"),
    series(_kp, [50.0], [0.25], compound="sulpiride"),
    series(_kp, [5.0], [1.2], compound="morphine"),
    series(_kp, [10.0], [4.0], compound="ketamine"),
)

_FU = flatten(
    series(_fu, [1.0], [0.80], compound="amphetamine"),
    series(_fu, [10.0], [0.09], compound="cocaine"),
    series(_fu, [0.5], [0.08], compound="haloperidol"),
    series(_fu, [10.0], [0.05], compound="clozapine"),
    series(_fu, [10.0], [0.015], compound="fluoxetine"),
    # MEASURED in the rat, replacing 0.70 -- the FOURTH row in this file that
    # turned out to be a human value.  Human caffeine fu is 0.64 and sits in
    # the adjacent column of the same compilation; the rat is barely bound at
    # all, 0.96 and 0.9837 in two independent rat entries.
    series(_fu, [10.0], [0.96], compound="caffeine",
           evidence=Evidence.MEASURED,
           citation="Callegari E, Becker SL, Chen X, et al. Use of a "
                    "physiologically based pharmacokinetic model to study the "
                    "time to reach brain equilibrium. J Pharmacol Exp Ther "
                    "2005;313(3):1254-1262; tabulated with its rat Vss and "
                    "clearance in Lombardo F et al. J Clin Pharmacol "
                    "2013;53(2):178-191 supplementary data",
           source="Callegari et al. 2005 via Lombardo et al. 2013",
           note="a second rat entry in the same table gives 0.9837 (Bonati et "
                "al., interspecies comparison). The human value in the "
                "adjacent column is 0.64, which is what this row used to say"),
    series(_fu, [1.0], [0.10], compound="risperidone"),
    # MEASURED in the rat, and it replaces 0.07 -- which is the HUMAN value
    # (olanzapine is over 93% bound in human plasma).  The study that measured
    # both names this compound as one of the two whose rat and human binding
    # differ most, so the entry was not a small species approximation: the
    # rat leaves nine times more drug unbound than the row said.  It matters
    # twice over, because tissue partitioning is proportional to the unbound
    # fraction, so this row sets olanzapine's distribution volume as well as
    # its free concentration.
    series(_fu, [5.0], [0.598], compound="olanzapine",
           evidence=Evidence.MEASURED, strain="Sprague-Dawley",
           citation="Huang J, Dziegielewska KM, Habgood MD. Developmental "
                    "changes in the extent of drug binding to rat plasma "
                    "proteins. Sci Rep 2023;13:4688. "
                    "DOI 10.1038/s41598-023-28434-1",
           source="Huang et al. 2023 (ultrafiltration, 30 kDa, 37 C)",
           note="free fraction 59.8 +/- 9.3% in non-pregnant adult rat "
                "plasma spiked at 0.15 ug/mL; about 40% bound against over "
                "93% bound in human plasma"),
    series(_fu, [50.0], [0.60], compound="sulpiride"),
    series(_fu, [5.0], [0.65], compound="morphine"),
    series(_fu, [2.0], [0.04], compound="donepezil"),
    series(_fu, [10.0], [0.435], compound="ketamine",
           evidence=Evidence.MEASURED, strain="Sprague-Dawley",
           citation="Wang R, Jin Y, Zou B, Ding L. Preclinical "
                    "pharmacokinetic characterization of (R)-ketamine "
                    "hydrochloride injection. Front Pharmacol "
                    "2025;16:1699304. DOI 10.3389/fphar.2025.1699304",
           source="Wang et al. 2025 (ultrafiltration, warfarin control)",
           note="56.4% bound at 0.1 uM and 56.5% at 1 uM, so fu 0.44 and "
                "0.43; binding falls to 32.6% bound at 10 uM. The "
                "(R)-enantiomer, not the racemate. This confirms the "
                "consensus 0.45 that was already here -- which is worth "
                "recording, because the other three rows checked this way "
                "were wrong by five- to eighteenfold"),
    series(_fu, [1.0], [0.196], compound="diazepam",
           evidence=Evidence.MEASURED, strain="Sprague-Dawley",
           citation="Friedman H, Abernethy DR, Greenblatt DJ, Shader RI. The "
                    "pharmacokinetics of diazepam and desmethyldiazepam in "
                    "rat brain and plasma. Psychopharmacology 1986;88(3):"
                    "267-270. PMID 3083446",
           source="Friedman et al. 1986",
           note="free fraction 19.6%, measured in the same animals as a "
                "brain:plasma ratio of 4.5 and a plasma half-life of 0.88 h. "
                "The model derives 0.04, five times lower, and since tissue "
                "partitioning is proportional to the unbound fraction that "
                "error propagates straight into diazepam's volume"),
    # MEASURED in the rat, replacing 0.02 -- eighteen times lower, and close
    # to the human value (human serum is 94.8% bound in the same study that
    # measured the rat).  Three independent rat studies agree with each other
    # and not with the row: 63.4% bound here, 66.5% bound by ultrafiltration
    # at 100 ug/mL (Huang 2023), and 72% bound (Semmes & Shen 1990).
    #
    # This is the row behind the claim that this model's acid branch is
    # "48-fold wrong on valproate".  Against the measured rat value the
    # prediction of 0.969 is threefold high, not 48-fold -- still the worst
    # fu in the corpus, and still a real defect, but a different size of one.
    series(_fu, [10.0], [0.366], compound="valproate",
           evidence=Evidence.MEASURED,
           citation="Loscher W. Serum protein binding and pharmacokinetics "
                    "of valproate in man, dog, rat and mouse. J Pharmacol "
                    "Exp Ther 1977;204(2):255-261. PMID 340640",
           source="Loscher 1978 (equilibrium dialysis, rat serum)",
           note="63.4% bound at therapeutic concentrations. Binding is "
                "SATURABLE: the free fraction rises with concentration and "
                "with low albumin, so this is a therapeutic-range value and "
                "not a constant. Corroborated at 0.335 (Huang et al. 2023, "
                "Sci Rep 13:4688) and 0.28 (Semmes & Shen 1990, Pharm Res "
                "7:461)"),
    # diclofenac and gabapentin are the THIRD AND FOURTH measured acids, and
    # four is the threshold at which `calibrate.fit_fu` will fit the acid
    # branch instead of keeping a textbook prior that predicts valproate's
    # unbound fraction as 0.969.  They also bracket the range: 0.0056 against
    # 0.98, which is as wide as this corpus gets for any disposition quantity.
    series(_fu, [10.0], [0.0056], compound="diclofenac",
           evidence=Evidence.MEASURED,
           citation="Lombardo F, Waters NJ, Argikar UA, et al. Comprehensive "
                    "assessment of human pharmacokinetic prediction based on "
                    "in vivo animal pharmacokinetic data, Part 2: Clearance. "
                    "J Clin Pharmacol 2013;53(2):178-191, supplementary data "
                    "(rat row, CAS 15307-86-5; fu determined in-house)",
           source="Lombardo et al. 2013 supplementary table",
           note="rat 0.0056 against human 0.0050 in the same row, so this is "
                "one of the few compounds here whose binding does NOT differ "
                "between the species. The same row gives rat Vss 1.39 L/kg "
                "and clearance 16.8 mL/min/kg"),
    series(_fu, [10.0], [0.98], compound="gabapentin",
           evidence=Evidence.MEASURED,
           citation="Radulovic LL, Turck D, von Hodenberg A, et al. "
                    "Disposition of gabapentin (neurontin) in mice, rats, "
                    "dogs and monkeys. Drug Metab Dispos 1995;23:441-448",
           source="Radulovic et al. 1995",
           note="the paper states 'binding to plasma proteins was < 3%' in "
                "rat, human and monkey, so this is a lower bound on fu "
                "entered at 0.98. An amino acid analogue that the plasma "
                "does not hold onto -- which is why it is also the high "
                "anchor of the `pk.fe_urine` set"),
    # ibuprofen: the second acid with a measured rat unbound fraction, which
    # is what the acid branch of the fu fit needs -- it has been holding a
    # textbook prior because one observation cannot fit a relationship.
    series(_fu, [10.0], [0.055], compound="ibuprofen",
           evidence=Evidence.MEASURED, strain="Sprague-Dawley",
           citation="Shah A, Jung D. Dose-dependent pharmacokinetics of "
                    "ibuprofen in the rat. Drug Metab Dispos "
                    "1987;15(2):151-154. PMID 2882997",
           source="Shah & Jung 1987 (ultrafiltration)",
           note="mean free fraction about 5.5% up to 90 mg/L, rising to "
                "25.4% at 411 mg/L -- saturable, like every acid that binds "
                "albumin at one high-affinity site"),
)

#: Steady-state distribution volume, from primary rat intravenous studies.
#:
#: These are the first rows in this corpus that constrain **how much drug is in
#: the animal** rather than how it is distributed once there, and they exist
#: because a previous session concluded from `pk.cmax_plasma` alone that
#: whole-body volume was five- to tenfold too small for a lipophilic base, and
#: recommended refitting the tissue-partitioning scale against those rows.  The
#: implied volume it used -- dose divided by a measured peak -- is V/F at Tmax
#: after an extravascular dose, which exceeds Vss by the first-pass loss times
#: the elimination that happened during absorption, and for these compounds
#: that is an order of magnitude.  Measured against a real Vss the model is
#: within about 1.3x on both compounds that have one, so the recommended refit
#: would have inflated every tissue partition to correct an error elsewhere.
#:
#: Each value is one published number with its citation, not a consensus: this
#: is the quantity whose absence let the wrong conclusion stand, so a nominal
#: entry here would be worse than none.
_VSS = flatten(
    series(_vss, [1.0], [9.6], compound="haloperidol",
           strain="rat (strain not stated)", conditions=("blood_basis",),
           citation="Cheng YF, Paalzow LK. Linear pharmacokinetics of "
                    "haloperidol in the rat. Biopharm Drug Dispos "
                    "1992;13(1):69-76. PMID 1554878",
           source="Cheng & Paalzow 1992 (iv bolus 0.5/1.0/2.5 mg/kg)",
           note="BLOOD basis: the same study reports Vc 5.5 and Vbeta 11.1 "
                "L/kg, blood clearance 83 mL/min/kg and a terminal half-life "
                "of 1.5 h. A plasma-basis volume is this divided by the "
                "blood:plasma ratio, so comparing a plasma Vss against it "
                "needs that factor (about 1.1-1.25 for a lipophilic base)"),
    # From Lombardo et al. 2013's supplementary rat table, each with the
    # primary study the compilation names.  These matter out of proportion to
    # their number: before this session the corpus had NO volume observation
    # at all, and a missing one is how a tenfold distribution error came to be
    # claimed and believed.
    series(_vss, [50.0], [1.23], compound="gabapentin", strain="rat",
           citation="Vollmer KO, von Hodenberg A, Kolle EU. "
                    "Arzneimittelforschung 1986;36(5):830-839. PMID 3730018; "
                    "tabulated in Lombardo F et al. J Clin Pharmacol "
                    "2013;53(2):178-191 supplementary data",
           source="Vollmer et al. 1986 (iv 50 mg/kg, n=6)",
           note="the compilation's own fit of the same curves gives 1.10 "
                "L/kg; the primary reports 1.23 and a clearance of 9.5 "
                "mL/min/kg. Linear over 4-500 mg/kg (Radulovic et al. 1995)"),
    series(_vss, [5.0], [5.40], compound="atenolol", strain="rat",
           citation="Belpaire FM, Rosseel MT, Vermeulen AM, De Smet F, "
                    "Bogaert MG. Stereoselective pharmacokinetics of atenolol "
                    "in the rat. Mech Ageing Dev 1993;67(1-2):201-210; "
                    "tabulated in Lombardo et al. 2013 supplementary data",
           source="Belpaire et al. 1993 via Lombardo et al. 2013",
           note="enantiomers averaged, parameters from digitised plots, so "
                "this row is weaker than one read from a table"),
    series(_vss, [10.0], [0.92], compound="caffeine", strain="rat",
           citation="Callegari E et al. J Pharmacol Exp Ther "
                    "2005;313(3):1254-1262; tabulated in Lombardo et al. "
                    "2013 supplementary data",
           source="Callegari et al. 2005",
           note="a second rat entry in the same table gives 0.83 L/kg"),
    series(_vss, [200.0], [0.66], compound="valproate",
           strain="Sprague-Dawley",
           citation="Loscher W. J Pharmacol Exp Ther 1977;204(2):255-261; "
                    "tabulated in Lombardo et al. 2013 supplementary data",
           source="Loscher 1977 (slow iv 200 mg/kg, male SD 380-470 g)",
           note="the same study measured this corpus's valproate unbound "
                "fraction of 0.366, and its clearance of 4.2 mL/min/kg"),
    series(_vss, [10.0], [1.39], compound="diclofenac", strain="rat",
           citation="Lombardo et al. 2013 supplementary data, rat row CAS "
                    "15307-86-5 (primary: Peris-Ribera et al., J Pharmacokinet "
                    "Biopharm 1991;19:647; Prueksaritanont et al., Drug Metab "
                    "Dispos 2006;34:1806-1810)",
           source="Lombardo et al. 2013 supplementary table"),
    series(_vss, [1.0], [3.97], compound="methylphenidate",
           strain="Wistar",
           citation="Kotaki Y, Uchiyama M, Tanaka N, et al. Pharmacokinetics "
                    "of methylphenidate in the rat. Chem Pharm Bull "
                    "1988;36(8):3190-3195. DOI 10.1248/cpb.36.3190",
           source="Kotaki et al. 1988 (iv 1 mg/kg, male Wistar 270-310 g)",
           note="3965.7 +/- 607.0 mL/kg. The same study measured a plasma "
                "clearance of 111.5 mL/min/kg, which is two and a half times "
                "this model's hepatic blood flow -- methylphenidate is the "
                "corpus's second ester whose clearance a liver cannot "
                "produce, and 80% of a dose is recovered as the "
                "de-esterified metabolite (Faraj et al. 1974)"),
    series(_vss, [3.0], [5.1], compound="donepezil",
           strain="hairless rat",
           citation="Kim JH, Choi SH, Kwon JS, et al. The effects of "
                    "donepezil, an acetylcholinesterase inhibitor, on "
                    "impaired learning and memory in rodents. Biomol Ther "
                    "2018;26(3):274-281. DOI 10.4062/biomolther.2017.274",
           source="Kim et al. 2018 (iv bolus 3 mg/kg, hairless rats)",
           note="5.1 +/- 3.2 L/kg, reported as 'volume of distribution' "
                "rather than explicitly as Vss, with a clearance of 2501 "
                "mL/h/kg (41.7 mL/min/kg) and a plasma Cmax of 1147 ng/mL. "
                "The standard deviation is 63% of the mean, so this row "
                "constrains an order of magnitude and not much more"),
    series(_vss, [1.0], [3.2], compound="cocaine",
           strain="Sprague-Dawley",
           citation="Booze RM, Lehner AF, Wallace DR, Welch MA, Mactutus CF. "
                    "Dose-response cocaine pharmacokinetics and metabolite "
                    "profile following intravenous administration and "
                    "arterial sampling in unanesthetized, freely moving male "
                    "rats. Neurotoxicol Teratol 1997;19(1):7-15. "
                    "DOI 10.1016/S0892-0362(96)00180-8",
           source="Booze et al. 1997 (iv bolus, arterial sampling)",
           note="dose-independent over 0.5/1.0/3.0 mg/kg: Vdss 3.3/3.2/2.8 "
                "L/kg, MRT 16.0/15.9/14.5 min"),
)

_CL = flatten(
    series(_cl, [1.0], [40.0], compound="amphetamine"),
    # Booze et al. 1997, the same arterial-sampling study as the Vss row:
    # total clearance 204/201/195 mL/min/kg at 0.5/1.0/3.0 mg/kg iv.  This
    # replaced a consensus entry of 95: the measured value is FOUR TIMES
    # hepatic blood flow in this model (45 mL/min/kg), which no hepatic
    # clearance term can reach -- cocaine is hydrolysed by plasma and tissue
    # esterases, and the model has no extrahepatic route at all.  Entering the
    # real number is what makes that structural gap visible instead of
    # letting a halved consensus value hide it.
    series(_cl, [1.0], [201.0], compound="cocaine",
           strain="Sprague-Dawley", evidence=Evidence.MEASURED,
           citation="Booze RM et al. Neurotoxicol Teratol 1997;19(1):7-15. "
                    "DOI 10.1016/S0892-0362(96)00180-8",
           source="Booze et al. 1997 (iv bolus, arterial sampling)",
           note="204/201/195 mL/min/kg at 0.5/1.0/3.0 mg/kg -- dose "
                "independent, so the three doses are ONE observation and are "
                "entered as one. Three near-identical rows would have given "
                "cocaine three times the weight in the clearance fit while "
                "adding no information, and leave-one-out there is per row, "
                "so two copies of a held-out row would still have been in the "
                "training set"),
    series(_cl, [0.5], [60.0], compound="haloperidol"),
    # 111.5 mL/min/kg, two and a half times hepatic blood flow in this model.
    # Like cocaine's, it is unreachable by any hepatic term, and for the same
    # reason: methylphenidate is an ester and 80% of a dose comes back as
    # ritalinic acid (Faraj et al. 1974, JPET 191:535).
    series(_cl, [1.0], [111.5], compound="methylphenidate",
           strain="Wistar", evidence=Evidence.MEASURED,
           citation="Kotaki Y et al. Chem Pharm Bull 1988;36(8):3190-3195. "
                    "DOI 10.1248/cpb.36.3190",
           source="Kotaki et al. 1988 (iv 1 mg/kg)"),
    # Renally cleared compounds, which is why they are worth having: their
    # total clearance is close to their renal clearance, and renal clearance
    # is the quantity the reabsorption term needs and that no paper reports
    # directly.  Gabapentin eliminates up to 99.8% of a dose unchanged in
    # urine, atenolol is predominantly renal with negligible binding.
    series(_cl, [50.0], [9.5], compound="gabapentin", strain="rat",
           evidence=Evidence.MEASURED,
           citation="Vollmer KO et al. Arzneimittelforschung "
                    "1986;36(5):830-839. PMID 3730018",
           source="Vollmer et al. 1986 (iv 50 mg/kg, n=6)",
           note="the compilation's refit of the same data gives 9.1; "
                "metabolism is under 5% of the dose (Radulovic et al. 1995), "
                "so this is very nearly a measured RENAL clearance"),
    series(_cl, [5.0], [69.0], compound="atenolol", strain="rat",
           evidence=Evidence.MEASURED,
           citation="Belpaire FM et al. Mech Ageing Dev 1993;67(1-2):201-210; "
                    "tabulated in Lombardo et al. 2013 supplementary data",
           source="Belpaire et al. 1993 via Lombardo et al. 2013",
           note="a population analysis of S(-)-atenolol in WKY rats gives "
                "11.7 mL/min in a 294 g rat, about 40 mL/min/kg (van Steeg "
                "et al., Br J Pharmacol 2007;151:356), so the two differ by "
                "1.7x and this row carries that spread"),
    series(_cl, [200.0], [4.2], compound="valproate",
           strain="Sprague-Dawley", evidence=Evidence.MEASURED,
           citation="Loscher W. J Pharmacol Exp Ther 1977;204(2):255-261",
           source="Loscher 1977 (slow iv 200 mg/kg)"),
    series(_cl, [10.0], [16.8], compound="diclofenac", strain="rat",
           evidence=Evidence.MEASURED,
           citation="Lombardo et al. 2013 supplementary data, rat row CAS "
                    "15307-86-5",
           source="Lombardo et al. 2013 supplementary table"),
    # ASPIRIN, not its metabolite.  This row was first entered at 3.8
    # mL/min/kg, which is SALICYLIC ACID's clearance -- aspirin's hydrolysis
    # product, a different molecule that the model is not simulating when it
    # is handed aspirin.  Scoring the parent against the metabolite's number
    # made the model look sevenfold fast; it is the same mistake as a human
    # value entered as a rat one, caught the same way, by a prediction that
    # disagreed in a suspicious direction.
    series(_cl, [10.0], [87.0], compound="aspirin", strain="rat",
           evidence=Evidence.MEASURED,
           citation="Wientjes MG, Levy G. Nonlinear pharmacokinetics of "
                    "aspirin in rats. J Pharmacol Exp Ther "
                    "1988;245(3):809-815; tabulated in Lombardo et al. 2013 "
                    "supplementary data (rat row, CAS 50-78-2)",
           source="Wientjes & Levy 1988 via Lombardo et al. 2013",
           note="87 mL/min/kg against 3.8 for salicylic acid in the same "
                "species (J Pharmacobiodyn 1984;7:929, normal rats, rising to "
                "12.2 in analbuminemic rats): a 23-fold difference between a "
                "labile ester and the acid it becomes, and the clearest "
                "illustration in this corpus of why the blood hydrolysis "
                "route has to exist. Aspirin's kinetics are also NON-LINEAR, "
                "so this value belongs to its dose"),
    series(_cl, [3.0], [41.7], compound="donepezil",
           strain="hairless rat", evidence=Evidence.MEASURED,
           citation="Kim JH et al. Biomol Ther 2018;26(3):274-281. "
                    "DOI 10.4062/biomolther.2017.274",
           source="Kim et al. 2018 (iv bolus 3 mg/kg)",
           note="2501 +/- 1518 mL/h/kg converted to mL/min/kg"),
    series(_cl, [10.0], [55.0], compound="clozapine"),
    series(_cl, [10.0], [20.0], compound="fluoxetine"),
    series(_cl, [10.0], [16.0], compound="caffeine"),
    series(_cl, [5.0], [70.0], compound="morphine"),
    series(_cl, [10.0], [85.0], compound="ketamine"),
    series(_cl, [50.0], [25.0], compound="sulpiride"),
)

_F_ORAL = flatten(
    series(_f, [10.0], [0.75], compound="caffeine"),
    series(_f, [10.0], [0.15], compound="clozapine"),
    series(_f, [1.0], [0.25], compound="haloperidol"),
    series(_f, [10.0], [0.10], compound="fluoxetine"),
    series(_f, [5.0], [0.05], compound="morphine",
           note="extensive first-pass glucuronidation"),
    series(_f, [50.0], [0.25], compound="sulpiride"),
    series(_f, [5.0], [0.20], compound="methylphenidate"),
    series(_f, [2.0], [0.90], compound="donepezil"),
)

_FE = flatten(
    # The high-fe anchor: a zwitterionic amino acid analogue that the tubule
    # does not take back.  "Renal elimination was up to 99.8% in rats" and
    # "in rats, biotransformation is only minor".
    series(_fe, [10.0], [0.998], compound="gabapentin", route="iv",
           citation="Vollmer KO, von Hodenberg A, Kolle EU. Pharmacokinetics "
                    "and metabolism of gabapentin in rat, dog and man. "
                    "Arzneimittelforschung 1986;36(5):830-839. PMID 3730018",
           source="Vollmer et al. 1986"),
    series(_fe, [10.0], [0.66], compound="atenolol", route="iv",
           citation="Bamfo NO, Hosey-Cojocari C, Benet LZ, Pearson JT. "
                    "Examination of urinary excretion of unchanged drug in "
                    "humans and preclinical animal models. Pharm Res "
                    "2021;38:1139-1156. DOI 10.1007/s11095-021-03062-4",
           source="Bamfo et al. 2021 Table I (rat fe, from iv studies only)",
           note="rat 66%, against human 94% and dog 83% in the same table"),
    series(_fe, [10.0], [0.13], compound="amphetamine", route="po",
           citation="Dring LG, Smith RL, Williams RT. The metabolic fate of "
                    "amphetamine in man and other species. Biochem J "
                    "1970;116(3):425-435. DOI 10.1042/bj1160425",
           source="Dring et al. 1970 (oral 10 mg/kg, 24 h urine)",
           note="13% of dose as unchanged amphetamine; the main rat "
                "metabolite is conjugated 4-hydroxyamphetamine at 60%. "
                "Amphetamine's renal excretion is pH-dependent and this "
                "study does not report urine pH, so the row carries that "
                "uncertainty"),
    series(_fe, [5.0], [0.005], compound="methylphenidate", route="po",
           citation="Egger H, Bartlett F, Dreyfuss R, Karliner J. Metabolism "
                    "of methylphenidate in dog and rat. Drug Metab Dispos "
                    "1981;9(5):415-423",
           source="Egger et al. 1981",
           note="the paper says 'less than 1% of the dose was excreted as "
                "unchanged drug', so this is an UPPER BOUND entered at half "
                "of it; 63% of the dose came back in urine as total "
                "radioactivity, 35-40% of it as ritalinic acid"),
    series(_fe, [10.0], [0.0015], compound="naproxen", route="po",
           citation="Sugawara Y, Fujihara M, Miura Y, Hayashida K, Takahashi "
                    "T. Studies on the fate of naproxen II. Metabolic fate in "
                    "various animals and man. Chem Pharm Bull "
                    "1978;26(11):3312-3321. DOI 10.1248/cpb.26.3312",
           source="Sugawara et al. 1978",
           note="unchanged naproxen was 0.2% of the urinary radioactivity "
                "and total urinary excretion was 74.7% of the dose, so about "
                "0.15% of the dose; human unchanged is 1.3% of dose"),
    series(_fe, [10.0], [0.001], compound="ibuprofen", route="iv",
           citation="Bamfo NO et al. Pharm Res 2021;38:1139-1156. "
                    "DOI 10.1007/s11095-021-03062-4",
           source="Bamfo et al. 2021 Table I",
           note="the table gives rat 0%, entered at 0.001 because a fraction "
                "of exactly zero cannot be scored on a log scale and the "
                "measurement cannot distinguish zero from a tenth of a per "
                "cent. Mostly metabolism rather than reabsorption"),
)

OBSERVATIONS = flatten(_CMAX, _TMAX, _THALF, _KPUU, _KP_TOTAL, _FU, _CL,
                       _VSS, _FE, _F_ORAL)
