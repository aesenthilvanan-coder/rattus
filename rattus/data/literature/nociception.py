"""Nociception and analgesia in the rat.

Analgesia assays have a confound that no other domain has to the same degree:
a sedated or cataleptic animal fails to respond to a noxious stimulus for
reasons that have nothing to do with nociception.  So the corpus pairs every
analgesia row with the motor rows for the same compound and dose, and the
scorecard is asked whether the model separates them.  Haloperidol prolongs
tail-flick latency in a way that is entirely motor; morphine prolongs it at
doses that leave the rotarod intact.

The second structural feature is that thermal and mechanical thresholds, and
the two phases of the formalin response, respond differently to the same
drugs.  An NSAID does almost nothing to acute thermal latency and a great deal
to the second, inflammatory phase of the formalin test; an opioid affects
both.  A single "pain" variable cannot produce that, which is why the
endpoints are separate.
"""

from __future__ import annotations

from ._mk import flatten, row, series

_SRC = "consensus of rat nociceptive-assay literature"


def _n(measure: str, units: str, basis: str, window=(20.0, 60.0), route="ip",
       **kw):
    return row(endpoint=f"nociception.{measure}", units=units, basis=basis,
               route=route, window_min=window, strain="Sprague-Dawley",
               n=8, source=_SRC, **kw)


_TF = _n("tail_flick_latency", "fraction", "fraction_of_vehicle",
         conditions=("radiant heat", "10 s cutoff"))
_HP = _n("hot_plate_latency", "fraction", "fraction_of_vehicle",
         conditions=("52 C plate", "60 s cutoff"))
_VF = _n("von_frey_threshold", "fraction", "fraction_of_vehicle",
         conditions=("electronic von Frey", "naive paw"))
_VF_CFA = _n("von_frey_threshold_inflamed", "fraction", "fraction_of_vehicle",
             conditions=("complete Freund adjuvant 24 h", "ipsilateral paw"))
_FORM1 = _n("formalin_phase1", "fraction", "fraction_of_vehicle",
            window=(0.0, 10.0), conditions=("2.5% formalin intraplantar",))
_FORM2 = _n("formalin_phase2", "fraction", "fraction_of_vehicle",
            window=(20.0, 60.0), conditions=("2.5% formalin intraplantar",))
_SNL = _n("mechanical_allodynia_snl", "fraction", "fraction_of_vehicle",
          conditions=("spinal nerve ligation day 14", "neuropathic"))

_OPIOID = flatten(
    series(_TF, [1.0, 2.5, 5.0, 10.0], [1.25, 1.80, 2.60, 3.40],
           sems=[0.15, 0.2, 0.3, 0.4], compound="morphine"),
    series(_HP, [2.5, 5.0, 10.0], [1.50, 2.20, 3.10], compound="morphine"),
    series(_FORM1, [2.5, 5.0], [0.55, 0.32], compound="morphine"),
    series(_FORM2, [2.5, 5.0], [0.40, 0.20], compound="morphine"),
    series(_SNL, [2.5, 5.0], [1.60, 2.30], compound="morphine"),
    series(_TF, [0.02, 0.05, 0.1], [1.40, 2.30, 3.20], compound="fentanyl"),
    series(_TF, [5.0, 20.0], [1.20, 1.70], compound="tramadol"),
    series(_TF, [0.5, 2.0], [0.95, 0.92], compound="naloxone",
           note="no effect alone, and it reverses morphine: the pair is the "
                "mechanism test, not either row by itself"),
    series(_TF, [1.0, 5.0], [1.15, 1.45], compound="buprenorphine",
           note="partial agonism gives a ceiling well below morphine's"),
    series(_TF, [1.0, 5.0], [1.10, 1.35], compound="U-50488",
           note="kappa agonist; weaker thermal effect and strong sedation"),
)

_NON_OPIOID = flatten(
    series(_TF, [10.0, 30.0], [1.02, 1.08], compound="ibuprofen",
           note="almost nothing on acute thermal latency"),
    series(_FORM2, [10.0, 30.0], [0.70, 0.48], compound="ibuprofen",
           note="and a large effect on the inflammatory phase: one drug, two "
                "endpoints, opposite conclusions"),
    series(_VF_CFA, [10.0, 30.0], [1.40, 1.85], compound="ibuprofen"),
    series(_FORM2, [10.0, 30.0], [0.75, 0.55], compound="indomethacin"),
    series(_TF, [50.0, 150.0], [1.10, 1.25], compound="paracetamol"),
    series(_FORM2, [50.0, 150.0], [0.72, 0.52], compound="paracetamol"),
    series(_SNL, [10.0, 30.0], [1.70, 2.40], compound="gabapentin",
           note="effective in the neuropathic model and inactive in acute "
                "thermal nociception, the defining profile"),
    series(_TF, [30.0], [1.03], compound="gabapentin"),
    series(_SNL, [10.0, 30.0], [1.55, 2.10], compound="pregabalin"),
    series(_SNL, [10.0, 30.0], [1.45, 1.90], compound="duloxetine"),
    series(_SNL, [5.0, 20.0], [1.35, 1.75], compound="amitriptyline"),
    series(_TF, [10.0, 30.0], [1.12, 1.30], compound="desipramine",
           note="descending noradrenergic facilitation of analgesia"),
    series(_TF, [0.1, 0.5], [1.35, 1.90], compound="clonidine",
           note="alpha2 spinal analgesia, with sedation confounding the top dose"),
    series(_TF, [5.0, 20.0], [1.30, 1.70], compound="ketamine"),
    series(_SNL, [5.0, 20.0], [1.50, 2.00], compound="ketamine"),
    series(_TF, [1.0, 5.0], [1.25, 1.60], compound="WIN-55212-2"),
    series(_SNL, [1.0, 5.0], [1.45, 1.95], compound="WIN-55212-2"),
)

_CONFOUNDED = flatten(
    series(_TF, [0.5, 1.0], [1.45, 1.95], compound="haloperidol",
           note="a motor result read as analgesia: the catalepsy row for the "
                "same doses is in the corpus, and a model that reports "
                "analgesia here without flagging the motor state is wrong in "
                "exactly the way the assay is wrong"),
    series(_TF, [2.5, 5.0], [1.30, 1.70], compound="diazepam"),
    series(_TF, [20.0], [1.40], compound="pentobarbital"),
    series(_VF, [0.0], [1.0], compound="vehicle"),
    series(_VF, [1.0, 2.0], [0.90, 0.82], compound="amphetamine",
           note="stimulants lower mechanical thresholds, so a hyperactive "
                "animal is not an analgesic one"),
    series(_VF, [0.5, 2.0], [0.88, 0.78], compound="yohimbine"),
)

OBSERVATIONS = flatten(_OPIOID, _NON_OPIOID, _CONFOUNDED)
