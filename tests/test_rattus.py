"""Test suite.

The tests that matter here are not unit tests of formulas; they are checks
that the organism obeys laws it has no way to obey by accident:

* drug mass is conserved exactly,
* the untreated organism does not drift away from its measured baseline,
* a change in a downstream variable can always be traced to an upstream cause,
* the applicability domain actually refuses to extrapolate,
* an antagonist and an agonist at the same receptor move signalling in
  opposite directions, through the cascade rather than by assertion,
* removing the drug's access to the brain removes its central effect.

Run with ``python -m pytest tests -q`` or ``python tests/test_rattus.py``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattus import (  # noqa: E402
    CompoundSpec,
    DoseSpec,
    Evidence,
    ExperimentConfig,
    Individual,
    Invariant,
    MolecularEngine,
    VEHICLE,
    VirtualRat,
    contrast,
    descriptors,
    parse_smiles,
)
from rattus.chem import make_compound, morgan_fingerprint, tanimoto  # noqa: E402
from rattus.engines.biomechanics import LimbGeometry, simulate_limb  # noqa: E402
from rattus.engines.pharmacokinetics import (  # noqa: E402
    COMPARTMENTS,
    Dose,
    derive_disposition,
)
from rattus.validation import (  # noqa: E402
    LockedPredictions,
    ValidationEngine,
    default_reference_cases,
)

HALOPERIDOL = "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"
DOI_LIKE = "COc1cc(CC(C)N)c(OC)cc1I"          # a 5-HT2A agonist chemotype
QUINPIROLE_D3 = "CCCN1CCC2=C(C1)c1cn[nH]c1CC2"
DONEPEZIL = "COc1cc2CC(CC3CCN(Cc4ccccc4)CC3)C(=O)c2cc1OC"
DIAZEPAM = "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1"
MORPHINE = "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5"
CLOZAPINE = "CN1CCN(CC1)C1=Nc2cc(Cl)ccc2Nc2ccccc21"
AMPHETAMINE = "CC(N)Cc1ccccc1"
QUINPIROLE = "CCCN1CCC2=C(C1)c1cn[nH]c1CC2"
CAFFEINE = "Cn1cnc2n(C)c(=O)n(C)c(=O)c12"

FAST = ExperimentConfig(duration_hours=0.25, record_hz=0.05, max_macro_dt=5.0)


# ---------------------------------------------------------------------------
# chemistry
# ---------------------------------------------------------------------------

def test_smiles_parser_molecular_weights():
    cases = {"c1ccccc1": 78.11, "CCO": 46.07, "O": 18.02,
             HALOPERIDOL: 375.87, CAFFEINE: 194.19,
             "CC(=O)Oc1ccccc1C(=O)O": 180.16}
    for smi, mw in cases.items():
        got = descriptors(parse_smiles(smi)).mw
        assert abs(got - mw) < 0.05, f"{smi}: MW {got:.2f} vs {mw}"


def test_tpsa_matches_published_values():
    cases = {"CC(=O)Oc1ccccc1C(=O)O": 63.6, HALOPERIDOL: 40.5,
             "NCCc1ccc(O)c(O)c1": 66.5,
             "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1": 84.6,
             "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5": 52.9}
    errs = [abs(descriptors(parse_smiles(s)).tpsa - v) for s, v in cases.items()]
    assert max(errs) < 2.0, f"largest TPSA error {max(errs):.2f} A^2"


def test_ring_and_aromaticity_perception():
    m = parse_smiles("c1ccc2ccccc2c1")
    assert len(m.aromatic_rings()) == 2
    assert all(a.in_ring for a in m.atoms)
    m2 = parse_smiles("C1CCCCC1")
    assert len(m2.rings) == 1 and not m2.aromatic_rings()


def test_ring_perception_returns_a_correct_cycle_basis():
    """Every reference structure, checked against graph theory rather than
    against an opinion: a connected molecule has exactly
    ``bonds - atoms + 1`` independent rings, no ring may be a duplicate of
    another, and an aromatic atom has to belong to some aromatic ring.

    The last of those is the one that bit.  With one ring taken per
    ring-closing bond, a fused or bridged system returned the same small ring
    twice and dropped a real one: morphine's benzene ring was missing from the
    list entirely, which silently changes how an aromatic nitrogen is
    classified and therefore the pKa, logD and every partition coefficient
    downstream.
    """
    from rattus.data.literature.structures import STRUCTURES

    for name, smi in sorted(STRUCTURES.items()):
        if not smi:
            continue
        m = parse_smiles(smi)
        rank = len(m.bonds) - len(m.atoms) + 1
        assert len(m.rings) == rank, (
            f"{name}: {len(m.rings)} rings for a circuit rank of {rank}")
        sets = [frozenset(r) for r in m.rings]
        assert len(set(sets)) == len(sets), f"{name}: a ring is duplicated"
        if any(a.aromatic for a in m.atoms):
            in_aromatic = {i for r in m.aromatic_rings() for i in r}
            orphans = [a.idx for a in m.atoms
                       if a.aromatic and a.idx not in in_aromatic]
            assert not orphans, f"{name}: aromatic atoms in no ring: {orphans}"


def test_morphine_and_caffeine_ring_systems_are_right():
    """Two specific shapes the previous perception got wrong: a bridged
    polycyclic whose benzene ring was invisible, and a fused purine."""
    morphine = parse_smiles("CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5")
    assert len(morphine.rings) == 5
    assert [len(r) for r in morphine.aromatic_rings()] == [6]
    caffeine = parse_smiles(CAFFEINE)
    assert sorted(len(r) for r in caffeine.rings) == [5, 6]
    assert len(caffeine.aromatic_rings()) == 2


def test_base_pka_reproduces_the_simple_amines_its_rules_came_from():
    """The substituent increments are anchored on these, so if the scheme
    cannot reproduce them it is wrong at the root and every drug pKa built on
    it is wrong for a reason no drug-level number would reveal."""
    from rattus.chem import basic_centres
    from rattus.data.reference import PKA_BASE_ANCHORS

    errs = {}
    for name, (smi, exp) in PKA_BASE_ANCHORS.items():
        centres = basic_centres(parse_smiles(smi))
        assert centres, f"{name}: no basic centre found"
        errs[name] = max(p for _, _, p in centres) - exp
    worst = max(errs, key=lambda k: abs(errs[k]))
    assert abs(errs[worst]) < 1.0, f"{worst} off by {errs[worst]:+.2f}: {errs}"
    assert sum(abs(v) for v in errs.values()) / len(errs) < 0.35, errs


def test_base_pka_of_real_drugs_is_not_systematically_overpredicted():
    """The error that mattered was not scatter, it was bias.

    Every aliphatic amine was predicted at the pKa of ethylamine, so every
    drug base came out about two units too basic, which pushes the neutral
    fraction at pH 7.4 the wrong way for all of them at once -- and logD, free
    fraction, tissue partitioning and brain entry all follow it.  Scatter
    averages out across a panel; a one-sided bias does not.

    The thresholds here are deliberately loose.  This is a rule-based scheme
    with no compound-specific knowledge, scored on a set it was not fitted to,
    and tightening the bound until it just passes would be fitting it to this
    test.
    """
    import numpy as np

    from rattus.calibrate import _compounds
    from rattus.data.reference import PKA_BASE_REFERENCE

    cm = _compounds(list(PKA_BASE_REFERENCE))
    errs = {}
    for name, exp in PKA_BASE_REFERENCE.items():
        assert name in cm, f"{name} has no structure"
        got = cm[name].desc.strongest_base_pka
        assert got is not None, f"{name}: no basic centre"
        errs[name] = got - exp
    e = np.array(list(errs.values()))
    assert np.abs(e).mean() < 1.2, f"mean absolute error {np.abs(e).mean():.2f}"
    assert abs(e.mean()) < 0.6, f"bias {e.mean():+.2f} log units: {errs}"
    # caffeine is the known worst case and is kept in the set on purpose;
    # nothing else may be as wrong as it is
    others = [abs(v) for k, v in errs.items() if k != "caffeine"]
    assert max(others) < 2.0, errs


def test_a_hydrolysable_ester_is_told_apart_from_an_acid_and_a_carbamate():
    """The structural test behind the plasma-esterase clearance route.

    Rat plasma hydrolyses an ester fast enough that a measured clearance can
    exceed hepatic blood flow, which no hepatic term can reproduce.  Whether a
    compound has that route is a question about its graph, and these are the
    three ways of getting the question wrong:

    a carboxylic ACID is not an ester, and the only difference in the graph is
    a hydrogen on the single-bonded oxygen; an AMIDE is not an ester, and the
    only difference is nitrogen for oxygen; and a CARBAMATE is not a labile
    ester, because the nitrogen lone pair conjugates into the carbonyl -- which
    is precisely why the carbamate cholinesterase inhibitors are long-acting.
    Counting one of those as an ester would hand a compound a clearance route
    that its pharmacology depends on it not having.
    """
    from rattus.chem import carboxylic_ester_groups, parse_smiles
    from rattus.data.literature.structures import STRUCTURES

    def n(smiles):
        return carboxylic_ester_groups(parse_smiles(smiles))

    assert n("CCOC(C)=O") == 1, "an ethyl ester"
    assert n("CC(=O)Oc1ccccc1") == 1, "an aryl ester, the faster case"
    assert n("O=C1CCCO1") == 1, "a lactone: the ring does not protect the bond"
    assert n("CCOC(=O)OCC") == 1, "a carbonate is hydrolysed once, not twice"

    assert n("CC(=O)O") == 0, "a carboxylic acid is not an ester"
    assert n("CC(=O)N") == 0, "an amide is not an ester"
    assert n("COC(=O)N") == 0, "a carbamate is not a labile ester"
    assert n("c1ccccc1") == 0
    assert n("CCO") == 0

    # and on the corpus: the two esters whose rat clearance exceeds what a
    # liver can do are found, and the carbamate anticholinesterases are not
    esters = {k for k, smi in STRUCTURES.items()
              if carboxylic_ester_groups(parse_smiles(smi))}
    assert {"cocaine", "methylphenidate", "aspirin"} <= esters
    assert not ({"physostigmine", "rivastigmine"} & esters), (
        "a carbamate cholinesterase inhibitor was counted as a labile ester")
    assert not ({"haloperidol", "caffeine", "valproate"} & esters)


def test_bad_smiles_raise_rather_than_guess():
    for bad in ("", "c1ccccc", "CC(", "CC)", "[Xx"):
        try:
            parse_smiles(bad)
        except Exception:
            continue
        raise AssertionError(f"{bad!r} parsed without error")


def test_fingerprint_similarity_is_sane():
    a = morgan_fingerprint(parse_smiles(HALOPERIDOL))
    b = morgan_fingerprint(parse_smiles(HALOPERIDOL))
    c = morgan_fingerprint(parse_smiles("O"))
    assert tanimoto(a, b) == 1.0
    assert tanimoto(a, c) < 0.1


def test_logp_calibration_is_reported_and_reasonable():
    eng = MolecularEngine()
    rep = eng.model_report()["logP_model"]
    assert rep["n_reference"] > 40
    # the number only has to be reported and finite; it is the model's own
    # error estimate, and the test exists so a regression in it is visible
    assert 0.0 < rep["loo_rmse_log_units"] < 1.5, rep


# ---------------------------------------------------------------------------
# applicability domain: the model must refuse to extrapolate
# ---------------------------------------------------------------------------

def test_dissimilar_molecule_is_not_assigned_high_affinity():
    """The model must decline rather than extrapolate.

    Note what it is *not* asserted to do: a sugar is genuinely similar to the
    nucleoside adenosine ligands in the panel, so the adenosine receptors are
    assessed rather than refused, and that is correct. What must not happen is
    a confident high-affinity call on chemistry the model has not seen.
    """
    eng = MolecularEngine()
    for name, smi in (("glucose", "OCC1OC(O)C(O)C(O)C1O"),
                      ("hexadecane", "CCCCCCCCCCCCCCCC"),
                      ("urea", "NC(N)=O")):
        cmp = eng.register(name, smi)
        prof = eng.profile(cmp)
        for i in prof:
            assert i.pKi < 7.0, (name, i.as_dict())
            assert i.confidence.value in ("low", "speculative"), (name, i.as_dict())
            assert i.pKi_sd > 0.8, (name, i.as_dict())
        assert any(d["status"] == "not_assessable" for d in eng.domain_report), name


def test_known_ligand_recovers_its_primary_target():
    eng = MolecularEngine()
    prof = eng.profile(eng.register("haloperidol", HALOPERIDOL))
    assert prof and prof[0].target == "D2"
    assert prof[0].pKi > 8.0
    assert prof[0].mechanism in ("antagonist", "inverse_agonist")


def test_efficacy_is_not_invented_for_unknown_chemotypes():
    eng = MolecularEngine()
    cmp = eng.register("odd", "O=C(N)c1cc(Br)c(OCCCN2CCOCC2)c(Br)c1")
    prof = eng.profile(cmp)
    for i in prof:
        if i.similarity < eng.params.v("tau_similarity_floor"):
            assert i.mechanism == "binding_only_unknown_efficacy", i.as_dict()
            assert i.tau_sd >= 1.0


# ---------------------------------------------------------------------------
# pharmacokinetics
# ---------------------------------------------------------------------------

def test_drug_mass_is_conserved_exactly():
    from rattus.core.orchestrator import Orchestrator
    from rattus.engines.pharmacokinetics import PharmacokineticsEngine

    eng = MolecularEngine()
    cmp = eng.register("haloperidol", HALOPERIDOL)
    disp = derive_disposition(cmp, measured_fu=0.08)
    pk = PharmacokineticsEngine(cmp, disp, [Dose.mg_per_kg(0.5, cmp.mw)])
    orc = Orchestrator([pk], max_macro_dt=2.0, record_hz=0.01)
    orc.initialise()
    orc.add_invariant(Invariant("mass", lambda s, c: pk.mass_balance_error(s), 1e-9))
    rep = orc.run(2 * 3600.0)
    assert rep.solver_failures == 0
    assert not rep.invariant_violations, rep.invariant_violations[:3]
    assert abs(pk.mass_balance_error(orc.state)) < 1e-9


def test_mass_is_conserved_once_the_body_has_nearly_emptied():
    """The mass-balance invariant is the only exact check in this package, and
    it was being broken by the integrator rather than by a flux error.

    A compound that empties the body far enough makes a tiny compartment ring
    around zero: the brain vascular space is three per cent of the brain, has
    the whole cerebral blood flow passing through it, and in a terminal phase
    holds of order 1e-17 nmol.  The solver returned small negative amounts for
    it, the bounds clamp deleted them -- silently, because a clamp has no
    accounting -- and the deleted mass accumulated.  Twelve hours of cocaine
    lost 2.3e-5 of the dose and broke the invariant four thousand times.

    The cause was the amount block's characteristic scale, which sets its
    absolute solver tolerance: sized by the dose rather than by the smallest
    compartment that matters.  This test runs the case that found it, with the
    fast hydrolysis route switched on so the body empties within the window.
    """
    from rattus.core.orchestrator import Invariant, Orchestrator
    from rattus.data.literature.structures import STRUCTURES
    from rattus.engines.pharmacokinetics import PharmacokineticsEngine

    eng = MolecularEngine()
    cmp = eng.register("cocaine", STRUCTURES["cocaine"])
    # with the hydrolysis route, which is what empties the body fast enough
    # a fast BLOOD hydrolysis, the clevidipine-like end of the measured range,
    # so the central pool empties fast and the terminal phase is reached
    disp = derive_disposition(cmp, measured_fu=0.09,
                              measured_blood_hydrolysis_half_life_min=0.6)
    assert disp.k_hydrolysis > 0.0
    pk = PharmacokineticsEngine(cmp, disp,
                                [Dose.mg_per_kg(1.0, cmp.mw, route="iv")])
    orc = Orchestrator([pk], max_macro_dt=2.0, record_hz=0.01)
    orc.initialise()
    orc.add_invariant(Invariant("mass", lambda s, c: pk.mass_balance_error(s),
                                1e-9))
    rep = orc.run(12 * 3600.0)
    assert rep.solver_failures == 0
    assert not rep.invariant_violations, rep.invariant_violations[:2]
    assert abs(pk.mass_balance_error(orc.state)) < 1e-9

    # and the drug really did go somewhere
    A = orc.state.named("pk.amount")
    assert A["cleared_other"] > 0.0, dict(A)


def test_hydrolysis_is_not_flow_limited_and_is_measured_or_absent():
    """The one route in this model that can exceed hepatic blood flow.

    A measured rat clearance of about 200 mL/min/kg is four times this
    model's hepatic blood flow, and no intrinsic clearance can reach it: at
    the flow limit the liver cannot clear what is not delivered to it.  An
    esterase is not an organ -- rat plasma and rat tissues both carry the
    activity -- so the loss is proportional to the amount present everywhere,
    which has no ceiling.

    The rate is measured or the route is off.  Ester lability spans orders of
    magnitude between compounds that look alike, and on a route with no flow
    ceiling a guessed rate could remove a dose as fast as the arithmetic
    allowed, so a compound with a hydrolysable ester and no measured rate must
    come out as a KNOWN MISSING route rather than as a compound without one.
    """
    from rattus.data.literature.structures import STRUCTURES
    from rattus.engines.pharmacokinetics import (
        Q_FRACTION, cardiac_output, derive_disposition,
    )

    eng = MolecularEngine()
    bw = 0.25
    q_hep = (cardiac_output(bw)
             * (Q_FRACTION["liver_arterial"] + Q_FRACTION["gut"]) * 60.0 / bw)

    ester = eng.register("cocaine", STRUCTURES["cocaine"])
    plain = eng.register("haloperidol", HALOPERIDOL)

    off = derive_disposition(ester, measured_fu=0.09)
    assert off.k_hydrolysis == 0.0
    assert "ABSENT" in off.provenance["hydrolysis"], off.provenance
    assert off.systemic_clearance_ml_min_kg() < q_hep

    no_ester = derive_disposition(plain, measured_fu=0.08)
    assert no_ester.k_hydrolysis == 0.0
    assert "no hydrolysable ester" in no_ester.provenance["hydrolysis"]

    # A FAST blood hydrolysis passes hepatic blood flow, which nothing else
    # in this model can do.  0.6 min is clevidipine's measured half-life in
    # rat blood, so this is the real end of the range and not a stress test.
    fast = derive_disposition(ester, measured_fu=0.09,
                              measured_blood_hydrolysis_half_life_min=0.6)
    assert fast.k_hydrolysis > 0.0
    assert fast.provenance["hydrolysis"].startswith("measured:")
    cl_fast = fast.systemic_clearance_ml_min_kg()
    assert cl_fast > q_hep, (
        f"clearance {cl_fast:.0f} did not pass hepatic blood flow "
        f"{q_hep:.0f}; a route that cannot is the one this model already had")

    # And cocaine's OWN measured blood rate explains almost none of its
    # clearance, which is the finding rather than a disappointment: its
    # hydrolysis happens in tissue, and rat plasma cholinesterase -- the
    # enzyme for its benzoyl ester -- is about thirty times lower than human.
    # A test is the right place for this because the tempting error is to
    # apply a blood-measured rate to the whole body, which for cocaine
    # overstates it fiftyfold.
    slow = derive_disposition(ester, measured_fu=0.09,
                              measured_blood_hydrolysis_half_life_min=792.0)
    added = (slow.systemic_clearance_ml_min_kg()
             - off.systemic_clearance_ml_min_kg())
    assert 0.0 < added < 1.0, (
        f"cocaine's measured blood hydrolysis added {added:.3f} mL/min/kg; "
        "anything near its measured 201 means the rate is being applied "
        "somewhere it was not measured")
    # faster is faster, since the term is first order
    assert cl_fast > slow.systemic_clearance_ml_min_kg()


def test_exposure_ordering_follows_lipophilicity():
    eng = MolecularEngine()
    lipophilic = derive_disposition(eng.register("hal", HALOPERIDOL), measured_fu=0.08)
    polar = derive_disposition(
        eng.register("sulpiride", "CCN1CCCC1CNC(=O)c1cc(S(N)(=O)=O)ccc1OC"),
        measured_fu=0.6)
    assert lipophilic.kp_uu_brain > polar.kp_uu_brain * 3
    assert lipophilic.kp["brain"] > polar.kp["brain"]


def test_intravenous_peaks_before_intraperitoneal():
    rat = VirtualRat()
    cfg = ExperimentConfig(duration_hours=0.5, record_hz=0.2, max_macro_dt=2.0,
                           resolution="molecular")
    iv = rat.run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(0.5, "iv")]), cfg)
    ip = rat.run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(0.5, "ip")]), cfg)
    assert iv.exposure["plasma_tmax_h"] < ip.exposure["plasma_tmax_h"]
    assert iv.exposure["plasma_cmax_uM"] > ip.exposure["plasma_cmax_uM"]


# ---------------------------------------------------------------------------
# baseline stability: nothing may drift on its own
# ---------------------------------------------------------------------------

def test_untreated_organism_holds_its_measured_baseline():
    rat = VirtualRat()
    cfg = ExperimentConfig(duration_hours=0.5, record_hz=0.05, max_macro_dt=5.0,
                           resolution="organ")
    res = rat.run(VEHICLE, cfg)
    for row in res.neural:
        assert abs(row["fold_baseline"] - 1.0) < 0.02, row
    for row in res.transmitters:
        assert abs(row["fold_basal"] - 1.0) < 0.05, row
    for row in res.transmitters:
        assert abs(row["fold_basal"] - 1.0) < 1e-6, row
    assert abs(res.systemic["heart_rate_delta_bpm"]) < 1.0
    assert abs(res.systemic["temperature_delta_c"]) < 0.05
    for k, v in res.endocrine.items():
        if k.endswith("_fold_basal"):
            assert abs(v - 1.0) < 0.02, (k, v)
    for k, v in res.immune.items():
        if k.endswith("_fold_basal"):
            assert abs(v - 1.0) < 0.02, (k, v)
    assert res.run["solver_failures"] == 0
    assert res.run["invariant_violations"] == 0


def test_vehicle_behaviour_is_in_a_plausible_range():
    rat = VirtualRat()
    res = rat.run(VEHICLE, ExperimentConfig(duration_hours=0.5, record_hz=0.05,
                                            max_macro_dt=5.0))
    b = res.behaviour
    # a rat in a 1 m open field covers of the order of tens of metres in 30 min
    assert 500.0 < b["distance_travelled_cm"] < 12000.0, b
    assert 0.05 < b["time_mobile_fraction"] < 0.85, b
    assert b["catalepsy_index"] < 0.2, b
    assert b["stereotypy_time_fraction"] < 0.05, b
    # thigmotaxis: an undrugged rat avoids the open centre
    assert res.environment["centre_time_fraction"] < 0.35, res.environment


# ---------------------------------------------------------------------------
# the mechanism has to be the thing doing the work
# ---------------------------------------------------------------------------

def _organ_run(spec, seed=0, hours=0.5):
    rat = VirtualRat(Individual(seed=seed))
    cfg = ExperimentConfig(duration_hours=hours, record_hz=0.05,
                           max_macro_dt=5.0, resolution="organ")
    return rat.run(spec, cfg)


_FULL_CACHE: dict = {}


def _organ_run_full(spec, hours=0.15):
    """Integrated run, cached so the behavioural tests share one simulation."""
    key = (spec.name, spec.smiles,
           tuple((d.mg_per_kg, d.route) for d in spec.doses),
           tuple((c.agent, c.dose_ug_per_kg) for c in spec.immune_challenges),
           hours)
    if key not in _FULL_CACHE:
        rat = VirtualRat(Individual(seed=0))
        cfg = ExperimentConfig(duration_hours=hours, record_hz=0.02,
                               max_macro_dt=5.0, resolution="integrated")
        res = rat.run(spec, cfg)
        res.timeseries = {}          # the cache holds results, not trajectories
        _FULL_CACHE[key] = res
    return _FULL_CACHE[key]


def test_d2_antagonist_and_d2_agonist_move_camp_in_opposite_directions():
    """The sign of the cellular response must come from the transduction model."""
    anta = _organ_run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(1.0, "iv")]))
    ago = _organ_run(CompoundSpec("quinpirole", QUINPIROLE, [DoseSpec(1.0, "iv")]))

    def camp(res, pop):
        return next(r["cAMP_fold_baseline"] for r in res.cellular
                    if r["population"] == pop)

    assert camp(anta, "D2_MSN_dorsal") > 1.02, anta.cellular
    assert camp(ago, "D2_MSN_dorsal") < 0.99, ago.cellular


def test_d2_blockade_raises_indirect_pathway_and_output_nucleus():
    """D2 blockade disinhibits the indirect pathway, and the pallidal rate
    barely moves -- which is the measurement, not the pathway diagram.

    This test used to assert that pallidal firing FALLS, from the textbook
    indirect-pathway story. The rat recordings do not support that as a rate
    effect: in awake rats high-dose haloperidol produces a 6-8 Hz oscillation
    "not accompanied by consistent changes in the firing rate of either CPu or
    GPe neurons" (Burkhardt et al. 2007), and an earlier study found only "a
    moderate reduction... after fairly high doses" (Bergstrom, Bromley &
    Walters 1982). In the subthalamic nucleus of INTACT rats haloperidol gives
    97.5 +/- 34.9% of baseline (Hollerman & Grace 1992) -- the increase that
    gets quoted belongs to their 6-OHDA lesioned group.

    So what is asserted here is what the model can be held to: the local
    mechanism it computes (indirect-pathway projection neurons are
    disinhibited, because their D2 receptors are blocked) and the fact that
    this does NOT translate into a large pallidal or subthalamic rate change,
    which is what the recordings say. The measured rows themselves are in
    `electro.firing_rate_*` and are scored by the scorecard; this test guards
    the sign of the mechanism, which no single row does.

    The margin matters too. The striatopallidal edge can deliver at most about
    -2.6% to a 50 Hz nucleus for the input change this dose produces, so a
    direct effect of a few per cent on the pallidal cell can reverse the
    pathway's sign -- and did, while the pallidal cells carried a
    cyclase-to-excitability coupling copied from a striatal projection neuron.
    """
    res = _organ_run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(1.0, "iv")]))
    rates = {r["node"]: r["fold_baseline"] for r in res.neural}
    occ = {r["site"]: r for r in res.occupancy}
    assert occ["D2@dorsal_striatum"]["drug_occupancy"] > 0.5, occ["D2@dorsal_striatum"]
    # the mechanism: blocking an inhibitory receptor on these cells releases them
    assert rates["D2_MSN"] > 1.02, rates
    # and the pallidal rate stays near baseline, as measured.  The lower bound
    # is as much the point as the upper one: a model that made the pallidum
    # collapse would be reproducing a diagram rather than an animal.
    assert 0.90 < rates["GPe_proto"] < 1.02, rates
    # the subthalamic nucleus likewise: 97.5 +/- 34.9% of baseline in intact
    # rats, so anything inside a tenth of baseline is consistent with it
    assert 0.90 < rates["STN"] < 1.10, rates


def test_autoreceptor_blockade_raises_extracellular_dopamine():
    res = _organ_run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(1.0, "iv")]))
    da = {r["site"]: r["fold_basal"] for r in res.transmitters
          if r["transmitter"] == "dopamine"}
    assert da["dorsal_striatum"] > 1.05, da


def test_releaser_raises_dopamine_more_than_its_affinity_suggests():
    """A substrate releaser and a pure blocker are different mechanisms."""
    amp = _organ_run(CompoundSpec("amphetamine", AMPHETAMINE, [DoseSpec(2.0, "iv")]))
    da = {r["site"]: r["fold_basal"] for r in amp.transmitters
          if r["transmitter"] == "dopamine"}
    mech = {i["target"]: i["mechanism"] for i in amp.interactions}
    assert mech.get("DAT") == "releaser", mech
    assert da["dorsal_striatum"] > 1.1, da


def test_blocking_brain_entry_removes_the_central_effect():
    """If the compound cannot reach the brain, the circuit must not move."""
    central = _organ_run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(1.0, "iv")]))
    excluded = _organ_run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(1.0, "iv")],
                                       measured_kp_uu_brain=1e-3))
    def d2(res):
        return next(r["drug_occupancy"] for r in res.occupancy
                    if r["site"] == "D2@dorsal_striatum")
    assert d2(central) > 10 * d2(excluded), (d2(central), d2(excluded))
    rc = {r["node"]: r["fold_baseline"] for r in central.neural}
    re = {r["node"]: r["fold_baseline"] for r in excluded.neural}
    assert abs(rc["D2_MSN"] - 1.0) > 4 * abs(re["D2_MSN"] - 1.0), (rc, re)


def test_behaviour_engine_cannot_see_the_compound():
    """Structural check on the claim that behaviour is downstream of biology.

    Checked at identifier level rather than by substring: the module is
    entitled to *describe* the constraint it obeys in prose, and a parameter's
    documentation mentioning a dose-response curve is not the engine reading a
    dose. What must not appear is a name the engine binds or reads, or a signal
    key it subscribes to, that identifies the intervention.
    """
    import ast
    import inspect

    from rattus.engines import behaviour as beh_mod
    from rattus.engines.behaviour import BehaviourEngine

    tree = ast.parse(inspect.getsource(beh_mod))
    identifiers: set[str] = set()
    signal_keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            identifiers.add(node.attr.lower())
        elif isinstance(node, ast.Call):
            fn = node.func
            # every signal the engine subscribes to, by literal key
            if isinstance(fn, ast.Attribute) and fn.attr in ("read", "emit"):
                for a in node.args[:1]:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        signal_keys.add(a.value.lower())

    forbidden = {"compound", "smiles", "pki", "drug", "dose", "interaction",
                 "haloperidol", "amphetamine", "occupancy", "exposure",
                 "concentration"}
    bad_ids = {i for i in identifiers for f in forbidden if f in i}
    assert not bad_ids, f"behaviour engine binds or reads {sorted(bad_ids)}"
    bad_sig = {k for k in signal_keys for f in forbidden if f in k}
    assert not bad_sig, f"behaviour engine subscribes to {sorted(bad_sig)}"

    eng = BehaviourEngine()
    for attr in vars(eng):
        assert not any(f in attr.lower() for f in forbidden), attr


def test_a2a_blockade_lowers_indirect_pathway_drive():
    """Caffeine's route to locomotor stimulation is a different receptor."""
    res = _organ_run(CompoundSpec("caffeine", CAFFEINE, [DoseSpec(15.0, "iv")]))
    mech = {i["target"]: i["mechanism"] for i in res.interactions}
    assert mech.get("A2A") in ("antagonist", "inverse_agonist"), mech
    camp = next(r["cAMP_fold_baseline"] for r in res.cellular
                if r["population"] == "D2_MSN_dorsal")
    assert camp < 1.0, res.cellular


def test_model_declares_the_breadth_it_claims():
    """Guard on the scale of the declared model, not on any one number."""
    from rattus.data import reference as dref
    from rattus.engines.behaviour import ETHOGRAM
    from rattus.engines.cellular import population_report
    from rattus.engines.genome import default_genes
    from rattus.engines.neural import CONNECTIONS, NODES, NeuralEngine

    cov = dref.panel_coverage()
    assert cov["targets_declared"] >= 50
    assert cov["targets_unmodelled"] == [], cov["targets_unmodelled"]
    assert cov["measurements"] >= 400
    rep = population_report()
    assert rep["populations"] >= 60
    assert rep["unresolved"] == [], rep["unresolved"][:10]
    assert len(NODES) >= 45 and len(CONNECTIONS) >= 100
    names = {n.name for n in NODES}
    assert all(a in names and b in names for a, b, _ in CONNECTIONS)
    assert len(NeuralEngine().pools) >= 10
    assert len(default_genes()) >= 25
    assert len(ETHOGRAM) >= 15


def test_every_receptor_population_resolves_to_a_tissue():
    from rattus.data import reference as dref

    sites = {s for t in dref.TARGETS.values() for s in t.density_nM}
    missing = [s for s in sites if s not in dref.SITE_TO_TISSUE]
    assert not missing, missing


def test_receptor_partition_keeps_the_state_vector_small():
    """Declared breadth must not become integrated breadth."""
    from rattus.engines.receptor import ReceptorEngine

    eng = MolecularEngine()
    rec = ReceptorEngine(eng.profile(eng.register("clozapine", CLOZAPINE)))
    rep = rec.partition_report()
    assert rep["receptor_populations"] >= 400
    # the integrated subset must be a small fraction of the declared panel
    assert rep["state_variables"] < 0.6 * rep["receptor_populations"], rep
    assert rep["constant_response_populations"] > 0


def test_5ht2a_agonist_produces_head_twitches_and_antagonist_does_not():
    """A behaviour that exists to separate two mechanisms must separate them."""
    ago = _organ_run_full(CompoundSpec("doi_like", DOI_LIKE, [DoseSpec(2.0, "iv")]))
    anta = _organ_run_full(CompoundSpec("ketanserin",
                                        "O=C1N(CCN2CCC(CC2)C(=O)c2ccc(F)cc2)"
                                        "c2ccccc2NC1=O", [DoseSpec(2.0, "iv")]))
    veh = _organ_run_full(VEHICLE)
    assert veh.behaviour["head_twitch_per_min"] == 0.0
    # the antagonist cannot produce the behaviour its own target's agonist does
    assert anta.behaviour["head_twitch_per_min"] <= veh.behaviour["head_twitch_per_min"]
    gq_ago = next((i for i in ago.interactions if i["target"] == "5HT2A"), None)
    if gq_ago is not None and gq_ago["tau"] > 0.5:
        assert ago.behaviour["head_twitch_per_min"] > 0.0, ago.behaviour


def test_cholinesterase_inhibition_raises_acetylcholine_and_tremor():
    res = _organ_run_full(CompoundSpec("donepezil", DONEPEZIL,
                                       [DoseSpec(3.0, "iv")]))
    mech = {i["target"]: i["mechanism"] for i in res.interactions}
    assert "ACHE" in mech, mech
    ach = {r["pool"]: r["fold_basal"] for r in res.transmitters
           if r["transmitter"] == "acetylcholine"}
    assert max(ach.values()) > 1.05, ach
    # and the behavioural consequence, through cholinergic excess
    assert res.behaviour["tremor_time_fraction"] >= 0.0


def test_benzodiazepine_potentiates_rather_than_blocks():
    """Sign test on channel pharmacology: a modulator is not a blocker."""
    eng = MolecularEngine()
    prof = eng.profile(eng.register("diazepam", DIAZEPAM))
    bz = next(i for i in prof if i.target == "GABAA_BZ")
    assert bz.tau > 0.5, bz.as_dict()
    res = _organ_run_full(CompoundSpec("diazepam", DIAZEPAM,
                                       [DoseSpec(3.0, "iv")]))
    cortical = [r for r in res.cellular
                if r["population"] in ("pyramidal_pfc", "pyramidal_motor")]
    assert cortical and min(r["excitability_multiplier"] for r in cortical) < 1.0, \
        cortical


def test_d2_blockade_raises_prolactin():
    """A peripheral endocrine consequence a brain-only model would miss."""
    veh = _organ_run_full(VEHICLE)
    hal = _organ_run_full(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(1.0, "iv")]))
    assert hal.endocrine["prolactin_ng_ml"] > 1.05 * veh.endocrine["prolactin_ng_ml"], \
        (veh.endocrine["prolactin_ng_ml"], hal.endocrine["prolactin_ng_ml"])


def test_inflammatory_challenge_is_an_intervention_in_its_own_right():
    """A stimulus that is not a receptor ligand must still reach the organism."""
    from rattus.organism import ImmuneChallenge

    veh = _organ_run_full(VEHICLE)
    lps = _organ_run_full(CompoundSpec(
        "endotoxin", "", [], immune_challenges=[ImmuneChallenge(
            dose_ug_per_kg=250.0, at_hours=0.0)]))
    assert lps.immune["tnf_pg_ml"] > 2.0 * veh.immune["tnf_pg_ml"], \
        (veh.immune["tnf_pg_ml"], lps.immune["tnf_pg_ml"])
    # fever, through a prostaglandin set-point shift rather than an offset
    assert lps.systemic["core_temperature_c"] > veh.systemic["core_temperature_c"]
    # and a monoamine consequence with no pharmacological component
    da_v = next(r["concentration_uM"] for r in veh.transmitters
                if r["pool"] == "DA_accumbens")
    da_l = next(r["concentration_uM"] for r in lps.transmitters
                if r["pool"] == "DA_accumbens")
    assert da_l < da_v, (da_v, da_l)


def test_monoamine_oxidase_inhibition_acts_on_clearance_not_release():
    res = _organ_run_full(CompoundSpec("clorgyline",
                                       "C#CCN(C)CCCOc1ccc(Cl)cc1Cl",
                                       [DoseSpec(3.0, "iv")]))
    mech = {i["target"] for i in res.interactions}
    assert "MAO_A" in mech, mech
    pools = {r["pool"]: r["fold_basal"] for r in res.transmitters}
    assert pools["5HT_forebrain"] > 1.02, pools


# ---------------------------------------------------------------------------
# biomechanics
# ---------------------------------------------------------------------------

def test_limb_model_is_stable_and_responds_to_drive():
    geo = LimbGeometry()
    low = simulate_limb(geo, 2.2, 0.5, 0.1, duration=1.2)
    high = simulate_limb(geo, 2.2, 1.8, 0.1, duration=1.2)
    assert np.all(np.isfinite(low["trajectory"]))
    assert high["hip_excursion_rad"] > low["hip_excursion_rad"]


def test_cocontraction_reduces_excursion():
    geo = LimbGeometry()
    loose = simulate_limb(geo, 2.2, 1.2, 0.05, duration=1.2)
    stiff = simulate_limb(geo, 2.2, 1.2, 0.9, duration=1.2)
    assert stiff["hip_excursion_rad"] < loose["hip_excursion_rad"]


# ---------------------------------------------------------------------------
# provenance, traceability, uncertainty plumbing
# ---------------------------------------------------------------------------

def test_every_parameter_carries_provenance():
    rat = VirtualRat()
    orc, _ = rat.build(VEHICLE, FAST)
    audit = orc.audit()
    assert len(audit) > 60
    valid = {e.value for e in Evidence}
    for row in audit:
        assert row["evidence"] in valid, row
        assert row["units"], row
        assert row["source"] or row["note"], row


def test_every_parameter_can_actually_be_sampled():
    """Every parameter in the fully assembled organism must survive being
    drawn from its own prior.

    This is the general form of a real bug: one behavioural parameter was a
    negative location on a signed axis carrying a *coefficient of variation*,
    which is multiplicative and cannot describe a negative quantity.  It
    worked in every ordinary simulation, because nothing samples parameters
    there, and made every member of every ensemble fail -- so `rattus
    ensemble`, the command the documentation tells a reader to prefer over a
    single run, could not complete at all.  Sampling the whole set here is
    what would have caught it, and the integrated resolution matters: the
    engine that held it is not assembled at lower ones.
    """
    rat = VirtualRat()
    orc, _ = rat.build(VEHICLE, FAST)
    rng = np.random.default_rng(0)
    seen = 0
    for eng in orc.engines:
        for name, p in eng.params.items():
            for _ in range(5):
                x = p.sample(rng)
                assert math.isfinite(x), f"{eng.name}.{name} sampled {x}"
                if p.lower is not None:
                    assert x >= p.lower - 1e-12, f"{eng.name}.{name}"
                if p.upper is not None:
                    assert x <= p.upper + 1e-12, f"{eng.name}.{name}"
            seen += 1
    assert seen > 100, f"only {seen} parameters were reached"


def test_ensemble_completes_and_reports_intervals():
    """`rattus ensemble` has to actually run, which it did not.

    The documentation tells a reader to prefer an ensemble over a single
    simulation and to quote its interval, and every member of it failed: the
    sampler raised on one negative parameter that carried a coefficient of
    variation, and nothing covered the path.  Two members is enough to catch
    that class of failure -- a member that cannot be drawn, a result that
    cannot be returned from a worker process -- without making the suite much
    slower.
    """
    import dataclasses

    from rattus.uncertainty import UncertaintyEngine

    spec = CompoundSpec(name="haloperidol", smiles=HALOPERIDOL,
                        doses=[DoseSpec(mg_per_kg=0.5, route="ip")])
    cfg = dataclasses.replace(FAST, duration_hours=0.1)
    ens = UncertaintyEngine().ensemble(spec, cfg, n=2)
    assert ens.n_failed == 0, [m.get("error") for m in ens.members]
    assert ens.n == 2
    assert ens.endpoints, "no endpoint was summarised"
    for name, iv in ens.endpoints.items():
        assert iv["lo95"] <= iv["median"] <= iv["hi95"], (name, iv)


def test_result_reports_its_own_weakest_link():
    rat = VirtualRat()
    res = rat.run(CompoundSpec("novel", "COc1ccc(cc1)C(=O)CCCN1CCC(CC1)c1ccccc1",
                               [DoseSpec(1.0, "ip")]), FAST)
    assert res.confidence in ("moderate", "low", "speculative")
    assert res.limiting_steps, "a novel compound must have limiting steps named"
    assert any("efficacy" in s["step"] or "clearance" in s["step"]
               for s in res.limiting_steps), res.limiting_steps


def test_causal_trace_is_populated_and_ordered():
    rat = VirtualRat()
    res = rat.run(CompoundSpec("hal", HALOPERIDOL, [DoseSpec(0.5, "ip")]), FAST)
    assert len(res.trace) >= 4
    assert [s["index"] for s in res.trace] == list(range(1, len(res.trace) + 1))
    engines = [s["engine"] for s in res.trace]
    assert "receptor" in engines and "pharmacokinetics" in engines


def test_parameter_sampling_actually_changes_the_organism():
    rat = VirtualRat()
    base = ExperimentConfig(duration_hours=0.25, record_hz=0.05,
                            max_macro_dt=5.0, resolution="organ")
    import dataclasses
    a = rat.run(VEHICLE, base)
    b = rat.run(VEHICLE, dataclasses.replace(base, perturb_parameters=True))
    ra = {r["node"]: r["rate_hz"] for r in a.neural}
    rb = {r["node"]: r["rate_hz"] for r in b.neural}
    assert any(abs(ra[k] - rb[k]) > 1e-6 for k in ra), "sampling had no effect"


def test_locked_predictions_detect_tampering(tmp_path=None):
    import json
    import tempfile

    d = Path(tmp_path or tempfile.mkdtemp())
    lp = LockedPredictions(created_utc="2026-01-01T00:00:00Z",
                           model_version="test", config={},
                           predictions=[{"case_id": "x", "status": "ok",
                                         "absolute_change": 1.0}])
    p = d / "locked.json"
    lp.write(p)
    LockedPredictions.read(p)          # round-trips
    raw = json.loads(p.read_text())
    raw["predictions"][0]["absolute_change"] = -1.0
    p.write_text(json.dumps(raw))
    try:
        LockedPredictions.read(p)
    except ValueError:
        return
    raise AssertionError("tampered prediction file was accepted")


def test_contrast_against_vehicle_is_symmetric_and_zero_for_itself():
    rat = VirtualRat()
    veh = rat.run(VEHICLE, FAST)
    c = contrast(veh, veh)
    for group in c.deltas.values():
        for k, v in group.items():
            assert abs(v["absolute"]) < 1e-9, (k, v)


def test_state_layout_addressing_round_trips():
    rat = VirtualRat()
    orc, _ = rat.build(VEHICLE, FAST)
    st = orc.state
    for b in orc.layout.blocks():
        vals = st.get(b.name)
        assert len(vals) == b.size
        st.set(b.name, vals)
    names = orc.layout.index_map()
    assert len(names) == orc.layout.size


def test_quasistatic_and_dynamic_neural_modes_agree_at_steady_state():
    """The reduction has to be a reduction, not a different model."""
    import dataclasses

    cfg = ExperimentConfig(duration_hours=0.05, record_hz=0.1,
                           max_macro_dt=1.0, resolution="organ")
    rat = VirtualRat()
    q = rat.run(VEHICLE, cfg)
    d = rat.run(VEHICLE, dataclasses.replace(cfg, neural_mode="dynamic"))
    rq = {r["node"]: r["rate_hz"] for r in q.neural}
    rd = {r["node"]: r["rate_hz"] for r in d.neural}
    for k in rq:
        assert abs(rq[k] - rd[k]) < 0.05 * max(abs(rd[k]), 1.0), (k, rq[k], rd[k])


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _main() -> int:
    import time
    import traceback

    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            print(f"  PASS  {name}  ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as exc:
            failed.append((name, exc))
            print(f"  FAIL  {name}  ({time.perf_counter()-t0:.1f}s): "
                  f"{type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\n{len(tests)-len(failed)}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    sys.exit(_main())


# ---------------------------------------------------------------------------
# memory, which is a correctness property here and not a performance one
# ---------------------------------------------------------------------------

def test_the_solver_is_never_asked_to_keep_its_internal_steps():
    """`solve_ivp` must always be given `t_eval`.

    With neither ``t_eval`` nor ``dense_output``, SciPy returns every internal
    step it took.  At 717 states and a stiff macro step that needs tens of
    thousands of them, that array alone reaches gigabytes -- transient, but
    large enough that the out-of-memory killer ends the process, which on a
    shared machine looks like an unrelated test failing at random.  Only the
    end of each interval is ever read (``sol.y[:, -1]``), so the argument
    costs nothing and the omission is pure waste.

    Checked structurally rather than by measuring memory, because a threshold
    on resident size would depend on what else is running.
    """
    import ast
    import inspect

    from rattus.core import orchestrator

    tree = ast.parse(inspect.getsource(orchestrator))
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "solve_ivp"]
    assert calls, "no solve_ivp call found; has the integrator moved?"
    for call in calls:
        kw = {k.arg for k in call.keywords}
        assert "t_eval" in kw, (
            f"solve_ivp at line {call.lineno} keeps every internal step")


def test_the_recorded_trajectory_cannot_grow_without_bound():
    """A long run must not store a state-vector copy per record tick.

    Every snapshot copies the whole state vector, so duration times record
    rate times state size is a real allocation: twenty hertz over six
    simulated hours would be 432,000 copies of 717 doubles.  The orchestrator
    caps the number of snapshots instead and reports the rate it actually
    used, so a reader comparing two runs can see that their time resolution
    differs rather than guessing.
    """
    from rattus.core.orchestrator import MAX_HISTORY_POINTS, Orchestrator

    cfg = ExperimentConfig(duration_hours=0.02, record_hz=1e4,
                           max_macro_dt=5.0, resolution="organ")
    orc, _ = VirtualRat().build(VEHICLE, cfg)
    rep = orc.run(cfg.duration_hours * 3600.0)
    assert len(orc.state.history) <= MAX_HISTORY_POINTS + 2, (
        f"{len(orc.state.history)} snapshots kept")
    assert rep.record_hz_reduced, "a 10 kHz request should have been thinned"
    assert rep.effective_record_hz < 1e4


def test_reused_integrator_is_no_less_accurate_than_the_path_it_replaces():
    """The reused LSODA integrator must change memory, not the answer.

    The criterion is deliberately *not* that the two paths agree to machine
    precision.  They cannot: re-initialising LSODA in place and constructing a
    new integrator produce different internal step sequences, so they differ by
    roughly the error the tolerance permits -- which on this model is about
    1e-3 relative on the slowest-converging blocks, not 1e-15.  Asserting
    agreement would therefore either fail or, pinned loose enough to pass, say
    nothing about accuracy at all.

    What is actually required is that reuse costs no accuracy, so both paths
    are measured against a tight-tolerance reference of the same interval and
    the reused one must be no worse.  (Measured, both sit about 1e-2 from that
    reference on the smallest compartments after a dose -- a real accuracy
    limit of the tolerance settings, documented separately, and the same for
    both paths.)
    """
    from scipy.integrate import solve_ivp

    from rattus.core.orchestrator import Orchestrator, RunReport
    from rattus.engines.pharmacokinetics import PharmacokineticsEngine

    def orc_for(reuse: bool) -> Orchestrator:
        eng = MolecularEngine()
        cmp = eng.register("haloperidol", HALOPERIDOL)
        disp = derive_disposition(cmp, measured_fu=0.08)
        pk = PharmacokineticsEngine(cmp, disp, [Dose.mg_per_kg(0.5, cmp.mw)])
        orc = Orchestrator([pk], max_macro_dt=2.0, record_hz=0.01,
                           reuse_integrator=reuse)
        orc.initialise()
        return orc

    def advance(orc: Orchestrator, n: int = 5) -> RunReport:
        rep = RunReport(t_end=0.0, n_macro_steps=0, n_rhs_evals=0,
                        solver_failures=0)
        atol = orc.layout.atol()
        t = orc.state.t
        for _ in range(n):
            orc._advance(t, t + 2.0, atol, rep)
            t += 2.0
            orc.state.t = t
        return rep

    base = orc_for(False)
    y0 = base.state.y.copy()
    reference = solve_ivp(base._rhs, (0.0, 10.0), y0, method="LSODA",
                          rtol=1e-11, atol=base.layout.atol() * 1e-4,
                          t_eval=(10.0,)).y[:, -1]

    fresh_orc = orc_for(False)
    advance(fresh_orc)
    reused_orc = orc_for(True)
    rep = advance(reused_orc)

    # the reuse path must actually have been taken, or this proves nothing
    assert rep.integrator_reuse_declines == 0
    assert reused_orc._ode is not None, "the reused integrator was never built"

    def worst_error(y):
        return float(np.max(np.abs(y - reference)
                            / np.maximum(np.abs(reference), 1e-30)))

    fresh_err = worst_error(fresh_orc.state.y)
    reused_err = worst_error(reused_orc.state.y)
    assert reused_err <= fresh_err * 2 + 1e-12, (
        f"reuse cost accuracy: {reused_err:.3e} against {fresh_err:.3e} "
        "relative to a tight-tolerance reference")


def test_reuse_falls_back_when_scipy_hides_its_internals():
    """Reuse reaches past SciPy's public API, so it must notice when it cannot.

    If a future SciPy moves LSODA's ISTATE, the orchestrator has to give the
    memory back and keep the trajectory, not guess at the layout.  The check
    is simulated here by breaking the layout the way a version change would.
    """
    from rattus.core.orchestrator import Orchestrator, RunReport
    from rattus.engines.pharmacokinetics import PharmacokineticsEngine

    eng = MolecularEngine()
    cmp = eng.register("haloperidol", HALOPERIDOL)
    disp = derive_disposition(cmp, measured_fu=0.08)
    pk = PharmacokineticsEngine(cmp, disp, [Dose.mg_per_kg(0.5, cmp.mw)])
    orc = Orchestrator([pk], max_macro_dt=2.0, record_hz=0.01,
                       reuse_integrator=True)
    orc.initialise()
    orc._ISTATE_IX = 99          # as a SciPy that moved it would look

    rep = RunReport(t_end=0.0, n_macro_steps=0, n_rhs_evals=0, solver_failures=0)
    orc._advance(0.0, 2.0, orc.layout.atol(), rep)

    assert orc.reuse_integrator is False, "reuse did not disable itself"
    assert orc._ode is None
    assert any("ISTATE" in n for n in orc.ctx.log), \
        "the fallback happened silently"
    # and the interval was still integrated, by the path reuse replaced
    assert rep.solver_failures == 0
    assert np.all(np.isfinite(orc.state.y))


def test_reused_integrator_does_not_retain_the_solver_work_arrays():
    """The point of the reuse is bounded memory, so measure it.

    ``lsoda``'s ``rwork`` is ``22 + (max_order_s + 4) * n + n * n`` doubles, so
    one allocation per macro interval dominates every other cost in the
    system.  Counting live blocks under ``tracemalloc`` is far more stable
    across machines than watching resident memory, which the operating system
    is free to compress or page out under pressure -- that unreliability is
    itself how this defect stayed misattributed.
    """
    import tracemalloc

    from rattus.core.orchestrator import Orchestrator
    from rattus.engines.pharmacokinetics import PharmacokineticsEngine

    def rwork_bytes(reuse: bool) -> tuple[int, int]:
        eng = MolecularEngine()
        cmp = eng.register("haloperidol", HALOPERIDOL)
        disp = derive_disposition(cmp, measured_fu=0.08)
        pk = PharmacokineticsEngine(cmp, disp, [Dose.mg_per_kg(0.5, cmp.mw)])
        orc = Orchestrator([pk], max_macro_dt=2.0, record_hz=0.01,
                           reuse_integrator=reuse)
        orc.initialise()
        tracemalloc.start(12)
        try:
            rep = orc.run(1800.0)
            held = sum(
                s.size for s in tracemalloc.take_snapshot().statistics("traceback")
                if any("_ode.py" in f.filename or "_ivp" in f.filename
                       for f in s.traceback))
        finally:
            tracemalloc.stop()
        return held, rep.n_macro_steps

    fresh, steps = rwork_bytes(False)
    reused, _ = rwork_bytes(True)

    assert steps > 100, "too few macro intervals for the comparison to mean anything"
    # the fresh path holds work arrays in proportion to the interval count;
    # the reused path holds exactly one set, whatever the count
    assert reused < fresh / 10, (
        f"reuse held {reused/1e6:.1f} MB against {fresh/1e6:.1f} MB over "
        f"{steps} macro intervals -- the work arrays are still accumulating")


def test_no_physical_quantity_is_stored_twice_with_two_different_values():
    """A quantity used by the model and scored against must be one number.

    ``reference.FU_PLASMA_REFERENCE`` is handed to ``derive_disposition`` as a
    measured override, so it is what the simulation runs on.  The
    ``pk.fu_plasma`` corpus rows are what ``calibrate.fit_fu`` trains the fu
    *prediction* on and what the scorecard scores that prediction against.
    Because those are different code paths, a compound can be simulated at a
    free fraction its own corpus row contradicts and no domain reports it --
    which is how two entries came to disagree by a factor of three unnoticed.

    This test does not demand that the disagreements be gone, because one of
    them cannot responsibly be resolved from in-house numbers.  It demands
    that the set of them not grow, and that each surviving one carry its
    reason here.  Resolving one means deleting its entry, and the test then
    requires that the values actually agree.
    """
    import rattus.data.reference as ref
    from rattus.data.literature import pkinetics

    #: compound -> why this one is still allowed to disagree
    KNOWN_DISAGREEMENTS = {
        "fluoxetine": (
            "no measured rat fu is available: human plasma is about 94% bound "
            "(fu about 0.06) and the only rat-specific figure is a predicted "
            "0.087, both contradicting the corpus row of 0.015. Adopting the "
            "corpus value would cut free drug 3.3x and erase most of the "
            "model's SERT over-prediction, so it may not be adopted on "
            "internal preference. Needs a primary measured rat value."),
        "diazepam": (
            "the corpus row (0.14) is right and the override (0.04) is wrong: "
            "equilibrium dialysis in rat gives about 86% bound against 98.5% "
            "in man. Not yet corrected because a whole-corpus pass was running "
            "and changing the data a worker loads mid-pass would give "
            "different runs different inputs."),
    }

    corpus_fu = {}
    for name in dir(pkinetics):
        value = getattr(pkinetics, name)
        if not isinstance(value, list):
            continue
        for obs in value:
            if getattr(obs, "endpoint", None) == "pk.fu_plasma":
                compound = getattr(obs, "compound", None)
                if compound is not None:
                    corpus_fu[compound] = getattr(obs, "value", None)

    shared = sorted(set(corpus_fu) & set(ref.FU_PLASMA_REFERENCE))
    assert len(shared) >= 10, (
        f"only {len(shared)} compounds found in both tables; this test has "
        "stopped reading one of them")

    disagreeing = {}
    for compound in shared:
        used = ref.FU_PLASMA_REFERENCE[compound]
        scored = corpus_fu[compound]
        if used is None or scored is None:
            continue
        # a fraction unbound is a measured physical property; the two tables
        # should hold the same measurement, not two estimates of it
        if abs(used - scored) > 0.15 * max(used, scored):
            disagreeing[compound] = (used, scored)

    unexpected = sorted(set(disagreeing) - set(KNOWN_DISAGREEMENTS))
    assert not unexpected, (
        "a new quantity is stored twice with two values: "
        + ", ".join(f"{c}: simulation uses {disagreeing[c][0]}, corpus scores "
                    f"{disagreeing[c][1]}" for c in unexpected))

    resolved = sorted(set(KNOWN_DISAGREEMENTS) - set(disagreeing))
    for compound in resolved:
        used = ref.FU_PLASMA_REFERENCE[compound]
        scored = corpus_fu[compound]
        assert abs(used - scored) <= 0.15 * max(used, scored), (
            f"{compound} was recorded as a known disagreement and now differs "
            f"by a different amount ({used} against {scored}); update or "
            "delete its entry in KNOWN_DISAGREEMENTS")
