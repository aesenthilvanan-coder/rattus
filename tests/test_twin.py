"""Tests for the literature corpus, the ingestion pipeline and the scorecard.

The structural tests here matter more than the numerical ones.  A scorecard
that can see the compound name, or that scores an endpoint the model cannot
represent, or that fits a behavioural gain to a behavioural endpoint, would
still produce a plausible-looking number -- and the number would mean nothing.
Each of those three is checked mechanically rather than by convention.
"""

from __future__ import annotations

import ast
import csv
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattus.chem import parse_smiles
from rattus.core.provenance import Evidence
from rattus.data.literature import BASES, CORPUS, Corpus, InVivoObs
from rattus.data.literature.structures import STRUCTURES, UNSTRUCTURED
from rattus import twin
from rattus.ingest import (
    aggregate_affinities,
    ingest_affinities,
    ingest_invivo,
    merged_corpus,
    write_affinity_template,
    write_corpus_template,
)


# ---------------------------------------------------------------------------
# the corpus
# ---------------------------------------------------------------------------


def test_corpus_is_large_and_well_formed():
    cov = CORPUS.coverage()
    assert cov["observations"] > 1000
    assert cov["compounds"] > 60
    assert cov["dose_response_series"] > 300
    # every domain the readers know about is represented
    for dom in ("locomotion", "dialysis", "pk", "occupancy", "physiology",
                "endocrine", "behaviour", "motor", "cognition"):
        assert cov["by_domain"].get(dom, 0) > 0, dom


def test_every_corpus_compound_has_a_structure_or_a_stated_reason():
    missing = [c for c in CORPUS.compounds()
               if c not in STRUCTURES and c not in UNSTRUCTURED]
    assert not missing, (
        f"these corpus compounds can be neither simulated nor explained: "
        f"{missing}")


def test_every_structure_parses_to_a_plausible_molecule():
    for name, smiles in STRUCTURES.items():
        mol = parse_smiles(smiles)
        assert len(mol) >= 3, name


def test_observation_refuses_an_uninterpretable_row():
    good = dict(compound="x", endpoint="locomotion.distance", value=1.0,
                units="fraction", basis="fraction_of_vehicle", dose_mg_kg=1.0,
                route="ip", window_min=(0.0, 60.0))
    InVivoObs(**good)                                   # the control
    with pytest.raises(ValueError):
        InVivoObs(**{**good, "basis": "relative"})      # unstated relation
    with pytest.raises(ValueError):
        InVivoObs(**{**good, "route": "transdermal"})
    with pytest.raises(ValueError):
        InVivoObs(**{**good, "endpoint": "vibes.distance"})
    with pytest.raises(ValueError):
        InVivoObs(**{**good, "window_min": (60.0, 0.0)})
    with pytest.raises(ValueError):
        InVivoObs(**{**good, "units": ""})


def test_fold_conversion_refuses_what_is_not_a_fold_change():
    mk = lambda basis, value: InVivoObs(                # noqa: E731
        compound="x", endpoint="motor.catalepsy_latency", value=value,
        units="s", basis=basis, dose_mg_kg=1.0, route="ip",
        window_min=(0.0, 60.0))
    assert mk("fraction_of_vehicle", 0.4).as_fold() == pytest.approx(0.4)
    assert mk("percent_of_baseline", 250.0).as_fold() == pytest.approx(2.5)
    assert mk("latency_s", 45.0).as_fold() is None
    assert mk("absolute", 12.0).as_fold() is None
    assert mk("score", 3.0).as_fold() is None


def test_later_rows_replace_earlier_ones_with_the_same_key():
    a = InVivoObs(compound="x", endpoint="locomotion.distance", value=1.0,
                  units="fraction", basis="fraction_of_vehicle",
                  dose_mg_kg=1.0, route="ip", window_min=(0.0, 60.0))
    b = a.measured("doi:10.0000/zzz")
    c = Corpus([a, b])
    assert len(c) == 1
    assert c.rows[0].evidence is Evidence.MEASURED


def test_dialysis_includes_the_releaser_versus_blocker_contrast():
    """The corpus must contain the comparison the model is built to explain.

    A releaser and an uptake blocker at matched transporter occupancy produce
    very different extracellular concentrations, and if the corpus did not
    carry both the scorecard could not tell a model that knows the difference
    from one that does not.
    """
    amph = CORPUS.dose_response("amphetamine", "dialysis.dopamine",
                                region="dorsal_striatum")
    coc = CORPUS.dose_response("cocaine", "dialysis.dopamine",
                               region="dorsal_striatum")
    assert len(amph) >= 4 and len(coc) >= 2
    assert max(r.value for r in amph) > 3 * max(r.value for r in coc)


# ---------------------------------------------------------------------------
# the readers
# ---------------------------------------------------------------------------


_READER_NAMES = [n for n in dir(twin) if n.startswith("read_")]


def test_no_reader_can_see_which_compound_was_given():
    """The scorecard must score mechanism, not recognition.

    A reader is handed the treated run, the vehicle run and the observation's
    metadata.  If it could branch on the compound's name it could encode the
    right answer per drug, and the whole scorecard would become a lookup
    table.  Checked at identifier level: no reader may touch ``.compound`` on
    anything, and none may contain a string that matches a corpus compound
    name.
    """
    compound_names = {c.lower() for c in CORPUS.compounds()} - {"vehicle"}
    for name in _READER_NAMES:
        fn = getattr(twin, name)
        src = inspect.getsource(fn)
        tree = ast.parse(src.lstrip())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "compound", f"{name} reads .compound"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value.lower() not in compound_names, (
                    f"{name} mentions the compound {node.value!r}")


def test_every_corpus_endpoint_either_has_a_reader_or_is_refused():
    """No endpoint may fall through silently.

    Either a reader produces a number for it, or asking for one raises
    ``OutOfScope`` with a reason.  A reader that returned ``None`` for an
    endpoint it did not handle would be counted as an unscored observation and
    disappear from the report.
    """
    for endpoint in CORPUS.endpoints():
        obs = next(o for o in CORPUS if o.endpoint == endpoint)
        try:
            reader = twin.reader_for(obs)
        except twin.OutOfScope as exc:
            assert str(exc), endpoint
            continue
        assert callable(reader), endpoint


def test_out_of_scope_endpoints_carry_a_mechanistic_reason():
    """The reasons are the model's own limitation list, so they must be real."""
    empty = twin._Shim({"behaviour": {}, "ethogram": [], "systemic": {},
                        "endocrine": {}, "transmitters": [], "occupancy": [],
                        "exposure": {}, "disposition": {}, "environment": {},
                        "cognition": {}, "gait": {}, "timeseries": {}})
    for endpoint in ("nociception.tail_flick_latency",
                     "behaviour.prepulse_inhibition",
                     "motor.rotarod_latency",
                     "cognition.water_maze_escape_latency"):
        obs = next(o for o in CORPUS if o.endpoint == endpoint)
        with pytest.raises(twin.OutOfScope) as exc:
            twin.reader_for(obs)(empty, empty, obs)
        assert len(str(exc.value)) > 30, endpoint


def test_scoring_a_perfect_prediction_gives_zero_error():
    obs = InVivoObs(compound="x", endpoint="dialysis.dopamine", value=400.0,
                    units="percent", basis="percent_of_baseline",
                    dose_mg_kg=1.0, route="ip", window_min=(0.0, 60.0),
                    region="dorsal_striatum")
    treated = twin._Shim({"transmitters": [
        {"pool": "DA_dorsal_striatum", "concentration_uM": 0.04}]})
    vehicle = twin._Shim({"transmitters": [
        {"pool": "DA_dorsal_striatum", "concentration_uM": 0.01}]})
    s = twin._score_one(obs, treated, vehicle)
    assert s.status == "scored" and s.mode == "magnitude"
    assert s.error == pytest.approx(0.0, abs=1e-9)
    assert s.sign_agrees is True


def test_scoring_detects_an_effect_of_the_wrong_sign():
    obs = InVivoObs(compound="x", endpoint="physiology.heart_rate", value=60.0,
                    units="bpm", basis="delta_absolute", dose_mg_kg=1.0,
                    route="ip", window_min=(0.0, 60.0))
    treated = twin._Shim({"systemic": {"heart_rate_bpm": 300.0}})
    vehicle = twin._Shim({"systemic": {"heart_rate_bpm": 360.0}})
    s = twin._score_one(obs, treated, vehicle)
    assert s.sign_agrees is False
    assert s.error == pytest.approx(120.0 / 15.0)


def test_rank_only_endpoints_are_never_scored_on_magnitude():
    for endpoint in twin.RANK_ONLY:
        obs = next((o for o in CORPUS if o.endpoint == endpoint), None)
        if obs is None:
            continue
        s = twin.Score(compound=obs.compound, endpoint=endpoint,
                       dose_mg_kg=obs.dose_mg_kg, route=obs.route,
                       region=obs.region, observed=obs.value, predicted=1.0,
                       status="scored", mode="rank", basis=obs.basis)
        assert s.error is None, (
            f"{endpoint} is rank-only, so it must contribute no magnitude error")


def test_spearman_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = rng.integers(3, 9)
        x = rng.normal(size=n)
        y = x + rng.normal(size=n) * 0.7
        assert twin._spearman(list(x), list(y)) == pytest.approx(
            float(spearmanr(x, y).statistic), abs=1e-9)


def test_planning_merges_resolutions_upwards_and_covers_the_corpus():
    requests, in_scope = twin.plan(CORPUS)
    keys = {(r.compound, r.dose_mg_kg, r.route) for r in requests}
    assert len(keys) == len(requests), "one simulation per dose group"
    # an observation needing the arena pulls its whole group to integrated
    for r in requests:
        group = [o for o in in_scope
                 if (o.compound, o.dose_mg_kg, o.route)
                 == (r.compound, r.dose_mg_kg, r.route)]
        need = max(twin._RESOLUTION_RANK[twin.DOMAIN_RESOLUTION[o.domain]]
                   for o in group)
        assert twin._RESOLUTION_RANK[r.resolution] == need
        assert r.hours * 60.0 >= max(o.window_min[1] for o in group) or \
            r.hours == 4.0


def test_terminal_half_life_is_fitted_to_the_falling_phase():
    t = np.linspace(0.0, 6.0, 60)
    c = 10.0 * np.exp(-math.log(2.0) / 1.5 * t)
    res = twin._Shim({"timeseries": {"time_h": t.tolist(),
                                     "plasma_uM": c.tolist()}})
    assert twin._terminal_half_life(res) == pytest.approx(1.5, rel=1e-3)


def test_half_life_refuses_a_trajectory_that_is_still_rising():
    t = np.linspace(0.0, 2.0, 30)
    c = 1.0 - np.exp(-t)
    res = twin._Shim({"timeseries": {"time_h": t.tolist(),
                                     "plasma_uM": c.tolist()}})
    with pytest.raises(twin.OutOfScope):
        twin._terminal_half_life(res)


# ---------------------------------------------------------------------------
# ingestion
# ---------------------------------------------------------------------------


def _write(tmp_path: Path, name: str, rows: list[dict], cols: list[str]) -> Path:
    p = tmp_path / name
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p


def test_affinity_ingestion_drops_each_class_of_bad_row(tmp_path):
    cols = ["compound", "smiles", "target", "standard_value", "standard_units",
            "standard_relation", "standard_type", "assay_organism", "doi"]
    hal = "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1"
    rows = [
        # kept: a clean rat Ki
        dict(compound="haloperidol", smiles=hal, target="D2",
             standard_value="1.2", standard_units="nM", standard_relation="=",
             standard_type="Ki", assay_organism="Rattus norvegicus",
             doi="doi:1"),
        # kept, flagged: an IC50 with no Cheng-Prusoff correction available
        dict(compound="haloperidol", smiles=hal, target="D2",
             standard_value="4.0", standard_units="nM", standard_relation="=",
             standard_type="IC50", assay_organism="rat striatum", doi="doi:2"),
        # kept, censored: an upper bound is not a measurement
        dict(compound="haloperidol", smiles=hal, target="5HT1A",
             standard_value="10000", standard_units="nM",
             standard_relation=">", standard_type="Ki",
             assay_organism="rat", doi="doi:3"),
        # dropped: human
        dict(compound="haloperidol", smiles=hal, target="D2",
             standard_value="0.9", standard_units="nM", standard_relation="=",
             standard_type="Ki", assay_organism="Homo sapiens", doi="doi:4"),
        # dropped: a functional potency is not an affinity
        dict(compound="haloperidol", smiles=hal, target="D2",
             standard_value="12", standard_units="nM", standard_relation="=",
             standard_type="EC50", assay_organism="rat", doi="doi:5"),
        # dropped: units nobody can interpret
        dict(compound="haloperidol", smiles=hal, target="D2",
             standard_value="1.2", standard_units="arbitrary",
             standard_relation="=", standard_type="Ki",
             assay_organism="rat", doi="doi:6"),
        # dropped: target not in the panel
        dict(compound="haloperidol", smiles=hal, target="PDE4B",
             standard_value="55", standard_units="nM", standard_relation="=",
             standard_type="Ki", assay_organism="rat", doi="doi:7"),
        # dropped: no species stated at all
        dict(compound="haloperidol", smiles=hal, target="D2",
             standard_value="2.0", standard_units="nM", standard_relation="=",
             standard_type="Ki", assay_organism="", doi="doi:8"),
    ]
    path = _write(tmp_path, "aff.csv", rows, cols)
    kept, rep = ingest_affinities(path)
    assert rep.rows_read == 8
    assert rep.rows_kept == 3
    assert rep.censored == 1
    assert rep.uncorrected_ic50 == 1
    assert rep.non_rat_kept_separately == 1
    reasons = " ".join(rep.dropped)
    for expected in ("species", "EC50", "units", "panel", "no species"):
        assert expected in reasons

    # the clean Ki of 1.2 nM is pKi 8.92
    d2 = [r for r in kept if r.target == "D2" and not r.uncorrected_ic50]
    assert d2[0].pKi == pytest.approx(8.921, abs=0.01)


def test_ic50_is_converted_and_never_silently_equated_with_ki(tmp_path):
    cols = ["compound", "smiles", "target", "value", "units", "type", "species"]
    rows = [dict(compound="x", smiles="CCN", target="D2", value="4.0",
                 units="nM", type="IC50", species="rat")]
    kept, _ = ingest_affinities(_write(tmp_path, "a.csv", rows, cols))
    assert kept[0].uncorrected_ic50 is True
    # 4 nM IC50 at a radioligand near its Kd implies about 2 nM Ki
    assert kept[0].pKi == pytest.approx(9.0 - math.log10(2.0), abs=0.01)


def test_aggregation_takes_the_median_and_flags_a_wide_spread(tmp_path):
    cols = ["compound", "smiles", "target", "value", "units", "type", "species"]
    rows = [dict(compound="x", smiles="CCN", target="D2", value=v,
                 units="nM", type="Ki", species="rat")
            for v in ("1", "2", "4", "100000")]
    kept, rep = ingest_affinities(_write(tmp_path, "a.csv", rows, cols))
    pairs = aggregate_affinities(kept, rep)
    assert len(pairs) == 1
    p = pairs[0]
    assert p["n_measurements"] == 4
    # pKi of 1, 2, 4 and 100000 nM is 9.000, 8.699, 8.398 and 4.000; the median
    # of an even count is the mean of the two middle values, 8.549.  The mean of
    # all four would be 7.524, more than a log unit below every real
    # measurement: that is the whole reason this is a median.
    assert p["pKi"] == pytest.approx(8.549, abs=0.01)
    # it stays inside the range of the three genuine measurements
    assert 8.398 <= p["pKi"] <= 9.000
    assert p["spread_log"] > 2.0
    assert rep.wide_spread_pairs and rep.wide_spread_pairs[0]["compound"] == "x"
    assert p["evidence"] == Evidence.MEASURED.value


def test_a_pair_with_only_bounds_is_marked_as_such(tmp_path):
    cols = ["compound", "smiles", "target", "value", "units", "relation",
            "type", "species"]
    rows = [dict(compound="x", smiles="CCN", target="D2", value="10000",
                 units="nM", relation=">", type="Ki", species="rat")]
    kept, rep = ingest_affinities(_write(tmp_path, "a.csv", rows, cols))
    pairs = aggregate_affinities(kept, rep)
    assert pairs[0]["censored_only"] is True


def test_affinity_ingestion_refuses_a_file_with_no_recognisable_columns(tmp_path):
    path = _write(tmp_path, "junk.csv", [{"a": "1", "b": "2"}], ["a", "b"])
    with pytest.raises(ValueError, match="no column found"):
        ingest_affinities(path)


def test_invivo_template_round_trips(tmp_path):
    p = write_corpus_template(tmp_path / "t.csv", rows=2)
    corpus, rep = ingest_invivo(p)
    assert rep.rows_read == 2
    assert len(corpus) == 1          # both example rows share one key
    obs = corpus.rows[0]
    assert obs.evidence is Evidence.MEASURED
    assert obs.citation.startswith("doi:")
    assert obs.conditions and "ambient 22 C" in obs.conditions


def test_affinity_template_is_ingestible(tmp_path):
    p = write_affinity_template(tmp_path / "a.csv")
    kept, rep = ingest_affinities(p)
    assert rep.rows_kept == 1 and kept[0].target == "D2"


def test_invivo_ingestion_refuses_a_row_with_no_basis(tmp_path):
    cols = ["compound", "endpoint", "value", "units", "basis", "dose_mg_kg",
            "route", "window_start_min", "window_end_min"]
    rows = [dict(compound="x", endpoint="locomotion.distance", value="0.5",
                 units="fraction", basis="relative-ish", dose_mg_kg="1",
                 route="ip", window_start_min="0", window_end_min="60")]
    corpus, rep = ingest_invivo(_write(tmp_path, "v.csv", rows, cols))
    assert len(corpus) == 0
    assert any("basis" in k for k in rep.dropped)


def test_an_ingested_measurement_displaces_the_consensus_row(tmp_path):
    """Ingestion must replace the row it supersedes, not sit beside it."""
    target = CORPUS.dose_response("haloperidol", "locomotion.distance")[1]
    cols = ["compound", "endpoint", "value", "units", "basis", "dose_mg_kg",
            "route", "window_start_min", "window_end_min", "strain", "citation"]
    rows = [dict(compound=target.compound, endpoint=target.endpoint,
                 value="0.77", units=target.units, basis=target.basis,
                 dose_mg_kg=f"{target.dose_mg_kg:g}", route=target.route,
                 window_start_min=f"{target.window_min[0]:g}",
                 window_end_min=f"{target.window_min[1]:g}",
                 strain=target.strain, citation="doi:10.0000/aaa")]
    merged, _ = merged_corpus(_write(tmp_path, "v.csv", rows, cols))
    assert len(merged) == len(CORPUS)
    row = next(r for r in merged if r.key() == target.key())
    assert row.value == pytest.approx(0.77)
    assert row.evidence is Evidence.MEASURED
    assert row.citation == "doi:10.0000/aaa"


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------


def test_only_disposition_coefficients_are_fittable():
    """The line that keeps the model falsifiable.

    Fitting a measurable molecular property to measurements of that property
    is calibration.  Fitting a coefficient that sits between two simulated
    quantities to a behavioural endpoint would make that endpoint
    unfalsifiable, so the fittable set is restricted to disposition and the
    restriction is checked rather than documented.
    """
    from rattus.calibrate import FITTABLE
    from rattus.engines.pharmacokinetics import DISPOSITION_DEFAULTS

    assert set(FITTABLE) == set(DISPOSITION_DEFAULTS)
    forbidden = ("gain", "tau", "release", "rate", "plasticity", "ethogram",
                 "behaviour", "cpg", "temp_", "hr_", "learning")
    for key in FITTABLE:
        assert not any(f in key for f in forbidden), key


def test_calibration_never_generalises_worse_than_the_prior():
    """A fit is installed only if it beats the shipped relationship on data it
    did not see.  Otherwise the prior is kept and the attempt is reported."""
    from rattus.calibrate import calibrate

    cal = calibrate()
    for fit in cal.fits:
        if fit.loo_rmse is None or fit.before_rmse is None:
            continue
        if math.isnan(fit.train_rmse):
            continue
        assert fit.loo_rmse <= fit.before_rmse + 1e-9, (
            f"{fit.name}: cross-validated error {fit.loo_rmse:.3f} is worse "
            f"than the prior's {fit.before_rmse:.3f}, so the fit should have "
            "been rejected")


def test_calibration_respects_physically_determined_signs():
    """A wrong-signed coefficient fitted on a dozen compounds is noise, and it
    extrapolates in the wrong direction for exactly the molecules the platform
    exists to predict."""
    from rattus.calibrate import calibrate

    c = calibrate().coefficients
    assert c["kpuu_tpsa"] <= 0.0        # polar surface cannot help penetration
    assert c["kpuu_hbd"] <= 0.0
    assert c["kpuu_logp"] >= 0.0
    assert c["kpuu_ion"] <= 0.0         # a permanent charge cannot help
    assert c["fu_slope_base"] >= 0.0    # binding rises with lipophilicity
    assert c["fu_slope_acid"] >= 0.0
    assert c["clint_logp"] >= 0.0
    assert c["kp_ap_coeff"] >= 0.0


def test_calibration_is_idempotent():
    """Calibrating twice must give the same coefficients.

    The fits run against the shipped priors rather than against whatever is
    currently installed; otherwise each pass would start from the last one's
    output and the coefficients would drift with the number of times someone
    ran the command.
    """
    from rattus.calibrate import calibrate

    a = calibrate().coefficients
    b = calibrate().coefficients
    assert a == b


def test_flow_limited_compounds_are_excluded_from_the_clearance_fit():
    """A compound cleared at hepatic blood flow carries no information about
    its intrinsic clearance, and the well-stirred inversion is singular there."""
    from rattus.calibrate import calibrate

    clint = next(f for f in calibrate().fits if f.name == "clint")
    assert clint.dropped, "no compound was excluded, which cannot be right"
    assert any("flow-limited" in r for r in clint.dropped.values())


def test_a_partial_calibration_file_is_refused(tmp_path):
    import json

    from rattus.engines.pharmacokinetics import load_fitted

    p = tmp_path / "half.json"
    p.write_text(json.dumps({"coefficients": {"kp_scale": 2.0}}))
    with pytest.raises(ValueError, match="missing coefficients"):
        load_fitted(p)


def test_well_stirred_clearance_cannot_exceed_hepatic_blood_flow():
    """The saturating form is what makes a high-clearance prediction credible.

    Written as fu*CLint, a lipophilic base would be predicted to clear at ten
    times the rate blood reaches the liver.
    """
    from rattus.engines.molecular import MolecularEngine
    from rattus.engines.pharmacokinetics import (
        Q_FRACTION,
        cardiac_output,
        derive_disposition,
    )

    eng = MolecularEngine()
    q = cardiac_output(0.25) * (Q_FRACTION["liver_arterial"] + Q_FRACTION["gut"])
    q_ml_min_kg = q * 60.0 / 0.25
    for name in ("haloperidol", "clozapine", "fluoxetine", "cocaine",
                 "caffeine", "sulpiride"):
        cmp = eng.register(name, STRUCTURES[name])
        disp = derive_disposition(cmp, bw_kg=0.25)
        cl = disp.systemic_clearance_ml_min_kg(0.25)
        assert cl < q_ml_min_kg * disp.blood_plasma_ratio + 5.0, name


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------


def test_scorecard_runs_end_to_end_on_one_compound(tmp_path):
    card = twin.run_scorecard(
        domains=["occupancy"], compounds=["haloperidol"],
        workers=1, cache=tmp_path / "cache.json", wall_budget_s=120.0)
    assert card.runs >= 1
    h = card.headline()
    assert h["scored"] >= 5
    assert h["failed"] == 0
    # D2 occupancy must rise with dose, which is the weakest possible
    # requirement and still fails if exposure or affinity is wired wrongly
    series = [s for s in card.series if s.endpoint == "occupancy.D2"]
    assert series and series[0].spearman == pytest.approx(1.0, abs=0.01)
    # and the cache must make the second pass free of simulation
    again = twin.run_scorecard(
        domains=["occupancy"], compounds=["haloperidol"],
        workers=1, cache=tmp_path / "cache.json")
    assert again.wall_s < 1.0


def test_scorecard_reports_scope_gaps_rather_than_hiding_them(tmp_path):
    card = twin.run_scorecard(
        domains=["nociception"], compounds=["morphine"], workers=1,
        cache=tmp_path / "c2.json", wall_budget_s=180.0)
    h = card.headline()
    assert h["scored"] == 0
    assert h["out_of_scope"] > 0
    gaps = card.scope_gaps()
    assert gaps and all(len(reason) > 30 for _, _, reason in gaps)


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
