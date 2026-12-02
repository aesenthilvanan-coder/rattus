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
import pathlib
import math
import os
import subprocess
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
    # A dialysis observation is a statistic over its window, so a result it
    # can be scored against has to carry the trajectory, not one end value.
    treated = twin._Shim({"timeseries": {
        "neural_time_h": [0.0, 0.25, 0.5, 0.75, 1.0],
        "transmitter_DA_dorsal_striatum_uM": [0.01, 0.04, 0.03, 0.02, 0.015]}})
    vehicle = twin._Shim({"timeseries": {
        "neural_time_h": [0.0, 0.25, 0.5, 0.75, 1.0],
        "transmitter_DA_dorsal_striatum_uM": [0.01] * 5}})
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
    keys = {(r.compound, r.dose_mg_kg, r.route, r.preparation)
            for r in requests}
    assert len(keys) == len(requests), "one simulation per dose group"
    # The preparation is part of a request's identity, not a label on it.  A
    # nerve-injured animal and a naive one given the same dose of the same
    # compound are two different experiments and need two simulations, and
    # collapsing them would score an allodynia row against a naive control --
    # which reads the injury itself as a drug effect.
    #
    # An observation needing the arena pulls its whole group to integrated --
    # but only an observation that can actually be scored.  A domain no reader
    # can score must not raise the cost of the group it happens to share a
    # dose with.
    for r in requests:
        group = [o for o in in_scope
                 if (o.compound, o.dose_mg_kg, o.route,
                     twin.NOCICEPTION_PREPARATION.get(o.endpoint, "naive"))
                 == (r.compound, r.dose_mg_kg, r.route, r.preparation)
                 and o.domain not in twin.UNREPRESENTED_DOMAINS]
        assert group, f"{r.key()} was planned for nothing scoreable"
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
    did not see.  Otherwise the prior is kept and the attempt is reported.

    Both branches have to be checked, and the second is the one that catches a
    real failure: when a fit is rejected, ``loo_rmse`` still reports the
    *rejected* candidate's error, so reading that column alone would say the
    model is worse than its prior when in fact the prior is what is installed.
    """
    from rattus.calibrate import calibrate

    cal = calibrate()
    for fit in cal.fits:
        if fit.loo_rmse is None or fit.before_rmse is None:
            continue
        if math.isnan(fit.train_rmse):
            continue
        if "prior retained" in fit.chosen:
            # the fit lost, so nothing of it may have reached the coefficients
            assert fit.loo_rmse > fit.before_rmse, (
                f"{fit.name}: the prior was retained although the fit "
                "generalised better, which is backwards")
            from rattus.engines.pharmacokinetics import DISPOSITION_DEFAULTS

            for term, value in fit.coefficients.items():
                assert value == pytest.approx(DISPOSITION_DEFAULTS[term]), (
                    f"{fit.name}: prior retained but {term} was changed")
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
    assert c["kpuu_pgp"] <= 0.0         # efflux cannot raise brain exposure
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


def test_flow_limited_compounds_are_censored_not_dropped():
    """A compound cleared at hepatic blood flow cannot have its intrinsic
    clearance read off -- the well-stirred inversion is singular there -- but
    it does bound it from below, and that bound is information.

    Dropping those rows is a selection effect with a direction: they are the
    fast-cleared compounds, so what remains is a slow-chemistry sample and the
    relationship that sets the whole exposure scale comes out biased low.
    """
    from rattus.calibrate import calibrate

    clint = next(f for f in calibrate().fits if f.name == "clint")
    assert clint.bounds, "no compound was censored, which cannot be right"
    assert any("flow-limited" in r for r in clint.bounds.values())
    # censored rows are still in the fit
    assert clint.n >= len(clint.bounds) + 2
    assert not any("flow-limited" in r for r in clint.dropped.values()), (
        "a flow-limited compound was dropped rather than censored")


def test_censoring_the_clearance_fit_beats_dropping_out_of_sample():
    """The comparison that justifies the censored fit, in the units that
    matter.

    Intrinsic clearance is latent; measured clearance is the endpoint, and it
    saturates at hepatic blood flow, so over-predicting the intrinsic
    clearance of a fast compound costs almost nothing while under-predicting
    it costs the whole error.  Both rules are scored the same way:
    leave-one-compound-out, converted back through the well-stirred liver, and
    compared against all nine measured clearances -- not against the four the
    dropping rule selected for itself.
    """
    import math

    import numpy as np

    from rattus.calibrate import (
        DISPOSITION_DEFAULTS,
        _BW_KG,
        _FLOW_LIMIT_FRACTION,
        _compounds,
        _fit_censored,
        _ols,
        _predicted_fu,
        fit_fu,
    )
    from rattus.engines.pharmacokinetics import (
        Q_FRACTION,
        cardiac_output,
        derive_disposition,
    )

    fu_coeffs = {**DISPOSITION_DEFAULTS, **fit_fu(CORPUS).coefficients}
    q_ml = (cardiac_output(_BW_KG)
            * (Q_FRACTION["liver_arterial"] + Q_FRACTION["gut"])
            * 60.0 / _BW_KG)
    rows = CORPUS.select(endpoint="pk.clearance")
    cm = _compounds([r.compound for r in rows])

    recs = []
    for r in rows:
        c = cm.get(r.compound)
        if c is None:
            continue
        disp = derive_disposition(c, bw_kg=_BW_KG)
        bp = max(disp.blood_plasma_ratio, 1e-6)
        fu_b = _predicted_fu(c, fu_coeffs) / bp
        cl_ren = disp.cl_renal * 60.0 / _BW_KG
        cl_hep = r.value - cl_ren
        if cl_hep <= 0:
            continue
        cl_blood = cl_hep / bp
        cens = cl_blood >= _FLOW_LIMIT_FRACTION * q_ml
        cb = min(cl_blood, _FLOW_LIMIT_FRACTION * q_ml)
        clint = (q_ml * cb / (q_ml - cb)) / max(fu_b, 1e-6)
        mg = 45.0 * 0.0366 * _BW_KG * 1000.0
        recs.append(dict(x=[1.0, c.logp, c.desc.tpsa],
                         y=math.log10(clint * _BW_KG * 1000.0 / mg),
                         cens=cens, cl=r.value, fu_b=fu_b, bp=bp,
                         ren=cl_ren, mg=mg))

    assert len(recs) >= 9 and sum(t["cens"] for t in recs) >= 4
    X = np.array([t["x"] for t in recs])
    y = np.array([t["y"] for t in recs])
    cen = np.array([t["cens"] for t in recs], dtype=bool)

    def predicted_cl(t, log_clint):
        clint_b = (10 ** log_clint) * t["mg"] / (_BW_KG * 1000.0) * t["fu_b"]
        return q_ml * clint_b / (q_ml + clint_b) * t["bp"] + t["ren"]

    err = {}
    for rule in ("drop", "censor"):
        e = []
        for i in range(len(recs)):
            keep = np.ones(len(recs), dtype=bool)
            keep[i] = False
            if rule == "drop":
                m = keep & ~cen
                beta = _ols(X[m][:, [0]], y[m], 1e-2)
            else:
                beta = _fit_censored(X[keep], y[keep], cen[keep], [0], 1e-2)
            pred = predicted_cl(recs[i], float(X[i, [0]] @ beta))
            e.append(math.log10(pred / recs[i]["cl"]))
        e = np.array(e)
        err[rule] = (float(np.sqrt((e ** 2).mean())), float(e.mean()))

    assert err["censor"][0] < err["drop"][0], err
    assert abs(err["censor"][1]) < abs(err["drop"][1]), err
    # and the bias has to be small in absolute terms, not merely smaller
    assert abs(err["censor"][1]) < 0.2, err


# ---------------------------------------------------------------------------
# active efflux
# ---------------------------------------------------------------------------


def test_efflux_liability_separates_substrates_from_non_substrates():
    """The recognition rule has to work before the coefficient means anything.

    These assignments are from the transporter literature, not from the rat
    Kp,uu values the term is scored against: loperamide, risperidone and
    amisulpride are established P-glycoprotein substrates, and amphetamine,
    ketamine, caffeine and diazepam are not.  If the rule cannot tell those
    two groups apart then a fitted coefficient on it is fitting noise, and no
    cross-validated improvement would make it a mechanism.
    """
    from rattus.calibrate import _compounds
    from rattus.chem import pgp_efflux_score

    substrates = ("loperamide", "risperidone", "amisulpride")
    non_substrates = ("amphetamine", "ketamine", "caffeine", "diazepam")
    cm = _compounds(list(substrates + non_substrates))
    score = {n: pgp_efflux_score(c.desc) for n, c in cm.items()}
    assert set(score) == set(substrates + non_substrates), "missing structures"
    assert min(score[n] for n in substrates) > max(
        score[n] for n in non_substrates), score


def test_efflux_recognition_rule_holds_no_per_compound_knowledge():
    """A table of compound names would be memorisation wearing a mechanism's
    clothes: it would score perfectly here and predict nothing for a molecule
    that has never been measured, which is the only case the model is for."""
    import inspect

    from rattus import chem

    src = inspect.getsource(chem.pgp_efflux_score)
    for name in ("loperamide", "risperidone", "quetiapine", "amisulpride",
                 "sulpiride", "verapamil", "digoxin"):
        assert name not in src.lower(), f"{name} is named in the rule"
    assert "kp_uu" not in src and "kpuu" not in src.split('"""')[-1]


def test_no_structure_to_property_rule_names_any_corpus_compound():
    """The whole structure-to-property layer, against the whole corpus.

    The test above checks one rule against a hand-written list of names, which
    is the weaker form of the same argument: it can only catch the compounds
    somebody thought to list, in the function somebody thought to check.  This
    checks every executable string in ``rattus.chem`` -- the module that turns
    a SMILES into descriptors, ionisation constants, lipophilicity and an
    efflux score -- against every compound in the in vivo corpus.  If any of
    them appears, some molecule is getting its physical chemistry looked up
    instead of computed, and the held-out numbers for that molecule mean
    nothing.

    Docstrings are exempt and deliberately so: naming morphine as the
    structure whose benzene ring the old ring perception lost is how the next
    reader understands why the algorithm is what it is.  A name in a docstring
    cannot change a result; one in a string constant can.
    """
    import ast
    import inspect

    from rattus import chem
    from rattus.data.literature import CORPUS

    names = {c.lower() for c in CORPUS.compounds()} - {"vehicle"}
    assert len(names) > 50, "corpus looks empty, so this test proves nothing"

    tree = ast.parse(inspect.getsource(chem))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                docstrings.add(doc)

    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and node.value not in docstrings):
            assert node.value.lower() not in names, (
                f"chem.py line {node.lineno} branches on the compound "
                f"{node.value!r}")


def test_substrate_recognition_separates_releasers_from_blockers():
    """The rule is scored against annotations it was not built from.

    ``chem.monoamine_substrate_score`` decides whether a molecule is carried
    through a monoamine transporter -- and therefore reverses it and releases
    transmitter -- or merely occupies it.  Its criteria come from the published
    substrate pharmacophore, so ``RELEASER_PRIOR`` is a test set here rather
    than a training set, and the separation has to be complete: a blocker
    mistaken for a substrate would raise predicted dopamine roughly tenfold.
    """
    from rattus.chem import descriptors, monoamine_substrate_score, parse_smiles
    from rattus.data import reference as ref
    from rattus.data.literature.structures import STRUCTURES

    def score(name: str) -> float:
        mol = parse_smiles(STRUCTURES[name])
        return monoamine_substrate_score(mol, descriptors(mol))

    annotated_releasers, annotated_blockers = [], []
    for name, per_target in ref.RELEASER_PRIOR.items():
        if name not in STRUCTURES:
            continue
        (annotated_releasers if max(per_target.values()) > 0.3
         else annotated_blockers).append(name)
    assert annotated_releasers and len(annotated_blockers) >= 8

    hi = max(score(n) for n in annotated_blockers)
    assert hi < 0.1, f"a known blocker scores {hi:.2f}"

    # The separation itself has to be complete, because the consequence of
    # calling a blocker a substrate is a roughly tenfold error in dopamine.
    lo = min(score(n) for n in annotated_releasers)
    assert lo > hi, (
        f"a known releaser scores {lo:.3f} and a known blocker {hi:.3f}; the "
        "rule no longer separates the two classes at all")

    # Confidence is a separate question from separation, and the rule is not
    # confident everywhere.  Fenfluramine is a potent serotonin releaser that
    # scores only 0.12: a meta-trifluoromethyl and an N-ethyl take it outside
    # the phenethylamine motif the published pharmacophore describes, and the
    # rule has no way to know that it is translocated anyway.  What must not
    # happen is for such a compound to be relied on in that state, so the
    # standing requirement is weaker than a floor on every score and stronger
    # than nothing: a known substrate the rule does not recognise must have a
    # measured release potency entered, so that the rule is never what the
    # prediction rests on.
    weak = sorted(n for n in annotated_releasers if score(n) <= 0.4)
    assert weak == ["fenfluramine"], (
        f"the set of substrates the structural rule misses has changed: {weak}. "
        "Either the rule regressed, or a new substrate needs its measured "
        "release potency in RELEASE_EC50_nM before it can be trusted.")
    for name in weak:
        assert name in ref.RELEASE_EC50_nM, (
            f"{name} is a known substrate that the structural rule scores "
            f"only {score(name):.2f}, and it has no measured release potency "
            "either, so nothing in the model actually establishes that it "
            "releases")

    # A molecule the annotations say nothing about, where the rule is
    # therefore doing the work it exists for rather than agreeing with a table.
    assert score("phentermine") > 0.4, "phentermine is a substrate releaser"


def test_substrate_recognition_vetoes_are_mechanistic_not_cosmetic():
    """The two vetoes, each on the molecule that motivated it.

    L-DOPA satisfies every positive criterion -- small, flexible, a primary
    amine two bonds from an aromatic ring -- and is not released by reverse
    transport, because its carboxylate leaves it with no net positive charge
    for a sodium-coupled carrier to recognise.  Ketamine is small and carries a
    secondary amine, but that amine sits on a ring carbon and so cannot reach
    the extended conformation translocation needs.  Without these the rule
    would predict amphetamine-like dopamine release for both.
    """
    from rattus.chem import descriptors, monoamine_substrate_score, parse_smiles
    from rattus.data.literature.structures import STRUCTURES

    for name in ("L-DOPA", "ketamine"):
        mol = parse_smiles(STRUCTURES[name])
        assert monoamine_substrate_score(mol, descriptors(mol)) == 0.0, name


def test_structural_substrate_rule_only_fires_without_better_evidence():
    """It must not override an annotated or similarity-inferred efficacy.

    The rule is a floor on what the engine can say about a molecule it has no
    evidence for, not a competitor to the evidence.  Amphetamine is annotated
    at the dopamine transporter, so its releasing efficacy has to stay at the
    annotated value and not fall back to the structural score, which is lower.
    """
    from rattus.calibrate import _compounds
    from rattus.data import reference as ref
    from rattus.engines.molecular import MolecularEngine

    eng = MolecularEngine()
    cmp = _compounds(["amphetamine"])["amphetamine"]
    dat = [i for i in eng.profile(cmp) if i.target == "DAT"]
    assert dat, "amphetamine should reach DAT"
    assert dat[0].releaser_efficacy == ref.RELEASER_PRIOR["amphetamine"]["DAT"]
    assert dat[0].mechanism == "releaser"


def test_structural_substrate_rule_never_fires_away_from_transporters():
    """A receptor has nothing to translocate, so the score is not consulted.

    Amphetamine scores high on the substrate rule and also binds trace-amine
    and adrenergic receptors; a releasing efficacy attached to one of those
    would be meaningless, and the receptor engine reads that field.
    """
    from rattus.calibrate import _compounds
    from rattus.data import reference as ref
    from rattus.engines.molecular import MolecularEngine

    eng = MolecularEngine()
    for name in ("amphetamine", "phentermine"):
        cmp = _compounds([name])[name]
        for i in eng.profile(cmp):
            tgt = ref.TARGETS.get(i.target)
            if tgt is not None and tgt.transduction != "transporter":
                assert i.releaser_efficacy == 0.0, (
                    f"{name} was given releasing efficacy at {i.target}, "
                    f"which is a {tgt.transduction}")


def test_efflux_can_only_lower_unbound_brain_exposure():
    from rattus.calibrate import _compounds
    from rattus.chem import efflux_ratio
    from rattus.engines.pharmacokinetics import derive_disposition

    cm = _compounds(["loperamide", "risperidone", "amphetamine", "caffeine"])
    for name, c in cm.items():
        d = derive_disposition(c)
        assert d.efflux_ratio_brain >= 1.0 - 1e-12, name
        assert d.kp_uu_brain <= d.kp_uu_brain_passive + 1e-12, name
        # a positive coefficient would mean active uptake into brain, which
        # this score is not evidence for, and is clamped rather than obeyed
        assert efflux_ratio(c.desc, +1.0) == pytest.approx(1.0)


def test_a_measured_kpuu_overrides_the_efflux_model_entirely():
    """A measurement already contains whatever the transporter did."""
    from rattus.calibrate import _compounds
    from rattus.engines.pharmacokinetics import derive_disposition

    c = _compounds(["loperamide"])["loperamide"]
    d = derive_disposition(c, measured_kp_uu=0.12)
    assert d.kp_uu_brain == pytest.approx(0.12)
    assert d.efflux_ratio_brain == pytest.approx(1.0)
    assert d.provenance["Kp_uu_brain"] == "measured"


def test_efflux_term_is_installed_only_if_it_beats_the_passive_model():
    """The term is in the candidate set, not in the model by assumption.

    Selection is by leave-one-compound-out error, so this asserts the thing
    that actually matters: on compounds it did not see, the model with the
    mechanism is no worse than the best model without it.  If a future corpus
    makes that false, the selection drops the term and this test still passes.
    """
    from rattus.calibrate import calibrate

    kpuu = next(f for f in calibrate().fits if f.name == "kpuu")
    attempts = kpuu.attempts
    assert attempts, "no model selection was recorded"

    def best(with_pgp: bool) -> float:
        xs = [a["loo_rmse"] for a in attempts
              if (("kpuu_pgp" in a["terms"]) == with_pgp)
              and not a["rejected_for_sign"]]
        return min(xs) if xs else float("inf")

    if "kpuu_pgp" in kpuu.scale:
        assert kpuu.coefficients["kpuu_pgp"] < 0.0
        assert best(True) <= best(False) + 1e-12
    else:
        assert kpuu.coefficients["kpuu_pgp"] == 0.0


def test_a_calibration_file_predating_the_efflux_term_still_loads(tmp_path):
    """The prior for a new coefficient switches its mechanism off, so an older
    fit file remains usable and reproduces exactly what it did before.  The
    audit has to say the mechanism is off, rather than let the file's "fitted"
    label cover a coefficient the file never contained."""
    import json

    from rattus.engines.pharmacokinetics import (
        DISPOSITION_DEFAULTS,
        DISPOSITION_SOURCE,
        load_fitted,
        reset_coefficients,
    )

    old = {k: v for k, v in DISPOSITION_DEFAULTS.items() if k != "kpuu_pgp"}
    old["kp_scale"] = 2.5
    p = tmp_path / "old_fit.json"
    p.write_text(json.dumps({"coefficients": old, "dataset": "an older fit"}))
    try:
        coeffs = load_fitted(p)
        assert coeffs["kp_scale"] == pytest.approx(2.5)
        assert coeffs["kpuu_pgp"] == 0.0
        assert "kpuu_pgp" in DISPOSITION_SOURCE["origin"]
    finally:
        reset_coefficients()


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
    """A row the model cannot answer is reported with a reason, not dropped.

    Valproate is the example now that nociception has a pathway: the affinity
    model declines every target for it, because the two it needs -- histone
    deacetylase and the GABA transaminase -- do not exist here, so no
    pharmacodynamic row for it can be scored.  Its pharmacokinetic rows still
    are, because a free fraction follows from the structure whether or not it
    binds anything, and that split is the thing worth asserting: a refusal
    upstream travels exactly as far as it should and no further.
    """
    card = twin.run_scorecard(
        compounds=["valproate"], workers=1,
        cache=tmp_path / "c2.json", wall_budget_s=180.0)
    h = card.headline()
    assert h["out_of_scope"] > 0
    gaps = card.scope_gaps()
    assert gaps and all(len(reason) > 30 for _, _, reason in gaps)
    assert any("declined every target" in reason for _, _, reason in gaps)


def test_nothing_is_simulated_for_an_endpoint_no_reader_can_score(monkeypatch):
    """The planner must not pay for rows nothing can score -- still guaranteed.

    This used to be a test about nociception, which was the one unrepresented
    domain: four full integrated-resolution morphine animals were computed and
    discarded for every sweep, an hour of an overnight run spent producing
    nothing. Nociception now has a dorsal horn and the register is empty, so
    there is no real domain left to demonstrate this on.

    The guarantee still matters, and the next domain to be admitted as
    unrepresented will need it, so it is tested on an injected entry rather
    than deleted along with its example. Both halves are asserted, because
    skipping the work must not mean skipping the admission: nothing is
    simulated, and every row is still reported in scope with a reason.
    """
    monkeypatch.setitem(twin.UNREPRESENTED_DOMAINS, "cognition",
                        "injected by a test: there is no mechanism for this, "
                        "and the planner must not schedule a simulation whose "
                        "every observation would be refused")
    requests, in_scope = twin.plan(CORPUS, domains=["cognition"])
    assert not requests, [r.key() for r in requests[:3]]
    assert len(in_scope) > 10


def test_the_unrepresented_register_is_empty_and_nociception_is_why():
    """What used to be out of scope by name is now scored.

    The register is the model's own list of domains it cannot answer, and the
    only honest way to empty an entry is to build the mechanism. Nociception
    was the entry; `rattus/engines/nociception.py` is why it is gone. Asserting
    emptiness here is a guard against it being used again as a place to put a
    domain that is merely hard.
    """
    assert twin.UNREPRESENTED_DOMAINS == {}
    requests, in_scope = twin.plan(CORPUS, domains=["nociception"])
    assert requests, "nociception rows are no longer planned for at all"
    assert len(in_scope) > 50
    preps = {r.preparation for r in requests}
    assert preps == {"naive", "inflamed", "nerve_injury"}, preps


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------
# running simulations in processes
# ---------------------------------------------------------------------------


def _parallel_probe(payload):
    """Top-level so it can be pickled into a spawned worker."""
    import os
    import signal
    import time

    kind = payload["kind"]
    if kind == "ok":
        return payload["n"] * 2
    if kind == "raise":
        raise ValueError("deliberate")
    if kind == "killed":
        os.kill(os.getpid(), signal.SIGKILL)   # what the OOM killer does to us
    if kind == "hang":
        time.sleep(600)
    return None


def test_a_killed_worker_is_reported_and_does_not_hang_the_sweep(monkeypatch):
    """The property that makes an overnight sweep trustworthy.

    A process pool can deadlock when a child is killed abruptly, because the
    child may die holding the lock on the queue the parent is reading -- and
    then the parent waits forever, its shutdown waits forever, and a sweep
    that has failed is indistinguishable from one that is still working.  The
    per-simulation wall budget cannot help: it is enforced inside the worker,
    which is the thing that died.

    So every task must end in exactly one of three states, and the sweep must
    finish: a result, an error it reports, or a timeout it enforces itself.

    The deadline here is generous on purpose.  A spawned worker has to import
    NumPy and SciPy before it runs anything, and a tight deadline would make
    this test fail on a loaded machine for a reason that has nothing to do
    with what it is checking.
    """
    import time

    from rattus.core import parallel

    tasks = [("a", {"kind": "ok", "n": 21}),
             ("b", {"kind": "raise"}),
             ("c", {"kind": "killed"}),
             ("e", {"kind": "ok", "n": 1})]
    t0 = time.monotonic()
    results, errors = parallel.run_tasks(_parallel_probe, tasks, workers=2,
                                         task_timeout_s=120.0)
    elapsed = time.monotonic() - t0

    assert results == {"a": 42, "e": 2}, (results, errors)
    assert set(errors) == {"b", "c"}, errors
    assert "deliberate" in errors["b"]
    # killed from outside: the branch a process pool turns into a hang
    assert "no result" in errors["c"]
    assert set(results) | set(errors) == {k for k, _ in tasks}
    assert elapsed < 120.0, f"the sweep took {elapsed:.0f}s, which is a hang"


def test_a_worker_that_never_returns_is_killed_by_its_deadline(monkeypatch):
    """The timeout is the parent's, so it holds even when the worker's own
    wall budget does not -- a native library spinning inside a solver call
    never reaches the budget check."""
    import time

    from rattus.core import parallel

    monkeypatch.setattr(parallel, "STARTUP_GRACE_S", 15.0)
    t0 = time.monotonic()
    results, errors = parallel.run_tasks(
        _parallel_probe, [("d", {"kind": "hang"})], workers=1,
        task_timeout_s=1.0)
    elapsed = time.monotonic() - t0

    assert not results
    assert "killed after" in errors["d"], errors
    assert elapsed < 90.0, f"took {elapsed:.0f}s to enforce a 16s deadline"


def test_intraperitoneal_absorption_is_not_the_oral_rate():
    """The route has its own barrier, and it is twenty times thinner.

    An intraperitoneal dose used to be put in the oral depot and absorbed with
    the oral rate constant.  For amphetamine that constant is 0.28 per hour, a
    two-and-a-half-hour absorption half-life, so at fifteen simulated minutes
    under seven per cent of the dose had been absorbed.  Intraperitoneal is
    the dominant route in the entire rat literature, which makes it the error
    most of the corpus rested on.
    """
    import math

    from rattus.calibrate import _compounds
    from rattus.engines.pharmacokinetics import (
        DEPOT_PERFUSION_LIMIT_PER_S, derive_disposition, parenteral_ka)

    for name in ("amphetamine", "cocaine", "caffeine", "morphine"):
        d = derive_disposition(_compounds([name])[name])
        assert d.ka_ip > d.ka, f"{name}: ip is not faster than oral"
        assert d.ka_ip >= d.ka_sc, f"{name}: ip is not faster than sc"
        # minutes, not hours: the whole point of the fix
        t_half_min = math.log(2.0) / d.ka_ip / 60.0
        assert 1.0 < t_half_min < 20.0, f"{name}: ip t1/2 is {t_half_min:.1f} min"

    # and no molecule, however permeable, outruns perfusion of the depot
    assert parenteral_ka(1.0, "ip") == DEPOT_PERFUSION_LIMIT_PER_S["ip"]
    assert parenteral_ka(1.0, "sc") == DEPOT_PERFUSION_LIMIT_PER_S["sc"]
    # an unknown route keeps the oral constant rather than inventing one
    assert parenteral_ka(0.001, "iv") == 0.001


def test_the_parenteral_depot_holds_no_oral_knowledge():
    """`f_abs` must not be applied to an injected dose.

    The fraction absorbed orally describes gut-wall and lumenal losses.  An
    intraperitoneal dose passes none of those, so scaling it by `f_abs` would
    discard a third of an injection for a reason that does not exist, while
    hepatic first pass -- which does apply, because the drainage is portal --
    must continue to.
    """
    import inspect

    from rattus.engines import pharmacokinetics as pk

    src = inspect.getsource(pk.PharmacokineticsEngine._deposit)
    ip_branch = src.split('elif route in ("ip", "sc")')[1].split("elif")[0]
    code = "\n".join(ln for ln in ip_branch.splitlines()
                     if not ln.strip().startswith("#"))
    assert "f_abs" not in code, "f_abs applied to an injected dose"
    assert "parenteral_depot" in code
    # The depot's portal share still passes the liver, and the oral depot is
    # entirely portal; asserted on behaviour rather than on the text of the
    # derivative, which is free to be written differently.
    assert pk.DEPOT_PORTAL_FRACTION["ip"] > 0.0, "ip must keep some first pass"
    assert pk.DEPOT_PORTAL_FRACTION["sc"] == 0.0, (
        "subcutis has no portal drainage")


def test_an_injected_dose_is_mass_conserved_through_the_new_depot():
    """Adding a compartment must not open a hole in the mass balance."""
    from rattus.core.orchestrator import Invariant, Orchestrator
    from rattus.engines.molecular import MolecularEngine
    from rattus.engines.pharmacokinetics import (
        Dose, PharmacokineticsEngine, derive_disposition)

    eng = MolecularEngine()
    cmp = eng.register("amphetamine", "CC(N)Cc1ccccc1")
    disp = derive_disposition(cmp)
    for route in ("ip", "sc", "po", "iv"):
        pk = PharmacokineticsEngine(
            cmp, disp,
            [Dose.mg_per_kg(2.0, cmp.mw, bw_kg=0.25, route=route)],
            bw_kg=0.25)
        orc = Orchestrator([pk], max_macro_dt=2.0, record_hz=0.01)
        orc.initialise()
        orc.add_invariant(
            Invariant("mass", lambda s, c, pk=pk: pk.mass_balance_error(s),
                      1e-9))
        rep = orc.run(900.0)
        assert rep.solver_failures == 0, route
        assert not rep.invariant_violations, (route, rep.invariant_violations[:2])
        assert abs(pk.mass_balance_error(orc.state)) < 1e-9, route


def test_a_task_is_never_reported_twice(monkeypatch):
    """Exactly one of result or error, per task, always.

    A worker puts its result on the queue and then exits, so the parent can
    see the exit before it reads the queue.  Judging the worker on the exit
    alone reported the task as having produced nothing, and then recorded the
    result when it arrived: the same task in both maps, and any caller
    counting failures seeing one that did not happen.  The failure is
    load-dependent, which is why it is asserted directly rather than left to
    whether a machine happens to be busy -- and it is asserted over several
    runs of a batch sized to make a worker exit while the parent is mid-read.
    """
    from rattus.core import parallel

    monkeypatch.setattr(parallel, "STARTUP_GRACE_S", 30.0)
    tasks = [(str(i), {"kind": "ok", "n": i}) for i in range(8)]
    for _ in range(3):
        results, errors = parallel.run_tasks(
            _parallel_probe, tasks, workers=4, task_timeout_s=60.0)
        both = set(results) & set(errors)
        assert not both, f"reported twice: {both} ({errors})"
        assert set(results) | set(errors) == {k for k, _ in tasks}
        assert not errors, errors
        assert results == {str(i): i * 2 for i in range(8)}


def test_an_absolute_concentration_without_a_binding_basis_is_refused():
    """Total and unbound differ by the free fraction, so the row must say which.

    The corpus already refuses a number that does not state its basis, its
    window, its strain and its route.  An absolute plasma concentration needs a
    fifth thing: whether it is the total concentration or the unbound one.  For
    the compounds here those differ five- to twentyfold, which is larger than
    any error this model is trying to resolve, so an unstated basis makes the
    row unscoreable rather than merely uncertain.
    """
    from rattus.data.literature import CORPUS

    cmax = [o for o in CORPUS if o.measure in twin.CONCENTRATION_MEASURES]
    assert cmax, "no absolute-concentration rows left to check"
    for obs in cmax:
        if obs.binding_basis:
            continue
        try:
            twin.reader_for(obs)
        except twin.OutOfScope as exc:
            assert "total or the unbound" in str(exc), str(exc)
        else:
            raise AssertionError(
                f"{obs.compound}/{obs.endpoint} was scored although its row "
                "does not say whether it is total or unbound")


def test_the_cmax_rows_are_not_total_plasma_concentrations():
    """The finding itself, locked so it cannot be quietly reinterpreted.

    Each row's own dose and the compound's physiology-derived steady-state
    volume imply a concentration.  Compared with that, the hand-entered Cmax
    rows sit about sevenfold low if they are read as total plasma and agree to
    within a tenth if they are read as unbound.  The free fraction in that
    arithmetic is fitted to the corpus's own measured ``pk.fu_plasma`` rows and
    cross-validated separately, so this is not circular.

    The temptation this guards against is switching the reader to unbound
    because that scores better, which is fitting the meaning of the data to the
    model.  The rows are hand-entered consensus values whose basis was never
    recorded; the test asserts the ambiguity is real, so the resolution has to
    come from a source.
    """
    import statistics

    from rattus.calibrate import _compounds
    from rattus.data.literature import CORPUS
    from rattus.engines.pharmacokinetics import V_FRACTION, derive_disposition

    rows = [o for o in CORPUS
            if o.endpoint == "pk.cmax_plasma" and o.basis == "absolute"]
    assert len(rows) >= 10, len(rows)

    cm = _compounds(sorted({o.compound for o in rows}))
    as_total, as_unbound = [], []
    for obs in rows:
        c = cm.get(obs.compound)
        if c is None:
            continue
        d = derive_disposition(c)
        vss = V_FRACTION.get("plasma", 0.031) + sum(
            V_FRACTION.get(t, 0.0) * kp for t, kp in d.kp.items())
        implied_total = (obs.dose_mg_kg * 1000.0 / c.mw) / vss
        as_total.append(obs.value / implied_total)
        as_unbound.append(obs.value / (implied_total * d.fu_plasma))

    med_total = statistics.median(as_total)
    med_unbound = statistics.median(as_unbound)
    # read as total they are far too low; read as unbound they line up
    assert med_total < 0.35, med_total
    assert 0.5 < med_unbound < 2.0, med_unbound
    assert med_unbound / med_total > 3.0, (med_total, med_unbound)


def test_an_injected_dose_is_not_mostly_destroyed_on_first_pass():
    """Depot absorption is split between portal and systemic drainage.

    Sending the whole of an intraperitoneal dose through the portal vein gives
    it the liver's full first-pass extraction, which with the shipped intrinsic
    clearance is nine tenths for a compound with a high free fraction: an
    intraperitoneal bioavailability of 8.8% for amphetamine and 16% for
    caffeine, against the high availability both show in a rat.  It was also
    the reason the simulated unbound brain concentration sat about eightfold
    below what the model's own volume of distribution and clearance imply --
    an inconsistency internal to the model, independent of any measurement.

    The parietal peritoneum and the diaphragmatic lymphatics drain
    systemically, and subcutis has no portal drainage at all, so the fix is
    anatomy rather than a coefficient.  This test pins the consequence: an
    injected dose must reach the systemic circulation substantially intact.
    """
    from rattus.engines.pharmacokinetics import (
        DEPOT_PORTAL_FRACTION, cardiac_output, Q_FRACTION, derive_disposition)
    from rattus.calibrate import _compounds

    bw = 0.25
    q_hep = cardiac_output(bw) * (Q_FRACTION["liver_arterial"]
                                  + Q_FRACTION["gut"]) * 60.0
    for name in ("amphetamine", "caffeine", "cocaine"):
        d = derive_disposition(_compounds([name])[name])
        clint = d.clint_hepatic * 60.0
        e_hep = clint * d.fu_plasma / (q_hep + clint * d.fu_plasma)
        f_portal_only = 1.0 - e_hep
        portal = DEPOT_PORTAL_FRACTION["ip"]
        f_split = (1.0 - portal) + portal * f_portal_only
        # The systemic share is a floor: whatever the liver extracts, the part
        # that never reaches it survives.  That is the property that stops a
        # high-clearance compound from losing almost all of an injected dose.
        assert f_split >= 1.0 - portal - 1e-12, (name, f_split)
        assert f_split > 0.3, f"{name}: ip bioavailability only {f_split:.3f}"
        assert f_split >= f_portal_only, (name, f_split, f_portal_only)

    # subcutaneous dosing sees no first pass at all
    assert DEPOT_PORTAL_FRACTION["sc"] == 0.0


def test_the_run_cache_notices_a_change_the_parameter_audit_cannot_see():
    """A stale cache is the one failure mode of a validation tool that matters.

    The fingerprint used to hash only the parameter audit, so a change
    expressed as module-level constants and a different derivative -- which is
    how the depot absorption routes are written -- left it byte-identical. The
    cache was reused and the scorecard reported the previous model's numbers as
    the current model's: a manufactured improvement, which is worse than no
    measurement at all.

    Checked by editing a module's source the way such a change would and
    asserting the fingerprint moves.  The file is restored afterwards.
    """
    from rattus import twin as tw

    src = pathlib.Path(tw.__file__).parent / "engines" / "pharmacokinetics.py"
    before = src.read_bytes()
    first = tw._fingerprint()
    try:
        src.write_bytes(before + b"\n# fingerprint probe\n")
        after = tw._fingerprint()
    finally:
        src.write_bytes(before)
    assert after != first, (
        "a source change left the cache fingerprint unchanged, so a scorecard "
        "can silently report a previous model's results")
    assert tw._fingerprint() == first, "restoring the file did not restore it"


def _fake_run(minutes, values, pool="DA_dorsal_striatum"):
    """Minimal stand-in exposing just what the dialysis reader reads."""
    import types

    return types.SimpleNamespace(timeseries={
        "neural_time_h": [m / 60.0 for m in minutes],
        f"transmitter_{pool}_uM": list(values),
    })


def test_a_windowed_observation_is_not_read_at_the_end_of_the_run():
    """The window is a stated field and the reader has to honour it.

    `read_dialysis` used to take the concentration at the end of the
    simulation and compare it with a number measured over a two-hour window.
    For amphetamine in dorsal striatum the model peaks at 8.1x twenty-two
    minutes after dosing -- which is when microdialysis sees amphetamine peak
    -- and has decayed to 1.7x by two hours, against a measured 11.5x. The old
    reading was wrong by sevenfold before the model had been judged, and it was
    wrong in the direction that made the model look worse, which is why it
    survived: nobody audits a number that flatters nothing.
    """
    from rattus.data.literature import InVivoObs

    minutes = [0, 20, 40, 60, 90, 120]
    treated = _fake_run(minutes, [1.0, 10.0, 6.0, 3.0, 1.6, 1.2])
    vehicle = _fake_run(minutes, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    def obs(**kw):
        return InVivoObs(
            compound="probe", endpoint="dialysis.dopamine", value=1000.0,
            units="percent", basis="percent_of_baseline", dose_mg_kg=2.0,
            route="ip", window_min=(0.0, 120.0), region="dorsal_striatum",
            **kw)

    # unstated: the field's convention is the peak effect
    assert twin.read_dialysis(treated, vehicle, obs()) == pytest.approx(1000.0)
    # and each declared statistic is honoured
    assert twin.read_dialysis(
        treated, vehicle, obs(window_statistic="peak")) == pytest.approx(1000.0)
    assert twin.read_dialysis(
        treated, vehicle, obs(window_statistic="endpoint")
    ) == pytest.approx(120.0)
    mean = twin.read_dialysis(treated, vehicle, obs(window_statistic="mean"))
    assert 300.0 < mean < 500.0, mean


def test_a_window_the_simulation_does_not_reach_is_refused():
    """Better out of scope than scored against whatever the run happened to end on."""
    from rattus.data.literature import InVivoObs

    treated = _fake_run([0, 10, 20], [1.0, 4.0, 2.0])
    vehicle = _fake_run([0, 10, 20], [1.0, 1.0, 1.0])
    late = InVivoObs(
        compound="probe", endpoint="dialysis.dopamine", value=200.0,
        units="percent", basis="percent_of_baseline", dose_mg_kg=2.0,
        route="ip", window_min=(180.0, 240.0), region="dorsal_striatum")
    with pytest.raises(twin.OutOfScope):
        twin.read_dialysis(treated, vehicle, late)


def test_a_suppression_is_read_as_a_trough_not_a_rebound():
    """The peak statistic has to follow the effect's own sign.

    An inhibitor drives a pool down; taking the maximum of the fold series
    would return the pre-drug baseline or a late rebound and score the
    suppression as no effect at all.
    """
    from rattus.data.literature import InVivoObs

    treated = _fake_run([0, 20, 40, 60], [1.0, 0.3, 0.5, 1.05])
    vehicle = _fake_run([0, 20, 40, 60], [1.0, 1.0, 1.0, 1.0])
    obs = InVivoObs(
        compound="probe", endpoint="dialysis.dopamine", value=30.0,
        units="percent", basis="percent_of_baseline", dose_mg_kg=1.0,
        route="ip", window_min=(0.0, 60.0), region="dorsal_striatum")
    assert twin.read_dialysis(treated, vehicle, obs) == pytest.approx(30.0)


def test_a_result_without_trajectories_is_out_of_scope_not_a_failure():
    """A run that cannot answer a windowed row must say so in words.

    Cached runs written before the transmitter trajectories were retained do
    not carry them, and the reader reaches for them.  Without care that is an
    AttributeError, which the scorecard records as a simulation *failure* --
    blaming the organism for a missing field in a cache file.  The distinction
    matters because failures are what you investigate and scope gaps are what
    you read.
    """
    from rattus.data.literature import InVivoObs

    obs = InVivoObs(compound="x", endpoint="dialysis.dopamine", value=400.0,
                    units="percent", basis="percent_of_baseline",
                    dose_mg_kg=1.0, route="ip", window_min=(0.0, 60.0),
                    region="dorsal_striatum")
    stale = twin._Shim({"transmitters": [
        {"pool": "DA_dorsal_striatum", "concentration_uM": 0.04}]})
    with pytest.raises(twin.OutOfScope) as exc:
        twin.read_dialysis(stale, stale, obs)
    assert "trajectory" in str(exc.value)

    scored = twin._score_one(obs, stale, stale)
    assert scored.status == "out_of_scope", scored.status


def test_predicting_no_effect_is_not_a_directional_success():
    """The sign test must not count a flat prediction as an increase.

    `(pred >= 1) == (obs >= 1)` puts *no effect* on the same side of the
    comparison as *an increase*, so a model that predicted a pool would not
    move at all scored a directional success against a measured doubling. On
    the corpus pass that wrote this test, 32 of 217 scored rows were collecting
    agreement that way, and the headline sign figure read 91.5% where the
    dead-banded one was 73.7%. The compounds doing it are real misses the
    model has no mechanism for -- MDMA on accumbens dopamine, venlafaxine on
    cortical noradrenaline, modafinil, thioperamide, THC -- which is exactly
    what a direction metric exists to surface.
    """
    agree = twin._directions_agree
    # a flat prediction agrees with nothing but a flat observation
    assert not agree(1.0, 2.2)
    assert not agree(1.0, 0.5)
    assert agree(1.0, 1.0)
    assert agree(1.0, 1.0 + twin.SIGN_DEAD_BAND / 2)
    # real directions still behave
    assert agree(2.0, 1.5) and agree(0.5, 0.8)
    assert not agree(2.0, 0.5) and not agree(0.5, 2.0)
    # The band is set by the corpus's own null results, which are entered as
    # the numbers their papers printed rather than as exactly 1.0: a value
    # within it must read as no effect, and a clearly reported effect must not.
    from rattus.data.literature import CORPUS
    folds = [abs(o.as_fold() - 1.0) for o in CORPUS
             if o.basis in ("percent_of_baseline", "fraction_of_baseline",
                            "fraction_of_vehicle")
             and o.as_fold() is not None]
    nulls = [f for f in folds if f <= 0.02]
    assert nulls, "no near-null rows left to calibrate the band against"
    for f in nulls:
        assert twin._direction(1.0 + f) == 0, f
    for f in (0.10, 0.35, 1.0):
        assert twin._direction(1.0 + f) == 1 and twin._direction(1.0 - f) == -1


def test_a_flat_prediction_against_a_measured_rise_is_scored_as_disagreement():
    """End to end through the scorer, not just the helper."""
    from rattus.data.literature import InVivoObs

    obs = InVivoObs(compound="x", endpoint="dialysis.dopamine", value=220.0,
                    units="percent", basis="percent_of_baseline",
                    dose_mg_kg=3.0, route="ip", window_min=(0.0, 60.0),
                    region="nucleus_accumbens")
    flat = twin._Shim({"timeseries": {
        "neural_time_h": [0.0, 0.25, 0.5, 0.75, 1.0],
        "transmitter_DA_accumbens_uM": [0.008] * 5}})
    s = twin._score_one(obs, flat, flat)
    assert s.status == "scored" and s.mode == "magnitude"
    assert s.sign_agrees is False, s.sign_agrees


def test_a_compound_the_model_cannot_place_is_out_of_scope_downstream():
    """An inert organism is not a prediction of no effect.

    The affinity model refuses a target whose nearest annotated ligand is
    below its similarity floor. For twenty of the corpus's eighty-two
    compounds every target is refused that way -- MK-801, DOI, MDMA,
    pentobarbital, THC, venlafaxine and modafinil among them -- so the
    organism never moves and 138 corpus rows were being scored against that
    stillness, collecting credit or blame for an answer the model never gave.

    Declining the affinity is correct. The refusal has to travel downstream
    with it.
    """
    from rattus.data.literature import InVivoObs

    inert = twin._Shim({"interactions": [], "timeseries": {
        "neural_time_h": [0.0, 0.5, 1.0],
        "transmitter_DA_accumbens_uM": [0.008] * 3}})

    pd_row = InVivoObs(compound="MDMA", endpoint="dialysis.dopamine",
                       value=220.0, units="percent",
                       basis="percent_of_baseline", dose_mg_kg=3.0, route="ip",
                       window_min=(0.0, 60.0), region="nucleus_accumbens")
    s = twin._score_one(pd_row, inert, inert)
    assert s.status == "out_of_scope", s.status
    assert "inert" in s.reason and "not a prediction" in s.reason

    # a compound that does engage something is still scored
    engaged = twin._Shim({"interactions": [{"target": "DAT"}], "timeseries": {
        "neural_time_h": [0.0, 0.5, 1.0],
        "transmitter_DA_accumbens_uM": [0.008, 0.02, 0.012]}})
    veh = twin._Shim({"interactions": [], "timeseries": {
        "neural_time_h": [0.0, 0.5, 1.0],
        "transmitter_DA_accumbens_uM": [0.008] * 3}})
    assert twin._score_one(pd_row, engaged, veh).status == "scored"


def test_pharmacokinetics_is_still_scored_for_an_inert_compound():
    """A free fraction comes from the structure, not from what it binds.

    Valproate engages no target in this model and its `pk.fu_plasma` row is
    still a fair test of the binding model, so the downstream refusal must not
    swallow it.
    """
    from rattus.data.literature import InVivoObs

    inert = twin._Shim({"interactions": [],
                        "disposition": {"fu_plasma": 0.3}})
    row = InVivoObs(compound="valproate", endpoint="pk.fu_plasma", value=0.02,
                    units="fraction", basis="absolute", dose_mg_kg=10.0,
                    route="iv", window_min=(0.0, 1.0))
    s = twin._score_one(row, inert, inert)
    assert s.status == "scored", (s.status, s.reason)


def test_most_of_the_corpus_is_pharmacologically_reachable():
    """How many corpus compounds the organism cannot engage at all.

    This was twenty of eighty-two, covering 138 of 1,159 rows: the affinity
    gate refused every target for MK-801, DOI, MDMA, THC, venlafaxine,
    modafinil and others, so the organism was inert to them and those rows
    were scored against its stillness. The targets existed; the evidence did
    not. Supplying measured affinities -- the remedy the gate is designed to
    accept -- brought it to nine compounds and 37 rows.

    The bound is deliberately loose. It is here to stop the census growing
    back unnoticed, not to pin a number: a new corpus compound with no
    affinity data is a legitimate state, and this test says so in the failure
    message rather than forbidding it.
    """
    from rattus.calibrate import _compounds
    from rattus.data.literature import CORPUS
    from rattus.engines.molecular import MolecularEngine

    names = sorted({o.compound for o in CORPUS} - {"vehicle"})
    rows = {n: sum(1 for o in CORPUS if o.compound == n) for n in names}
    cm = _compounds(names)
    eng = MolecularEngine()

    inert = []
    for n in names:
        c = cm.get(n)
        if c is None or len(eng.profile(c)) == 0:
            inert.append(n)
    inert_rows = sum(rows[n] for n in inert)
    total = sum(rows.values())

    assert inert_rows <= 0.06 * total, (
        f"{len(inert)} of {len(names)} compounds engage no target, covering "
        f"{inert_rows} of {total} corpus rows: {sorted(inert)}. Either add the "
        "affinity, or add the target, or raise this bound deliberately")


def test_the_compounds_that_were_unplaceable_are_placed_at_the_right_targets():
    """Not just placed -- placed where the pharmacology says.

    A compound can be rescued from the applicability gate and still be wrong,
    so each of these asserts the target that matters for it rather than merely
    that something was found.
    """
    from rattus.calibrate import _compounds
    from rattus.engines.molecular import MolecularEngine

    expected = {
        "MK-801": "NMDA", "DOI": "5HT2A", "THC": "CB1", "MDMA": "NET",
        "venlafaxine": "SERT", "modafinil": "DAT", "WAY-100635": "5HT1A",
        "dofetilide": "hERG", "harmaline": "MAO_A", "fenfluramine": "SERT",
        "tramadol": "MOR",
    }
    eng = MolecularEngine()
    cm = _compounds(sorted(expected))
    for name, target in expected.items():
        prof = eng.profile(cm[name])
        hits = {i.target for i in prof}
        assert target in hits, f"{name}: expected {target}, got {sorted(hits)}"

    # and the false positive that adding tramadol created is suppressed by an
    # explicit inactive rather than by loosening the gate
    ven = {i.target: i.pKi for i in eng.profile(cm["venlafaxine"])}
    assert ven.get("MOR", 0.0) < 5.5, ven


# ---------------------------------------------------------------------------
# release potency, clearance split and the transmitter store
# ---------------------------------------------------------------------------

def test_release_potency_is_not_the_binding_constant():
    """A releaser's drive must come from its release assay, not its KD.

    The two differ by one to two orders of magnitude at a monoamine
    transporter, and driving reverse transport from the binding constant put
    every releaser in the wrong regime: it made the drive a ratio of
    dissociation constants, which manufactured a regional ordering the
    pharmacology does not have.
    """
    from rattus.engines.molecular import MolecularEngine
    eng = MolecularEngine()
    cmp = eng.register("amphetamine", "CC(N)Cc1ccccc1")
    by_t = {i.target: i for i in eng.profile(cmp)}
    for tgt, ec50 in (("DAT", 24.8), ("NET", 7.2)):
        i = by_t[tgt]
        assert i.release_ec50_nM == pytest.approx(ec50), tgt
        # the whole point: the measured release potency is far below the KD
        assert i.release_ec50_nM < 0.1 * i.KD_nM, (
            f"{tgt}: release EC50 {i.release_ec50_nM} is not well below "
            f"KD {i.KD_nM}, so the two have been conflated again")


def test_release_potency_is_never_inferred_from_a_neighbour():
    """An unmeasured release potency is refused, not interpolated.

    Fenfluramine is an amphetamine with a trifluoromethyl and an N-ethyl and
    releases no dopamine below 10 uM, so chemical similarity carries no
    information about release potency and a similarity-weighted value would be
    an invention.
    """
    from rattus.engines.molecular import MolecularEngine
    from rattus.data import reference as ref
    eng = MolecularEngine()
    # a releaser-shaped structure that is not in the measured table
    cmp = eng.register("4-methylamphetamine", "CC(N)Cc1ccc(C)cc1")
    assert cmp.name not in ref.RELEASE_EC50_nM
    for i in eng.profile(cmp):
        if i.releaser_efficacy > 0:
            assert i.release_ec50_nM == 0.0
            assert any("no measured release EC50" in n for n in i.notes)


def test_clearance_split_keeps_the_resting_state_a_fixed_point():
    """Splitting a pool's clearance must not move where it rests.

    The split is made at the resting point for exactly this reason: the two
    routes have to sum to the clearance that held the pool at its measured
    basal concentration, whatever share is declared.  Getting this wrong
    produces a drift that looks exactly like a drug effect, which is the
    failure mode this suite exists to catch.
    """
    from rattus.data.transmitters import pools
    for p in pools():
        U = (p.vmax * p.basal_uM / (p.km + p.basal_uM)
             + p.diffusion * p.basal_uM)
        if p.noncarrier_share > 0.0:
            k_nc = max(p.diffusion,
                       p.noncarrier_share * U / p.basal_uM)
            carrier_rest = U - k_nc * p.basal_uM
            vmax_c = (carrier_rest * (p.km + p.basal_uM) / p.basal_uM
                      if carrier_rest > 0 else 0.0)
        else:
            k_nc, vmax_c = p.diffusion, p.vmax
        rest = vmax_c * p.basal_uM / (p.km + p.basal_uM) + k_nc * p.basal_uM
        assert rest == pytest.approx(U, rel=1e-9), p.name


def test_noncarrier_share_is_affordable_on_the_mass_budget():
    """Every pool's first-order clearance must be payable from its own store.

    The non-carrier route is first-order, so it is the only clearance term
    that keeps scaling once the carrier saturates, and a share chosen from a
    turnover citation can easily exceed what the terminal field can supply.
    The reference condition is a fivefold rise with no more than a fifth of
    the store drawn down; it is below every releaser row in the corpus, so
    this is a necessary condition rather than a fit to one.
    """
    from rattus.data.transmitters import pools
    f_ec, g_syn, fold, s_ref = 0.20, 2.0, 5.0, 0.80
    for p in pools():
        if p.tissue_nmol_per_g <= 0.0 or p.noncarrier_share <= 0.0:
            continue
        U = (p.vmax * p.basal_uM / (p.km + p.basal_uM)
             + p.diffusion * p.basal_uM)
        j_syn0 = p.turnover_per_h * p.tissue_nmol_per_g / 3600.0
        k_nc = max(p.diffusion, p.noncarrier_share * U / p.basal_uM)
        loss0 = min(f_ec * k_nc * p.basal_uM, j_syn0)
        j_intra0 = j_syn0 - loss0
        avail = j_syn0 * (1 + g_syn * (1 - s_ref)) - j_intra0 * s_ref
        bound = avail / (f_ec * fold * p.basal_uM) * p.basal_uM / U
        assert p.noncarrier_share <= bound * 1.02, (
            f"{p.name}: non-carrier share {p.noncarrier_share} exceeds the "
            f"{bound:.4f} its measured content and turnover can pay for")


def test_store_rests_where_it_starts():
    """An untreated store must not drift, in either neural mode."""
    from rattus.organism import VirtualRat, ExperimentConfig, VEHICLE
    cfg = ExperimentConfig(resolution="integrated", duration_hours=1.0)
    res = VirtualRat().run(VEHICLE, cfg)
    stores = [r["store_fraction"] for r in res.transmitters
              if "store_fraction" in r]
    assert stores, "no store was reported at all"
    for v in stores:
        assert v == pytest.approx(1.0, abs=2e-3), stores


def test_the_releaser_layer_against_four_measurements_at_once():
    """One amphetamine run, four independent things it has to get right.

    They are checked together because they come from one simulation and
    because each is a different way for the mechanism to be wrong:

    * **Magnitude.** The extracellular rise is of order tenfold.
    * **Tissue content.** It is *not* significantly depleted at 2 mg/kg -- only
      above about 2.5 mg/kg does it fall -- so a store that reproduced the
      magnitude by emptying itself would be fitting one measurement by
      breaking another.
    * **Regional ratio.** Cortical dopamine rises *less* than striatal in the
      corpus, 8.8-fold against 11.5, a ratio of 0.77.  This model still has
      the ratio the wrong side of one, and the assertion is a ceiling on how
      wrong rather than a claim that it is right: 1.27 now, against 2.02
      before reverse transport was driven by release potency and each pool's
      clearance was split between its carrier and its enzymes.  The residual
      is real -- amphetamine releases more potently at the noradrenaline
      transporter, which is what clears cortical dopamine, and the cortical
      pool being six times less carrier-dependent damps that without
      reversing it.
    * **Time to peak.** Twenty to thirty minutes after an intraperitoneal
      dose.  Nothing was fitted to it, and it is the store's own time
      constant that produces it: without a store the pool simply tracks
      exposure and peaks with it.
    """
    from rattus.organism import (VirtualRat, ExperimentConfig, CompoundSpec,
                                 DoseSpec)
    cfg = ExperimentConfig(resolution="integrated", duration_hours=2.0)
    spec = CompoundSpec(name="amphetamine", smiles="CC(N)Cc1ccccc1",
                        doses=[DoseSpec(mg_per_kg=2.0, route="ip")])
    res = VirtualRat().run(spec, cfg)
    rows = {r["pool"]: r for r in res.transmitters}
    ts = res.timeseries
    t_min = np.asarray(ts["neural_time_h"], dtype=float) * 60.0

    def trace(pool):
        return np.asarray(ts[f"transmitter_{pool}_uM"],
                          dtype=float) / rows[pool]["basal_uM"]

    striatal = trace("DA_dorsal_striatum")
    assert 3.0 < striatal.max() < 30.0, striatal.max()
    assert rows["DA_dorsal_striatum"]["store_fraction"] > 0.6, (
        "the striatal store is drawn down further than the tissue assay "
        f"allows at this dose: {rows['DA_dorsal_striatum']['store_fraction']}")
    ratio = float(trace("DA_cortex").max() / striatal.max())
    assert ratio < 1.5, (
        f"the cortex-to-striatum ratio is {ratio:.2f}; the measurement is "
        "0.77 and this model was at 2.02 before the release potencies and "
        "the clearance split, so anything at or above 1.5 is a regression")
    tmax = float(t_min[striatal.argmax()])
    assert 8.0 < tmax < 45.0, f"striatal dopamine peaks at {tmax:.0f} min"


# ---------------------------------------------------------------------------
# the nociceptive pathway
# ---------------------------------------------------------------------------

#: Untreated animals for the nociception tests, keyed on what determines
#: them.  Held at module level because each one is an organ-resolution
#: organism: a test that compares two doses against a control otherwise builds
#: four, and on a machine whose memory is mostly held by something else the
#: fourth is where the process is killed.  CPython does not return freed arena
#: memory, so sequential runs accumulate even when each one is released.
_NOCI_VEHICLES: dict[tuple[str, float], object] = {}


def _noci_run(name, smiles, mg, preparation, hours=1.5):
    from rattus.organism import (VirtualRat, ExperimentConfig, CompoundSpec,
                                 DoseSpec, VEHICLE)
    from dataclasses import replace as _replace
    import numpy as _np
    cfg = ExperimentConfig(resolution="organ", duration_hours=hours)
    rat = VirtualRat()
    vkey = (preparation, round(hours, 6))
    veh = _NOCI_VEHICLES.get(vkey)
    if veh is None:
        veh = rat.run(_replace(VEHICLE, nociceptive_preparation=preparation),
                      cfg)
        _NOCI_VEHICLES[vkey] = veh
    spec = CompoundSpec(name=name, smiles=smiles,
                        doses=[DoseSpec(mg_per_kg=mg, route="ip")],
                        nociceptive_preparation=preparation)
    res = rat.run(spec, cfg)

    def ratio(drive, lo=20.0, hi=60.0):
        k = f"noci_{drive}_drive"
        tt = _np.asarray(res.timeseries["noci_time_h"], dtype=float) * 60.0
        a = _np.asarray(res.timeseries[k], dtype=float)
        b = _np.asarray(veh.timeseries[k], dtype=float)
        inside = (tt >= lo) & (tt <= hi)
        return float(1.0 / (a[inside] / b.mean()).min())

    return res, veh, ratio


def test_an_untreated_dorsal_horn_is_exactly_at_rest():
    """Whatever the preparation, vehicle is the reference and must be flat.

    The sensitised preparations deliberately raise dorsal-horn gain, so the
    thing to check is not that the drive is 1.0 but that it is *stationary*:
    every corpus row is a fraction of a vehicle animal in the same
    preparation, so a drifting control would be read as a drug effect in
    whichever direction it drifted.
    """
    from rattus.organism import (VirtualRat, ExperimentConfig, VEHICLE)
    from dataclasses import replace as _replace
    cfg = ExperimentConfig(resolution="organ", duration_hours=1.0)
    for prep in ("naive", "inflamed", "nerve_injury"):
        res = VirtualRat().run(
            _replace(VEHICLE, nociceptive_preparation=prep), cfg)
        a = np.asarray(res.timeseries["noci_tail_flick_drive"], dtype=float)
        tail = a[a.size // 2:]
        assert tail.std() / max(tail.mean(), 1e-9) < 0.02, (prep, tail[:5])
        if prep == "naive":
            assert abs(float(a[-1]) - 1.0) < 1e-6, a[-1]
            assert res.nociception["sensitisation"] == pytest.approx(0.0)
        else:
            assert res.nociception["sensitisation"] > 0.5, prep


def test_morphine_antinociception_is_graded_across_its_dose_range():
    """The shape, which is what the pathway has to earn rather than be given.

    The corpus runs morphine from 1 to 10 mg/kg and the tail-flick effect runs
    from 1.25-fold to 3.4.  Reproducing that needs the driving term to change
    by about threefold over the range, and receptor occupancy does not: on
    this model's own exposure and affinity, mu occupancy is 98 per cent at the
    bottom of the range.  What makes it graded is that a circuit effect
    follows a functional EC50 well above the binding constant.  If that is
    ever removed, this test fails as a flat line at the assay ceiling rather
    than as a wrong number.
    """
    _, _, r1 = _noci_run("morphine", "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
                         1.0, "naive")
    _, _, r10 = _noci_run("morphine", "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
                          10.0, "naive")
    low, high = r1("tail_flick"), r10("tail_flick")
    assert 1.05 < low < 1.6, f"1 mg/kg gives {low:.2f}, measured 1.25"
    assert 2.0 < high < 4.0, f"10 mg/kg gives {high:.2f}, measured 3.4"
    assert high > 1.6 * low, (
        f"the dose-response is flat: {low:.2f} at 1 mg/kg and {high:.2f} at "
        "10, where the measurement spans 1.25 to 3.4")


def test_a_tail_flick_is_more_opioid_sensitive_than_a_hot_plate():
    """Measured ordering: 2.6-fold against 2.2 at the same 5 mg/kg.

    It comes out of weighting the spinal and supraspinal arms rather than
    adding them.  Adding them gives the opposite ordering, and a magnitude
    score alone would not localise that.
    """
    _, _, r = _noci_run("morphine", "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
                        5.0, "naive")
    assert r("tail_flick") > r("hot_plate")


def test_an_opioid_antagonist_is_not_an_analgesic():
    """Naloxone occupies mu and must do nothing, which occupancy alone cannot say.

    If the driving term were occupancy without intrinsic efficacy, naloxone
    would be the most potent analgesic in the corpus.
    """
    _, _, r = _noci_run("naloxone",
                        "C=CCN1CCC23c4c5ccc(O)c4OC2C(=O)CCC3(O)C1C5",
                        1.0, "naive")
    assert abs(r("tail_flick") - 1.0) < 0.08, r("tail_flick")


def test_an_anti_inflammatory_works_only_where_there_is_inflammation():
    """The dissociation that makes a cyclooxygenase inhibitor what it is.

    Ibuprofen does nothing to a naive thermal threshold and raises an inflamed
    one.  It falls out of writing the prostaglandin term as a *rise* above
    resting: with no sensitisation there is no prostaglandin to remove, so the
    drug has nothing to act on.  An analgesia gain would have moved both.
    """
    _, _, naive = _noci_run("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                            30.0, "naive")
    _, _, inflamed = _noci_run("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                               30.0, "inflamed")
    assert abs(naive("tail_flick") - 1.0) < 0.02, naive("tail_flick")
    assert inflamed("mechanical") > 1.2, inflamed("mechanical")


def test_a_gabapentinoid_works_only_after_nerve_injury():
    """The other dissociation, and the one that needs the preparation to exist.

    Gabapentin reverses nerve-injury allodynia and does nothing to a naive
    tail flick, because the subunit it binds is upregulated in an injured
    dorsal root ganglion and barely present otherwise.
    """
    _, _, naive = _noci_run("gabapentin", "NCC1(CC(=O)O)CCCCC1", 100.0,
                            "naive")
    _, _, injured = _noci_run("gabapentin", "NCC1(CC(=O)O)CCCCC1", 100.0,
                              "nerve_injury")
    assert abs(naive("tail_flick") - 1.0) < 0.02, naive("tail_flick")
    assert injured("mechanical") > 1.3, injured("mechanical")


def test_no_corpus_domain_is_unrepresented_any_more():
    """Nociception was the last one, and the register must say so honestly.

    This is a guard against the register drifting back into use as a place to
    put a domain that is merely hard.
    """
    from rattus.twin import UNREPRESENTED_DOMAINS, READERS
    from rattus.data.literature import CORPUS
    assert UNREPRESENTED_DOMAINS == {}
    domains = {r.domain for r in CORPUS.rows}
    for d in domains:
        assert d in READERS or any(
            k.startswith(d) for k in READERS), f"{d} has no reader"


def test_a_fingerprint_is_the_same_in_every_process():
    """Molecular similarity must not depend on which process computed it.

    Python salts ``hash`` for strings with a per-process seed, and this
    fingerprint was built with it. Every Tanimoto similarity therefore
    differed between runs, so every Gaussian-process kernel entry differed, so
    every predicted affinity differed, and so did the applicability gate that
    decides whether a target is assessable at all.

    It was not a last-decimal-place effect. Two identical cocaine runs -- same
    seed, same code, separate processes -- gave peak accumbens dopamine of
    4.48-fold and 1.33-fold, because a predicted pKi moved about 0.04 log
    units and the pool sat near a sensitive point. An earlier session recorded
    that divergence as unreproducible and discarded it, having checked
    determinism *within* a process, where it holds.

    The test has to cross a process boundary with a different salt, because
    that is the only place the bug was ever visible: asserting it in-process
    passes against the broken code.
    """
    import json

    prog = (
        "import json, hashlib, numpy as np;"
        "from rattus.chem import parse_smiles, morgan_fingerprint;"
        "from rattus.engines.molecular import MolecularEngine;"
        "smi='COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C';"
        "fp=morgan_fingerprint(parse_smiles(smi));"
        "eng=MolecularEngine(); c=eng.register('cocaine', smi);"
        "print(json.dumps({"
        "'fp': hashlib.sha256(np.ascontiguousarray(fp)).hexdigest(),"
        "'pki': {i.target: i.pKi for i in eng.profile(c)}}))"
    )
    out = []
    for salt in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": salt}
        r = subprocess.run([sys.executable, "-c", prog], capture_output=True,
                           text=True, env=env, timeout=600,
                           cwd=str(Path(__file__).resolve().parents[1]))
        assert r.returncode == 0, r.stderr[-2000:]
        out.append(json.loads(r.stdout.strip().splitlines()[-1]))

    assert out[0]["fp"] == out[1]["fp"] == out[2]["fp"], (
        "the fingerprint depends on PYTHONHASHSEED, so molecular similarity "
        "is not reproducible between processes")
    for other in out[1:]:
        assert other["pki"] == out[0]["pki"], (
            "predicted affinities differ between processes: "
            f"{out[0]['pki']} vs {other['pki']}")


def test_the_releasing_gain_stays_one_number():
    """One fitted gain, not one per pool, and a guard on that staying true.

    The four pools the releaser rows cover imply four different gains, and
    replacing the single global value with them would reproduce every
    measurement exactly -- which is precisely why it must not be done. Five
    physical quantities were tested as a regional scaling and none explains
    the spread (`docs/VALIDATION.md`), so a per-pool gain would be four fitted
    coefficients where there is one, bought with the only thing that makes the
    accuracy mean anything.

    This test is cheap and structural rather than numerical: it asserts that
    the releasing gain is a single scalar in the parameter set and that the
    pool table carries no per-pool releasing coefficient for it to become.
    """
    from rattus.engines.neural import NeuralEngine
    from rattus.data.transmitters import pools as pool_table

    th = NeuralEngine().params.nominal()
    # The releasing *gain* specifically.  `release_overfill_gain` is a
    # different quantity -- how much a terminal holding more than usual
    # releases per impulse -- and is not a regional coefficient.
    assert "releaser_turnover_gain" in th
    assert isinstance(th["releaser_turnover_gain"], float)

    fields = pool_table()[0].__dataclass_fields__
    offenders = [f for f in fields if "releas" in f or "efflux" in f]
    assert not offenders, (
        f"the pool table has gained a per-pool releasing coefficient: "
        f"{offenders}. The regional spread is a documented 2.4-fold residual "
        "with no mechanism behind it, and absorbing it into the data table "
        "would hide it rather than explain it.")


def test_only_the_three_known_parameters_are_fitted():
    """Fitted parameters are enumerated, so a fourth cannot appear quietly.

    A fitted parameter is one whose value came from the endpoint it is then
    scored against, so each one converts a domain from a test into a
    calibration. Three are declared and documented: the releasing gain and
    the two opioid gains. The guard is on the count and the names, because the
    failure mode is not a bad value -- it is an extra one appearing without
    the corresponding admission in the documentation.
    """
    from rattus.organism import VirtualRat, ExperimentConfig, VEHICLE

    orc, _ = VirtualRat().build(
        VEHICLE, ExperimentConfig(resolution="integrated",
                                  duration_hours=0.01))
    fitted = sorted(r["name"] for r in orc.audit()
                    if r["evidence"] == "fitted")
    assert fitted == ["opioid_spinal_gain", "opioid_supraspinal_gain",
                      "releaser_turnover_gain"], (
        f"the set of fitted parameters has changed: {fitted}. Each one makes "
        "the domain it was fitted against calibration rather than validation, "
        "so a new one needs that said in docs/VALIDATION.md.")


# ---------------------------------------------------------------------------
# occupancy is read over the window it was measured in
# ---------------------------------------------------------------------------

def _fake_occupancy_run(minutes, series: dict[str, list[float]]):
    import types
    ts = {"occupancy_time_h": [m / 60.0 for m in minutes]}
    for site, vals in series.items():
        ts[f"occupancy_{site}"] = list(vals)
    return types.SimpleNamespace(timeseries=ts, occupancy=[])


def test_an_occupancy_observation_is_not_read_at_the_end_of_the_run():
    """The second reader with the same defect the dialysis reader had.

    `read_occupancy` used to take the occupancy table out of the organism's
    final state.  Every occupancy row in this corpus is measured thirty to
    ninety minutes after dosing, while the run deliberately continues past
    that window so the exposure rows sharing the simulation get their
    elimination phase, so the table was read at a time nothing was measured
    at.  Over haloperidol, cocaine, amphetamine and morphine the unbound brain
    concentration averaged across the stated window is 1.8 to 3.7 times the
    end-of-run value, and occupancy saturates in it, so the old reading was
    biased downwards on every row that was not already saturated: across
    haloperidol's and cocaine's fourteen rows the mean absolute error was
    0.137 read at the end of the run against 0.078 read over the window.
    """
    from rattus.data.literature import InVivoObs

    minutes = [0, 15, 30, 60, 90, 110]
    run = _fake_occupancy_run(minutes, {"D2@dorsal_striatum":
                                        [0.0, 0.9, 0.8, 0.6, 0.4, 0.1]})

    def obs(**kw):
        return InVivoObs(
            compound="probe", endpoint="occupancy.D2", value=0.6,
            units="fraction", basis="absolute", dose_mg_kg=0.5, route="sc",
            window_min=(30.0, 90.0), region="dorsal_striatum", **kw)

    # unstated: the mean over the interval the literature samples across
    assert twin.read_occupancy(run, None, obs()) == pytest.approx(0.6)
    assert twin.read_occupancy(
        run, None, obs(window_statistic="peak")) == pytest.approx(0.8)
    assert twin.read_occupancy(
        run, None, obs(window_statistic="endpoint")) == pytest.approx(0.4)
    # and the end of the run, 0.1, is not any of them
    assert twin.read_occupancy(run, None, obs()) > 0.5


def test_an_occupancy_window_the_run_does_not_reach_is_refused():
    from rattus.data.literature import InVivoObs

    run = _fake_occupancy_run([0, 10, 20], {"D2@dorsal_striatum":
                                            [0.0, 0.5, 0.4]})
    late = InVivoObs(
        compound="probe", endpoint="occupancy.D2", value=0.6, units="fraction",
        basis="absolute", dose_mg_kg=0.5, route="sc",
        window_min=(30.0, 90.0), region="dorsal_striatum")
    with pytest.raises(twin.OutOfScope):
        twin.read_occupancy(run, None, late)


def test_a_target_the_run_never_touched_is_scored_as_zero_occupancy():
    """Predicting no interaction is a prediction, and is scored as one."""
    from rattus.data.literature import InVivoObs

    run = _fake_occupancy_run([0, 30, 60, 90],
                              {"D2@dorsal_striatum": [0.0, 0.5, 0.5, 0.5]})
    obs = InVivoObs(
        compound="probe", endpoint="occupancy.SERT", value=0.4,
        units="fraction", basis="absolute", dose_mg_kg=0.5, route="sc",
        window_min=(30.0, 90.0))
    assert twin.read_occupancy(run, None, obs) == 0.0
    missing = InVivoObs(
        compound="probe", endpoint="occupancy.NOT_A_TARGET", value=0.4,
        units="fraction", basis="absolute", dose_mg_kg=0.5, route="sc",
        window_min=(30.0, 90.0))
    with pytest.raises(twin.OutOfScope):
        twin.read_occupancy(run, None, missing)


def test_a_run_records_the_occupancy_of_every_site_the_drug_reaches():
    """Structural: without the trajectory the reader has only the final state.

    The series are reconstructed from the recorded state vectors by the
    receptor engine's own equilibrium, so this also checks they are not
    constant -- a flat series would mean the reconstruction had read one
    instant and broadcast it.
    """
    from rattus.data.literature.structures import STRUCTURES
    from rattus.organism import CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat

    res = VirtualRat().run(
        CompoundSpec(name="haloperidol", smiles=STRUCTURES["haloperidol"],
                     doses=[DoseSpec(mg_per_kg=0.5, route="sc")]),
        ExperimentConfig(duration_hours=110 / 60.0, resolution="molecular",
                         behaviour=False, calibrate_biomechanics=False,
                         wall_budget_s=300))
    ts = res.timeseries
    assert "occupancy_time_h" in ts
    sites = [k for k in ts if k.startswith("occupancy_") and k != "occupancy_time_h"]
    assert any(k.startswith("occupancy_D2@") for k in sites), sites[:5]
    for k in sites:
        assert len(ts[k]) == len(ts["occupancy_time_h"])
    d2 = [ts[k] for k in sites if k.startswith("occupancy_D2@")][0]
    assert d2[0] == pytest.approx(0.0, abs=1e-6)
    assert max(d2) > 0.5
    assert max(d2) > d2[-1]


def test_the_occupancy_trajectory_agrees_with_the_final_state_table():
    """Two routes to the same quantity, which must not have drifted apart.

    The table is computed from the final state by `occupancy_table`; the last
    point of the trajectory is computed from the last recorded state vector by
    `occupancies`.  They are the same instant and must agree, or one of them
    is reading something the other is not.
    """
    from rattus.data.literature.structures import STRUCTURES
    from rattus.organism import CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat

    res = VirtualRat().run(
        CompoundSpec(name="cocaine", smiles=STRUCTURES["cocaine"],
                     doses=[DoseSpec(mg_per_kg=10.0, route="ip")]),
        ExperimentConfig(duration_hours=1.0, resolution="molecular",
                         behaviour=False, calibrate_biomechanics=False,
                         wall_budget_s=300))
    table = {r["site"]: float(r["drug_occupancy"]) for r in res.occupancy}
    checked = 0
    for key, series in res.timeseries.items():
        if not key.startswith("occupancy_") or key == "occupancy_time_h":
            continue
        site = key[len("occupancy_"):]
        if site not in table or table[site] < 1e-4:
            continue
        assert series[-1] == pytest.approx(table[site], abs=2e-3), site
        checked += 1
    assert checked >= 1


def _fake_table_run(prefix, minutes, series: dict[str, list[float]], **final):
    import types
    ts = {f"{prefix}_time_h": [m / 60.0 for m in minutes]}
    for k, vals in series.items():
        ts[f"{prefix}_{k}"] = list(vals)
    return types.SimpleNamespace(timeseries=ts, systemic=final.get("systemic", {}),
                                 endocrine=final.get("endocrine", {}))


def test_a_physiological_delta_is_read_over_the_window_not_at_the_end():
    """The third reader with the same defect, found by auditing for it.

    `read_physiology` took the systemic table out of the final state.  The run
    continues twenty minutes past the window it is serving, so for a
    short-acting compound that is well down the recovery: amphetamine 2 mg/kg
    ip against this corpus's (0, 120) minute window gives a heart-rate change
    of -3.3 bpm at the end of the run, -5.8 as the window mean and -8.8 at the
    window extremum.
    """
    from rattus.data.literature import InVivoObs

    minutes = [0, 30, 60, 90, 120, 140]
    treated = _fake_table_run("sys", minutes,
                              {"heart_rate_bpm": [350, 320, 330, 340, 346, 349]},
                              systemic={"heart_rate_bpm": 349.0})
    vehicle = _fake_table_run("sys", minutes,
                              {"heart_rate_bpm": [350] * 6},
                              systemic={"heart_rate_bpm": 350.0})

    def obs(**kw):
        return InVivoObs(
            compound="probe", endpoint="physiology.heart_rate", value=-30.0,
            units="bpm", basis="delta_absolute", dose_mg_kg=2.0, route="ip",
            window_min=(0.0, 120.0), **kw)

    # the maximal change, which is the convention this literature reports
    assert twin.read_physiology(treated, vehicle, obs()) == pytest.approx(-30.0)
    assert twin.read_physiology(
        treated, vehicle, obs(window_statistic="endpoint")) == pytest.approx(-4.0)
    mean = twin.read_physiology(treated, vehicle, obs(window_statistic="mean"))
    assert -30.0 < mean < -10.0, mean
    # and -1.0, the end of the run, is none of them
    assert twin.read_physiology(treated, vehicle, obs()) < -20.0


def test_a_hormone_is_read_as_the_mean_over_the_window():
    from rattus.data.literature import InVivoObs

    minutes = [0, 30, 60, 90, 110]
    treated = _fake_table_run("endo", minutes,
                              {"prolactin_ng_ml": [6.0, 60.0, 80.0, 90.0, 95.0]},
                              endocrine={"prolactin_ng_ml": 95.0})
    vehicle = _fake_table_run("endo", minutes,
                              {"prolactin_ng_ml": [6.0] * 5},
                              endocrine={"prolactin_ng_ml": 6.0})
    obs = InVivoObs(
        compound="probe", endpoint="endocrine.prolactin", value=12.0,
        units="fold", basis="fraction_of_vehicle", dose_mg_kg=0.5, route="sc",
        window_min=(30.0, 90.0))
    # mean of 60, 80, 90 over 6.0
    assert twin.read_endocrine(treated, vehicle, obs) == pytest.approx(
        (60.0 + 80.0 + 90.0) / 3.0 / 6.0)


def test_a_run_without_a_recorded_table_still_reads_the_final_state():
    """A cached run from before the trajectories existed must still score.

    The fallback is the reading that was replaced, so it is deliberately the
    old number, not an error: a stale cache entry should score as it used to
    rather than disappear from the scorecard.
    """
    import types
    from rattus.data.literature import InVivoObs

    treated = types.SimpleNamespace(timeseries={}, systemic={"core_temperature_c": 36.3})
    vehicle = types.SimpleNamespace(timeseries={}, systemic={"core_temperature_c": 37.5})
    obs = InVivoObs(
        compound="probe", endpoint="physiology.core_temperature", value=-1.0,
        units="C", basis="delta_absolute", dose_mg_kg=1.0, route="ip",
        window_min=(0.0, 120.0))
    assert twin.read_physiology(treated, vehicle, obs) == pytest.approx(-1.2)


def test_locomotion_is_scored_over_the_interval_the_row_was_scored_over():
    """The run outlasts the open-field session, and the surplus is the drug's tail.

    The reader used to take each animal's whole-run total.  The extra twenty
    minutes are not a constant that cancels in the ratio: they are the part of
    the run where a stimulant's effect has decayed and the vehicle animal is
    still walking, so every transient effect was pulled towards unity.  Here
    the treated animal covers 3000 cm in the scored hour against the vehicle's
    1000, a threefold effect, and then both walk the same 1000 cm in the
    twenty minutes after it: the run totals are 4000 and 2000, which is
    twofold.
    """
    import types
    from rattus.data.literature import InVivoObs

    minutes = [0, 30, 60, 80]

    def run(dist, total):
        return types.SimpleNamespace(
            timeseries={"body_time_h": [m / 60.0 for m in minutes],
                        "body_distance_cm": list(dist)},
            behaviour={"distance_travelled_cm": total})

    treated = run([0, 1500, 3000, 4000], 4000.0)
    vehicle = run([0, 500, 1000, 2000], 2000.0)
    obs = InVivoObs(
        compound="probe", endpoint="locomotion.distance", value=3.0,
        units="fold", basis="fraction_of_vehicle", dose_mg_kg=2.0, route="ip",
        window_min=(0.0, 60.0))
    assert twin.read_locomotion(treated, vehicle, obs) == pytest.approx(3.0)

    # with no trajectory the run total is all there is, and is read as before
    bare = types.SimpleNamespace(timeseries={},
                                 behaviour={"distance_travelled_cm": 4000.0})
    bare_v = types.SimpleNamespace(timeseries={},
                                   behaviour={"distance_travelled_cm": 2000.0})
    assert twin.read_locomotion(bare, bare_v, obs) == pytest.approx(2.0)


def test_a_table_trajectory_ends_where_the_final_table_is_and_is_not_flat():
    """Two guards on `table_over_history`, both of which caught a real bug.

    The last recorded state is the final state, so the last point of every
    series has to equal the entry the engine reports from it; if it does not,
    the trajectory is describing a different organism from the one the rest of
    the result describes.

    And the series must actually move.  The first version of this helper left
    `ctx.fast` in place, which holds the last derivative pass's receptor
    occupancies and transmitter pools -- computed at the *end* of the run --
    so every engine handed those to every snapshot and QTc, which is
    algebraic in hERG occupancy, came back as a flat line at its final value
    while the state vector it describes was still moving.  For haloperidol
    1 mg/kg sc the hERG occupancy really runs 0 -> 0.55 -> 0.12 and QTc
    72 -> 102 -> 79 ms, so reading the end of the run understates the QT
    effect by more than fourfold.
    """
    from rattus.data.literature.structures import STRUCTURES
    from rattus.organism import CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat

    res = VirtualRat().run(
        CompoundSpec(name="haloperidol", smiles=STRUCTURES["haloperidol"],
                     doses=[DoseSpec(mg_per_kg=1.0, route="sc")]),
        ExperimentConfig(duration_hours=140 / 60.0, resolution="organ",
                         behaviour=False, calibrate_biomechanics=False,
                         wall_budget_s=900))
    ts = res.timeseries
    for prefix, table in (("sys", res.systemic), ("endo", res.endocrine)):
        assert f"{prefix}_time_h" in ts
        n = len(ts[f"{prefix}_time_h"])
        checked = 0
        for key, value in table.items():
            series = ts.get(f"{prefix}_{key}")
            if series is None:
                continue
            assert len(series) == n, key
            assert series[-1] == pytest.approx(float(value), rel=1e-3,
                                               abs=1e-3), key
            checked += 1
        assert checked >= 5, (prefix, checked)
    herg = [float(x) for x in ts["sys_hERG_occupancy"]]
    assert max(herg) > 2.0 * herg[-1], herg[-5:]
    qtc = [float(x) for x in ts["sys_QTc_ms"]]
    assert max(qtc) - min(qtc) > 10.0


def test_the_inert_compound_refusal_survives_compression():
    """The refusal has to reach the path a real scorecard actually takes.

    `_require_a_pharmacology` reads the run's interaction list and refuses a
    pharmacodynamic row when the affinity model declined every target.  The
    list was not among the fields `_compress_part` keeps, and every run that
    reaches a reader in a real scorecard has been through it -- a worker
    returns a compressed run and so does the cache.  So the refusal fired only
    in an uncompressed in-process run, and in every scorecard that mattered
    the rows were scored against the resulting stillness, which is the exact
    failure the refusal was written to stop.

    Valproate is still the case in point: it needs histone deacetylase and the
    GABA transaminase, neither of which exists in the panel, so the affinity
    model declines every target for it.
    """
    from rattus.data.literature import InVivoObs
    from rattus.data.literature.structures import STRUCTURES
    from rattus.organism import CompoundSpec, DoseSpec, ExperimentConfig, VirtualRat

    res = VirtualRat().run(
        CompoundSpec(name="valproate", smiles=STRUCTURES["valproate"],
                     doses=[DoseSpec(mg_per_kg=200.0, route="ip")]),
        ExperimentConfig(duration_hours=0.4, resolution="molecular",
                         behaviour=False, calibrate_biomechanics=False,
                         wall_budget_s=120))
    assert res.interactions == []
    shim = twin._Shim(twin._compress_part(res))
    assert hasattr(shim, "interactions") and shim.interactions == []

    pd_row = InVivoObs(
        compound="valproate", endpoint="locomotion.distance", value=0.7,
        units="fold", basis="fraction_of_vehicle", dose_mg_kg=200.0,
        route="ip", window_min=(0.0, 60.0))
    with pytest.raises(twin.OutOfScope):
        twin._require_a_pharmacology(pd_row, shim)

    # and a pharmacokinetic row is still scoreable, because a free fraction
    # follows from the structure whether or not it binds anything
    pk_row = InVivoObs(
        compound="valproate", endpoint="pk.fu_plasma", value=0.02,
        units="fraction", basis="absolute", dose_mg_kg=200.0, route="ip",
        window_min=(0.0, 240.0))
    twin._require_a_pharmacology(pk_row, shim)


def test_nothing_is_simulated_at_arena_resolution_for_an_inert_compound():
    """A row that cannot be scored must not commission the animal first.

    Valproate's pharmacodynamic rows are refused at scoring because the
    affinity model declines every target for it.  Before the planner knew
    that, those rows pulled its runs up to integrated resolution -- whole
    arena animals, minutes each, built only to be declared out of scope --
    and its locomotion, behaviour, motor and cognition rows are most of its
    corpus.  The planner now asks the molecular engine first, which costs no
    simulation at all.
    """
    from rattus.data.literature import CORPUS

    requests, scope = twin.plan(CORPUS, compounds=["valproate"])
    assert requests, "the pharmacokinetic rows still need runs"
    assert all(r.resolution == "molecular" for r in requests), requests
    # the rows are still reported, with their reason, rather than dropped
    assert len(scope) > len(requests)
    assert twin._inert_compounds(["valproate"]) == frozenset({"valproate"})
    assert twin._inert_compounds(["haloperidol"]) == frozenset()


def test_the_run_cache_is_written_atomically_and_checkpointed(tmp_path):
    """A whole-corpus pass is hours long; losing it to one interruption is not
    acceptable, and a half-written cache file is worse than none.

    `_write_cache` goes through a temporary file in the same directory and a
    rename, so a reader either sees the previous cache or the new one.  The
    checkpoint interval exists so that an interrupted pass keeps what it
    finished.
    """
    path = tmp_path / "nested" / "cache.json"
    twin._write_cache(path, "fp1", {"a": {"x": 1}})
    blob = twin._read_cache(path)
    assert blob["fingerprint"] == "fp1" and blob["runs"] == {"a": {"x": 1}}
    assert not list(path.parent.glob("*.partial"))

    twin._write_cache(path, "fp1", {"a": {"x": 1}, "b": {"x": 2}})
    assert len(twin._read_cache(path)["runs"]) == 2
    assert not list(path.parent.glob("*.partial"))
    assert twin._CACHE_CHECKPOINT_EVERY >= 1


def test_the_cache_is_compressed_but_a_plain_text_one_is_still_read(tmp_path):
    """Rename-based atomicity means both copies exist at once, so the cache
    needs its own size free on disk to check in -- which is exactly what a
    long pass has just spent.  Compressing the payload takes that requirement
    down with it, and the format is detected on read rather than from the file
    name, so a cache written by an earlier version is still reused instead of
    being thrown away.
    """
    import json

    path = tmp_path / "cache.json"
    runs = {f"run{i}": {"exposure": {"plasma_cmax_uM": 0.123456}}
            for i in range(200)}
    twin._write_cache(path, "fp1", runs)
    assert path.read_bytes()[:2] == b"\x1f\x8b", "the cache is not compressed"
    plain = len(json.dumps({"fingerprint": "fp1", "runs": runs}, indent=0))
    assert path.stat().st_size < plain / 2
    assert twin._read_cache(path)["runs"] == runs

    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"fingerprint": "fp1", "runs": runs}, indent=0))
    assert twin._read_cache(legacy)["runs"] == runs


def test_a_failed_checkpoint_does_not_destroy_the_pass_it_protects(tmp_path,
                                                                   monkeypatch):
    """The defect that cost a whole-corpus pass at simulation 420 of 442.

    `note()` wrote the cache every twentieth run with no exception handling,
    so when the disk filled, the OSError from the write propagated out of the
    worker callback and aborted the pass -- inside the call whose entire
    purpose was to save it.  A checkpoint failure must be reported and
    survived: the previous checkpoint is still on disk and still valid.
    """
    import pytest

    path = tmp_path / "cache.json"
    twin._write_cache(path, "fp1", {"a": {"x": 1}})
    before = path.read_bytes()

    def full_disk(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(twin.Path, "write_bytes", full_disk)
    with pytest.raises(OSError):
        twin._write_cache(path, "fp1", {"a": {"x": 1}, "b": {"x": 2}})
    # the good checkpoint is untouched, which is what makes surviving the
    # failure the right behaviour rather than a way of hiding it
    assert path.read_bytes() == before

    monkeypatch.undo()
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_bytes(b"\x1f\x8b not actually a gzip stream")
    with pytest.raises((OSError, ValueError)):
        twin._read_cache(corrupt)


def test_an_ethogram_row_is_scored_over_its_own_interval():
    """Behaviour windows here are often five minutes and the run is eighty.

    A whole-run fraction or count answers a different question from the one
    the row asked.  Both animals are diluted and the dilution is towards no
    effect, so it does not cancel in a ratio either.  The bout sequence
    answers any interval exactly: the time in a state is the overlap of the
    interval with that state's bouts, and the entries are the transitions into
    it that fall inside it.
    """
    import types
    from rattus.data.literature import InVivoObs

    # rest 0-600, groom 600-900, rest 900-1200, groom 1200-1500, rest to 4800
    run = types.SimpleNamespace(
        timeseries={"bout_time_s": [0.0, 600.0, 900.0, 1200.0, 1500.0],
                    "bout_state": ["rest", "groom", "rest", "groom", "rest"],
                    "bout_end_s": 4800.0},
        ethogram=[{"state": "groom", "time_s": 600.0, "fraction": 0.125,
                   "entries": 2}])
    vehicle = types.SimpleNamespace(
        timeseries={"bout_time_s": [0.0], "bout_state": ["rest"],
                    "bout_end_s": 4800.0},
        ethogram=[{"state": "groom", "time_s": 0.0, "fraction": 0.0,
                   "entries": 0}])

    def obs(lo, hi, **kw):
        return InVivoObs(
            compound="probe", endpoint="behaviour.grooming", value=3.0,
            units="fold", basis="fraction_of_vehicle", dose_mg_kg=1.0,
            route="ip", window_min=(lo, hi), **kw)

    # 10-25 min is 600-1500 s, which holds both grooming bouts: 600 s of
    # grooming in a 900 s interval
    assert twin._ethogram(run, "groom", obs(10.0, 25.0)) == pytest.approx(2 / 3)
    # 0-10 min: none at all, where the whole-run fraction is 0.125
    assert twin._ethogram(run, "groom", obs(0.0, 10.0)) == pytest.approx(0.0)
    # entries inside the interval, not over the run
    assert twin._ethogram_entries(run, "groom", obs(0.0, 11.0)) == 1.0
    assert twin._ethogram_entries(run, "groom", obs(0.0, 30.0)) == 2.0
    assert twin._ethogram_entries(run, "groom", obs(0.0, 5.0)) == 0.0
    # whole-run figures are the fallback when there is no bout sequence
    bare = types.SimpleNamespace(timeseries={}, ethogram=run.ethogram)
    assert twin._ethogram(bare, "groom", obs(10.0, 25.0)) == pytest.approx(0.125)
    assert twin._ethogram_entries(bare, "groom", obs(10.0, 25.0)) == 2.0
    # a window the run does not reach is refused rather than answered
    with pytest.raises(twin.OutOfScope):
        twin._ethogram(run, "groom", obs(120.0, 180.0))
    # and the reader itself uses it
    assert twin.read_behaviour(run, vehicle, obs(10.0, 25.0)) > 1000.0


def test_a_measured_volume_row_is_compared_on_its_own_basis():
    """`pk.vss` is the corpus's first constraint on how much drug is in the
    animal, and the reader has to respect what the publication measured.

    A volume reported on a blood basis and one reported on a plasma basis
    differ by the blood:plasma ratio.  That factor is small next to the error
    these rows were added to settle, but converting the MODEL rather than the
    measurement is what keeps the published number in the corpus as it was
    published -- and the alternative, silently comparing the two bases, is the
    same class of mistake as comparing a total concentration with an unbound
    one.
    """
    import types

    from rattus.data.literature import CORPUS

    rows = [o for o in CORPUS if o.endpoint == "pk.vss"]
    assert rows, "the volume rows are gone"
    assert all(o.citation for o in rows), "a volume row without its source"
    assert any("blood_basis" in o.conditions for o in rows)

    kp = {t: 2.0 for t in ("liver", "gut", "brain", "heart", "kidney",
                           "muscle", "fat", "rest")}
    run = types.SimpleNamespace(
        exposure={}, disposition={"Kp_tissue": kp, "blood_plasma_ratio": 1.25})
    plasma = twin.read_pk(run, None, types.SimpleNamespace(
        measure="vss", conditions=()))
    blood = twin.read_pk(run, None, types.SimpleNamespace(
        measure="vss", conditions=("blood_basis",)))
    assert blood == pytest.approx(plasma / 1.25)
    # a partition coefficient of 2 everywhere means about twice body volume,
    # which is the arithmetic the reader is doing and nothing more
    assert 1.0 < plasma < 2.5

    with pytest.raises(twin.OutOfScope):
        twin.read_pk(types.SimpleNamespace(exposure={}, disposition={}),
                     None, types.SimpleNamespace(measure="vss", conditions=()))


def test_the_absorption_step_is_scored_against_a_measured_time_to_peak():
    """A Cmax constrains absorption only together with volume and clearance;
    a time to peak constrains it alone.

    The intraperitoneal absorption cap is a ninety-second half-life and it
    binds for most of this corpus, which is a claim about absorption that no
    row tested.  These rows test it, and the reader must return the simulated
    peak time in the units the rows are in -- minutes -- because an hours/
    minutes mix-up here is a sixtyfold error that would look like a gross
    absorption defect.
    """
    import types

    from rattus.data.literature import CORPUS

    rows = [o for o in CORPUS if o.endpoint == "pk.tmax_plasma"]
    assert rows, "the time-to-peak rows are gone"
    assert all(o.units == "min" for o in rows)
    assert all(o.citation for o in rows)
    # The plausible range depends on the route, and conflating them is how
    # this assertion first went wrong: it was written when every row here was
    # intraperitoneal and then an intravenous row was added.  After a bolus
    # the peak is at the end of the injection -- seconds -- and the row exists
    # to test DISTRIBUTION, not absorption.  After an injection into a depot
    # it is minutes to tens of minutes, and that is the absorption test.
    for o in rows:
        if o.route == "iv":
            assert 0.0 < o.value <= 2.0, (o.compound, o.value)
        else:
            assert 5.0 <= o.value <= 60.0, (o.compound, o.value)

    run = types.SimpleNamespace(exposure={"plasma_tmax_h": 0.25},
                                disposition={})
    assert twin.read_pk(run, None, types.SimpleNamespace(
        measure="tmax_plasma")) == pytest.approx(15.0)
    with pytest.raises(twin.OutOfScope):
        twin.read_pk(types.SimpleNamespace(exposure={}, disposition={}), None,
                     types.SimpleNamespace(measure="tmax_plasma"))


def test_a_cmax_row_with_a_primary_source_states_its_binding_basis():
    """The fifteen consensus Cmax rows are refused for not saying whether they
    are total or unbound concentrations, and three of them turned out to be
    five- to elevenfold wrong as well.

    Any replacement has to arrive with both things a scoreable absolute
    concentration needs: a stated basis and a citation.  Without the basis the
    row is unscoreable; without the citation there is no way to tell a
    measurement from the consensus entry it replaced, which is exactly how the
    wrong rows survived.
    """
    from rattus.core.provenance import Evidence
    from rattus.data.literature import CORPUS

    measured = [o for o in CORPUS if o.endpoint == "pk.cmax_plasma"
                and o.evidence is Evidence.MEASURED]
    assert len(measured) >= 3, "the measured Cmax rows are gone"
    for o in measured:
        assert o.binding_basis in ("total", "unbound"), o.compound
        assert o.citation, o.compound
    names = {o.compound for o in measured}
    assert {"amphetamine", "morphine", "clozapine"} <= names
    amp = next(o for o in measured if o.compound == "amphetamine")
    assert amp.value == pytest.approx(0.906, rel=1e-3)
