"""Command-line entry point.

    python -m rattus describe
    python -m rattus compound "CC(N)Cc1ccccc1" --name amphetamine
    python -m rattus run --name haloperidol --smiles "..." --dose 0.5 --hours 2
    python -m rattus ensemble --name haloperidol --smiles "..." --dose 0.5 -n 24
    python -m rattus validate
    python -m rattus coupling
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .engines.environment import Arena
from .engines.molecular import MolecularEngine
from .organism import (
    CompoundSpec,
    DoseSpec,
    ExperimentConfig,
    Individual,
    VEHICLE,
    VirtualRat,
    contrast,
)
from .report import render, render_validation, to_json
from .uncertainty import UncertaintyEngine
from .validation import (
    ValidationEngine,
    compoundwise_cv,
    default_reference_cases,
    load_reference_csv,
)


def _individual(a) -> Individual:
    return Individual(
        individual_id=a.individual_id, sex=a.sex, age_days=a.age_days,
        body_weight_kg=a.body_weight, seed=a.seed,
        genotype=json.loads(a.genotype) if a.genotype else {},
    )


def _config(a) -> ExperimentConfig:
    return ExperimentConfig(
        duration_hours=a.hours, resolution=a.resolution,
        neural_mode=a.neural_mode, record_hz=a.record_hz,
        max_macro_dt=a.macro_dt, plasticity=not a.no_plasticity,
        genome_feedback=not a.no_genome_feedback,
        arena=Arena(width_cm=a.arena, height_cm=a.arena),
        behaviour=not a.no_behaviour,
    )


def _spec(a) -> CompoundSpec:
    if not a.smiles:
        return VEHICLE
    doses = [DoseSpec(mg_per_kg=d, route=a.route, at_hours=t)
             for d, t in zip(a.dose, a.at or [0.0] * len(a.dose))]
    return CompoundSpec(
        name=a.name or "test_compound", smiles=a.smiles, doses=doses,
        measured_fu_plasma=a.fu, measured_clint_ml_min=a.clint,
        measured_kp_uu_brain=a.kpuu,
        measured_pki=json.loads(a.pki) if a.pki else {},
        measured_tau=json.loads(a.tau) if a.tau else {},
    )


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--name", default=None)
    p.add_argument("--smiles", default=None)
    p.add_argument("--dose", type=float, nargs="*", default=[],
                   help="mg/kg; repeat for multiple administrations")
    p.add_argument("--at", type=float, nargs="*", default=None,
                   help="hours after start for each dose")
    p.add_argument("--route", default="ip",
                   choices=["iv", "ip", "po", "sc", "icv"])
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--resolution", default="integrated",
                   choices=["molecular", "cellular", "organ", "integrated"])
    p.add_argument("--neural-mode", dest="neural_mode", default="quasistatic",
                   choices=["quasistatic", "dynamic"])
    p.add_argument("--record-hz", dest="record_hz", type=float, default=0.05)
    p.add_argument("--macro-dt", dest="macro_dt", type=float, default=5.0)
    p.add_argument("--arena", type=float, default=100.0, help="arena side in cm")
    p.add_argument("--no-plasticity", action="store_true")
    p.add_argument("--no-genome-feedback", action="store_true")
    p.add_argument("--no-behaviour", action="store_true")
    p.add_argument("--individual-id", dest="individual_id",
                   default="RATTUS-RN-0001")
    p.add_argument("--sex", default="male", choices=["male", "female"])
    p.add_argument("--age-days", dest="age_days", type=int, default=70)
    p.add_argument("--body-weight", dest="body_weight", type=float, default=0.25)
    p.add_argument("--genotype", default=None, help='JSON, e.g. \'{"Drd2":0.5}\'')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fu", type=float, default=None,
                   help="measured fraction unbound in plasma")
    p.add_argument("--clint", type=float, default=None,
                   help="measured hepatic CLint, mL/min for the whole liver")
    p.add_argument("--kpuu", type=float, default=None,
                   help="measured unbound brain-to-plasma ratio")
    p.add_argument("--pki", default=None,
                   help='measured affinities as JSON, e.g. \'{"D2":8.9}\'')
    p.add_argument("--tau", default=None,
                   help='measured efficacies as JSON, e.g. \'{"D2":0.0}\'')
    p.add_argument("--affinity-csv", dest="affinity_csv", default=None,
                   help="curated affinity data that overrides the built-in prior")
    p.add_argument("--json", dest="as_json", action="store_true")
    p.add_argument("--full", action="store_true", help="unabridged tables")
    p.add_argument("--out", default=None, help="write the report to a file")


def cmd_describe(a) -> int:
    rat = VirtualRat(_individual(a), affinity_csv=a.affinity_csv)
    orc, h = rat.build(VEHICLE, _config(a))
    print("RATTUS organism")
    print("=" * 15)
    print(orc.describe())
    print()
    print("molecular model diagnostics")
    print(json.dumps(rat.molecular.model_report(), indent=1))
    audit = orc.audit()
    by = {}
    for r in audit:
        by.setdefault(r["evidence"], []).append(f"{r['model']}:{r['name']}")
    print()
    print(f"parameters: {len(audit)}")
    for k in sorted(by):
        print(f"  {k:<11} {len(by[k]):>4}")
    # the exposure scale sets the concentration of everything downstream, so
    # where it came from is stated plainly rather than left in the audit rows
    from .engines.pharmacokinetics import DISPOSITION_SOURCE
    print()
    print("disposition relationships")
    for k in ("origin", "fitted_against", "loo_error"):
        if DISPOSITION_SOURCE.get(k):
            print(f"  {k:<15} {DISPOSITION_SOURCE[k]}")
    if a.full:
        print()
        for r in audit:
            print(f"  {r['model']:<16} {r['name']:<28} {r['value']:>12.6g} "
                  f"{r['units']:<16} {r['evidence']:<10} {r['source']}")
    return 0


def cmd_compound(a) -> int:
    eng = MolecularEngine()
    cmp = eng.register(a.name or "compound", a.smiles_pos)
    prof = eng.profile(cmp)
    payload = {
        "compound": cmp.summary(),
        "interactions": [i.as_dict() for i in prof],
        "applicability_domain": eng.domain_report,
        "model": eng.model_report(),
    }
    if a.as_json:
        print(json.dumps(payload, indent=2))
        return 0
    print(json.dumps(payload["compound"], indent=1))
    print("\npredicted interactions")
    for i in prof:
        d = i.as_dict()
        print(f"  {d['target']:<7} pKi {d['pKi']:>5} +/- {d['pKi_sd']:<5} "
              f"KD {d['KD_nM']:>10} nM  tau {d['tau']:>7}  "
              f"{d['mechanism']:<32} sim {d['nearest_training_similarity']:<5} "
              f"{d['confidence']}")
        for n in i.notes:
            print(f"          - {n}")
    na = [d for d in eng.domain_report if d["status"] == "not_assessable"]
    if na:
        print("\nnot assessable (outside the model's chemical domain):")
        for d in na:
            print(f"  {d['target']:<7} nearest similarity "
                  f"{d['nearest_training_similarity']}")
    return 0


def cmd_run(a) -> int:
    rat = VirtualRat(_individual(a), affinity_csv=a.affinity_csv)
    cfg = _config(a)
    spec = _spec(a)
    veh = rat.run(VEHICLE, cfg)
    res = rat.run(spec, cfg) if spec is not VEHICLE else veh
    ct = contrast(res, veh) if spec is not VEHICLE else None
    text = (to_json(res, contrast_obj=ct, timeseries=a.full) if a.as_json
            else render(res, contrast_obj=ct, full=a.full))
    if a.out:
        Path(a.out).write_text(text)
        print(f"written to {a.out}")
    else:
        print(text)
    return 0


def cmd_ensemble(a) -> int:
    rat = VirtualRat(_individual(a), affinity_csv=a.affinity_csv)
    ue = UncertaintyEngine(rat, affinity_csv=a.affinity_csv)
    cfg = _config(a)
    spec = _spec(a)
    ens = ue.ensemble(spec, cfg, n=a.n, workers=a.workers, progress=True,
                      parameter_uncertainty=not a.no_parameter_uncertainty,
                      structural_prediction=not a.no_structural_uncertainty,
                      biological_variability=not a.no_biological_variability)
    if a.as_json:
        print(json.dumps({
            "compound": ens.compound, "n": ens.n, "n_failed": ens.n_failed,
            "endpoints": ens.endpoints, "deltas": ens.deltas,
            "sensitivity": ens.sensitivity, "calibration": ens.calibration,
            "next_experiments": {
                ep: ue.next_experiments(ens, ep) for ep in ens.sensitivity},
        }, indent=2))
        return 0
    print(f"ensemble: {ens.compound}, n={ens.n} "
          f"({ens.n_failed} failed)")
    print("sources: " + ", ".join(k for k, v in ens.sources.items() if v))
    print()
    for row in ens.summary_table():
        print(f"  {row['endpoint']:<44} median {row['median']:>12.5g}  "
              f"95% [{row['lo95']:>11.5g}, {row['hi95']:>11.5g}]"
              + (f"  delta {row['delta_vs_vehicle_median']:>11.5g}"
                 f"  consistency {row['direction_consistency']}"
                 if "delta_vs_vehicle_median" in row else ""))
    for issue in ens.calibration.get("issues", []):
        print(f"  ! {issue}")
    key = a.endpoint or "behaviour.distance_travelled_cm"
    if key in ens.sensitivity:
        print(f"\nwhat the interval on {key} is made of")
        for s in ens.sensitivity[key]:
            print(f"  {s['parameter']:<44} rank correlation "
                  f"{s['rank_correlation']:+.3f}")
        print(f"\nmeasurements that would tighten it most")
        for s in ue.next_experiments(ens, key):
            flag = "non-animal" if s["animal_free"] else "needs care"
            print(f"  [{flag:<10}] {s['parameter']:<40} {s['how_to_measure']}")
    return 0


def cmd_validate(a) -> int:
    rat = VirtualRat(_individual(a), affinity_csv=a.affinity_csv)
    ve = ValidationEngine(rat)
    cases = load_reference_csv(a.cases) if a.cases else default_reference_cases()
    mol = None if a.skip_molecular else compoundwise_cv(rat.molecular)
    cfg = _config(a)
    if a.locked and Path(a.locked).exists():
        from .validation import LockedPredictions
        locked = LockedPredictions.read(a.locked)
        print(f"scoring locked predictions from {a.locked} "
              f"(sha256 {locked.sha256[:16]}, verified)")
    else:
        locked = ve.predict(cases, cfg, progress=True)
        if a.locked:
            h = locked.write(a.locked)
            print(f"predictions locked to {a.locked} (sha256 {h[:16]})")
    scoring = ve.score(locked, cases)
    register = ve.replacement_register(scoring, mol)
    text = (json.dumps({"molecular": mol, "scoring": scoring,
                        "replacement_register": register}, indent=2)
            if a.as_json else render_validation(scoring, mol, register))
    if a.out:
        Path(a.out).write_text(text)
        print(f"written to {a.out}")
    else:
        print(text)
    return 0


def cmd_coupling(a) -> int:
    rat = VirtualRat(_individual(a), affinity_csv=a.affinity_csv)
    orc, h = rat.build(_spec(a), _config(a))
    rep = orc.coupling_report()
    if a.as_json:
        print(json.dumps(rep, indent=2))
        return 0
    print(f"state variables: {rep['state_variables']}")
    print(f"Jacobian density: {rep['jacobian_density']}")
    print("\ncross-scale couplings actually present in the derivative")
    for e in rep["cross_block_couplings"]:
        print(f"  {e['from']:<24} -> {e['to']:<24} {e['links']:>5} links")
    return 0


def cmd_gait(a) -> int:
    rat = VirtualRat(_individual(a), affinity_csv=a.affinity_csv)
    cfg = _config(a)
    spec = _spec(a)
    res = rat.run(spec, cfg)
    bio = rat._last["handles"]["biomechanics"]
    print(json.dumps(bio.gait_report(rat._last["orchestrator"].ctx,
                                     duration=a.gait_seconds), indent=1))
    print("\nlimb-model calibration")
    print(json.dumps(bio._calib, indent=1))
    return 0


def cmd_corpus(a) -> int:
    """What the in vivo corpus contains, and what the model can address of it."""
    from .data.literature import CORPUS
    from .data.literature.structures import STRUCTURES, UNSTRUCTURED
    from .ingest import merged_corpus
    from .twin import DOMAIN_RESOLUTION, plan

    corpus = CORPUS
    if a.ingest:
        corpus, reports = merged_corpus(*a.ingest)
        for rep in reports:
            print(rep.render())
            print()
    print(corpus.describe())
    print()
    cov = corpus.coverage()
    print("by domain")
    for dom, n in cov["by_domain"].items():
        print(f"  {dom:14s} {n:5d} observations   "
              f"scored at {DOMAIN_RESOLUTION.get(dom, 'integrated')} resolution")
    print()
    requests, in_scope = plan(corpus)
    print(f"{len(requests)} simulations would cover {len(in_scope)} observations")
    missing = [c for c in corpus.compounds()
               if c not in STRUCTURES and c not in UNSTRUCTURED]
    if missing:
        print(f"compounds with no structure: {', '.join(missing)}")
    if a.compound:
        print()
        print(f"--- {a.compound} ---")
        for r in corpus.for_compound(a.compound):
            w = f"{r.window_min[0]:g}-{r.window_min[1]:g} min"
            print(f"  {r.endpoint:36s} {r.dose_mg_kg:8g} mg/kg {r.route:4s} "
                  f"{r.value:10g} {r.units:12s} {r.basis:20s} {w:14s} "
                  f"{r.region}")
    return 0


def cmd_twin(a) -> int:
    """Score the organism against the in vivo corpus."""
    from .data.literature import CORPUS
    from .ingest import merged_corpus
    from .twin import render_scorecard, run_scorecard

    corpus = CORPUS
    if a.ingest:
        corpus, _ = merged_corpus(*a.ingest)
    card = run_scorecard(
        corpus,
        domains=a.domains.split(",") if a.domains else None,
        compounds=a.compounds.split(",") if a.compounds else None,
        limit=a.limit,
        workers=a.workers,
        wall_budget_s=a.run_budget,
        cache=a.cache,
        progress=(lambda m: print(m, flush=True)) if a.verbose else None,
    )
    print(render_scorecard(card, worst=a.worst))
    if a.json:
        Path(a.json).write_text(json.dumps(card.as_dict(), indent=1))
        print(f"\nwritten to {a.json}")
    return 0


def cmd_calibrate(a) -> int:
    """Fit the disposition relationships to measured rat pharmacokinetics."""
    from .calibrate import calibrate
    from .data.literature import CORPUS
    from .ingest import merged_corpus

    corpus = CORPUS
    if a.ingest:
        corpus, _ = merged_corpus(*a.ingest)
    cal = calibrate(corpus, write_to=None if a.dry_run else a.out)
    print(cal.render())
    if a.dry_run:
        print("\ndry run: nothing written")
    else:
        print(f"\nwritten to {a.out}; it is loaded on import from now on")
    return 0


def cmd_ingest(a) -> int:
    """Convert primary literature files into model-usable rows."""
    from .ingest import (
        aggregate_affinities,
        ingest_affinities,
        ingest_invivo,
        ingest_summary,
        write_affinity_csv,
        write_affinity_template,
        write_corpus_template,
    )

    if a.template:
        p1 = write_corpus_template(Path(a.template) / "invivo_template.csv")
        p2 = write_affinity_template(Path(a.template) / "affinity_template.csv")
        print(f"wrote {p1}\nwrote {p2}")
        return 0

    aff_report = None
    if a.affinities:
        tmap = json.loads(Path(a.target_map).read_text()) if a.target_map else None
        rows, aff_report = ingest_affinities(
            a.affinities, target_map=tmap, keep_non_rat=a.keep_non_rat)
        pairs = aggregate_affinities(rows, aff_report)
        out = write_affinity_csv(pairs, a.out)
        print(f"wrote {len(pairs)} compound-target pairs to {out}")
        print("point the molecular engine at it with --affinity-csv")
        print()

    in_reports = []
    for path in a.invivo or []:
        corpus, rep = ingest_invivo(path)
        in_reports.append(rep)
        print(f"{path}: {len(corpus)} observations, "
              f"{len(corpus.compounds())} compounds")
    print(ingest_summary(aff_report, in_reports))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="rattus",
        description="A mechanistic multiscale computational rat. Outputs are "
                    "simulations, not experimental data.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("describe", help="architecture, state layout, parameter audit")
    _add_common(p)
    p.set_defaults(fn=cmd_describe)

    p = sub.add_parser("compound", help="molecular characterisation only")
    p.add_argument("smiles_pos", metavar="SMILES")
    _add_common(p)
    p.set_defaults(fn=cmd_compound)

    p = sub.add_parser("run", help="run one experiment against vehicle")
    _add_common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("ensemble", help="population run with intervals")
    _add_common(p)
    p.add_argument("-n", type=int, default=24)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--endpoint", default=None)
    p.add_argument("--no-parameter-uncertainty", action="store_true")
    p.add_argument("--no-structural-uncertainty", action="store_true")
    p.add_argument("--no-biological-variability", action="store_true")
    p.set_defaults(fn=cmd_ensemble)

    p = sub.add_parser("validate", help="cross-validation and blinded scoring")
    _add_common(p)
    p.add_argument("--cases", default=None, help="reference case CSV")
    p.add_argument("--locked", default=None,
                   help="path to write or read a locked prediction set")
    p.add_argument("--skip-molecular", action="store_true")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("coupling", help="cross-scale coupling structure")
    _add_common(p)
    p.set_defaults(fn=cmd_coupling)

    p = sub.add_parser("gait", help="full-resolution limb simulation")
    _add_common(p)
    p.add_argument("--gait-seconds", dest="gait_seconds", type=float, default=2.0)
    p.set_defaults(fn=cmd_gait)

    p = sub.add_parser("corpus", help="what the in vivo rat corpus contains")
    p.add_argument("--compound", default=None,
                   help="list every observation for one compound")
    p.add_argument("--ingest", action="append", default=None,
                   help="layer an ingested in vivo CSV over the shipped corpus")
    p.set_defaults(fn=cmd_corpus)

    p = sub.add_parser("twin", help="score the organism against the corpus")
    p.add_argument("--domains", default=None,
                   help="comma-separated: locomotion,dialysis,pk,occupancy,"
                        "physiology,endocrine,behaviour,motor,cognition")
    p.add_argument("--compounds", default=None, help="comma-separated names")
    p.add_argument("--limit", type=int, default=None,
                   help="cap the number of simulations")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--run-budget", dest="run_budget", type=float, default=300.0,
                   help="wall-clock ceiling per simulation, seconds")
    p.add_argument("--cache", default="runs/twin_cache.json",
                   help="reuse simulations across scorecard runs")
    p.add_argument("--worst", type=int, default=12)
    p.add_argument("--json", default=None, help="write the full scorecard")
    p.add_argument("--ingest", action="append", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_twin)

    p = sub.add_parser("calibrate",
                       help="fit disposition to measured rat pharmacokinetics")
    p.add_argument("--out", default="rattus/data/disposition_fit.json")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ingest", action="append", default=None)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("ingest", help="convert primary literature into rows")
    p.add_argument("--affinities", default=None, help="binding dump CSV")
    p.add_argument("--invivo", action="append", default=None,
                   help="in vivo observation CSV (repeatable)")
    p.add_argument("--target-map", dest="target_map", default=None,
                   help="JSON mapping of the file's target names to panel keys")
    p.add_argument("--keep-non-rat", action="store_true",
                   help="keep rows whose species is not rat (they are "
                        "excluded by default and reported)")
    p.add_argument("--out", default="runs/ingested_affinities.csv")
    p.add_argument("--template", default=None,
                   help="write blank input templates into this directory")
    p.set_defaults(fn=cmd_ingest)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
