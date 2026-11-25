"""Rendering a simulation into a traceable prediction report.

The output is deliberately shaped so that the mechanism, the uncertainty and
the weakest link are not separable from the number.  A reader who takes the
predicted locomotion change out of this report takes the causal chain and the
limiting assumption with it.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from .organism import Contrast, SimulationResult
from .uncertainty import EnsembleResult


def _fmt(v: Any, width: int = 0) -> str:
    if isinstance(v, bool):
        s = "yes" if v else "no"
    elif isinstance(v, float):
        s = f"{v:.4g}"
    elif v is None:
        s = "-"
    elif isinstance(v, (list, tuple)):
        s = ", ".join(_fmt(x) for x in v)
    else:
        s = str(v)
    return s.rjust(width) if width else s


def _table(rows: Sequence[dict], columns: Sequence[str] | None = None,
           indent: str = "  ") -> str:
    if not rows:
        return indent + "(none)"
    cols = list(columns or rows[0].keys())
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    out = [indent + "  ".join(c.ljust(widths[c]) for c in cols)]
    out.append(indent + "  ".join("-" * widths[c] for c in cols))
    for r in rows:
        out.append(indent + "  ".join(_fmt(r.get(c)).ljust(widths[c]) for c in cols))
    return "\n".join(out)


def _kv(d: dict, indent: str = "  ") -> str:
    if not d:
        return indent + "(none)"
    w = max(len(k) for k in d)
    return "\n".join(f"{indent}{k.ljust(w)}  {_fmt(v)}" for k, v in d.items())


def _head(title: str, char: str = "=") -> str:
    return f"\n{title}\n{char * len(title)}"


def render(result: SimulationResult, *, contrast_obj: Contrast | None = None,
           ensemble: EnsembleResult | None = None,
           full: bool = False) -> str:
    L: list[str] = []
    A = L.append

    A("RATTUS prediction report")
    A("=" * 24)
    A("Simulated output of a mechanistic model. Not experimental data.")

    A(_head("1. Organism"))
    A(_kv(result.individual))

    A(_head("2. Intervention"))
    if result.compound is None:
        A("  vehicle; no compound administered")
    else:
        A(_kv(result.compound))
        A("")
        A("  Predicted molecular interaction profile:")
        A(_table(result.interactions,
                 ["target", "pKi", "pKi_sd", "KD_nM", "residence_time_s", "tau",
                  "mechanism", "nearest_training_similarity", "confidence"]))

    if result.disposition:
        A(_head("3. Disposition"))
        d = dict(result.disposition)
        kp = d.pop("Kp_tissue", None)
        prov = d.pop("provenance", {})
        A(_kv(d))
        if kp:
            A("  tissue:plasma partition coefficients")
            A(_kv(kp, indent="    "))
        A("  parameter origin")
        A(_kv(prov, indent="    "))

    if result.exposure:
        A(_head("4. Exposure"))
        A(_kv(result.exposure))

    if result.occupancy:
        A(_head("5. Receptor occupancy and transduction"))
        rows = result.occupancy if full else result.occupancy[:12]
        A(_table(rows, ["site", "transduction", "drug_occupancy",
                        "endogenous_occupancy", "available_receptors",
                        "response", "baseline_response", "delta_response"]))
        if not full and len(result.occupancy) > 12:
            A(f"  ... {len(result.occupancy) - 12} further populations")

    if result.cellular:
        A(_head("6. Cellular signalling"))
        rows = [r for r in result.cellular
                if full or abs(r["cAMP_fold_baseline"] - 1.0) > 0.005
                or abs(r["excitability_multiplier"] - 1.0) > 0.005]
        A(_table(rows or result.cellular[:4],
                 ["population", "site", "cAMP_uM", "cAMP_fold_baseline",
                  "PKA_activity", "pThr34_DARPP32", "excitability_multiplier"]))

    if result.transmitters:
        A(_head("7. Extracellular transmitters"))
        A(_table(result.transmitters))

    if result.neural:
        A(_head("8. Circuit activity"))
        rows = [r for r in result.neural
                if full or abs(r["fold_baseline"] - 1.0) > 0.005]
        A(_table(rows or result.neural, ["node", "site", "rate_hz",
                                         "baseline_hz", "fold_baseline"]))

    if result.genes:
        A(_head("9. Transcriptional response"))
        rows = [r for r in result.genes
                if full or abs(r["transcript_fold_baseline"] - 1.0) > 0.01]
        A(_table(rows[:14] or result.genes[:6]))

    if result.systemic:
        A(_head("10. Peripheral physiology"))
        A(_kv(result.systemic))

    if result.endocrine:
        A(_head("10a. Endocrine axes"))
        rows = {k: v for k, v in result.endocrine.items()
                if full or not k.endswith("_fold_basal")
                or abs(v - 1.0) > 0.02}
        A(_kv(rows))

    if result.immune:
        A(_head("10b. Immune and inflammatory mediators"))
        rows = {k: v for k, v in result.immune.items()
                if full or not k.endswith("_fold_basal")
                or abs(v - 1.0) > 0.02}
        A(_kv(rows))

    if result.gait:
        A(_head("11. Motor command and gait"))
        A(_kv(result.gait.get("command", {})))
        A(_kv({k: v for k, v in result.gait.items() if k != "command"}))

    if result.behaviour:
        A(_head("12. Behavioural endpoints"))
        A(_kv(result.behaviour))

    if result.ethogram:
        A(_head("12a. Time budget"))
        A(_table([r for r in result.ethogram if full or r["fraction"] > 0.0],
                 ["state", "time_s", "fraction", "entries"]))

    if result.environment or result.cognition:
        A(_head("13. Environment and cognition"))
        A(_kv({**result.environment, **result.cognition}))

    if contrast_obj is not None:
        A(_head("14. Change against vehicle in the same individual"))
        A(_table(contrast_obj.table()[:24],
                 ["group", "endpoint", "vehicle", "treated",
                  "absolute_change", "relative_change"]))

    if ensemble is not None:
        A(_head("15. Uncertainty"))
        A(f"  ensemble of {ensemble.n} individuals"
          + (f" ({ensemble.n_failed} failed)" if ensemble.n_failed else ""))
        A(f"  sources propagated: "
          + ", ".join(k for k, v in ensemble.sources.items() if v))
        A("")
        A(_table(ensemble.summary_table(),
                 ["endpoint", "median", "lo95", "hi95", "sd",
                  "delta_vs_vehicle_median", "direction_consistency"]))
        if ensemble.calibration.get("issues"):
            A("")
            A("  calibration warnings:")
            for i in ensemble.calibration["issues"]:
                A(f"    - {i}")

    A(_head("16. Causal chain"))
    for s in result.trace:
        q = ", ".join(f"{k}={_fmt(v)}" for k, v in s["quantities"].items())
        A(f"  {s['index']:>2}. [{s['engine']}] {s['statement']}")
        if q:
            A(f"        {q[:400]}")
        A(f"        evidence={s['evidence']}  confidence={s['confidence']}")

    A(_head("17. Confidence and limiting steps"))
    A(f"  overall confidence: {result.confidence}")
    A("  the prediction is limited by:")
    if result.limiting_steps:
        seen = set()
        for s in result.limiting_steps:
            key = s["step"]
            if key in seen:
                continue
            seen.add(key)
            A(f"    - {key} ({s['confidence']}): {s['reason']}")
    else:
        A("    (nothing flagged)")

    A(_head("18. Numerical and provenance audit"))
    A(_kv(result.run))
    A(_kv(result.audit_summary))
    if result.warnings:
        A("  warnings:")
        for w in result.warnings:
            A(f"    - {w}")

    A("")
    A("This report is a simulation. It is not evidence about a living animal, "
      "and no part of it is validated for regulatory use.")
    return "\n".join(L)


def render_validation(scoring: dict, molecular: dict | None = None,
                      register: list[dict] | None = None) -> str:
    L: list[str] = []
    A = L.append
    A("RATTUS validation report")
    A("=" * 24)
    if molecular:
        A(_head("Internal cross-validation of the affinity models"))
        A(_kv(molecular["overall"]))
        A("")
        A(_table([{"target": k, **v} for k, v in molecular["targets"].items()],
                 ["target", "n", "compoundwise_rmse_pKi", "rowwise_loo_rmse_pKi",
                  "leakage_gap_pKi", "r2", "mean_nearest_similarity"]))
        A("")
        A("  " + molecular["interpretation"])
    A(_head("Blinded prospective scoring"))
    A(_kv({k: v for k, v in scoring.items() if k not in ("cases", "caveat")}))
    A("")
    A(_table([r for r in scoring["cases"] if r.get("scored")],
             ["case_id", "expected", "predicted_direction", "relative_change",
              "correct", "confidence"]))
    unscored = [r for r in scoring["cases"] if not r.get("scored")]
    if unscored:
        A("")
        A("  not scored:")
        A(_table(unscored, ["case_id", "reason"], indent="    "))
    A("")
    A("  " + scoring["caveat"])
    if register:
        A(_head("Replacement register"))
        A(_table(register, ["application", "status", "evidence_in_hand"]))
        A("")
        A("  No row reaches a replaced status. Running a simulation is not "
          "evidence about an animal; only external prospective validation "
          "against the specific endpoint can move a row.")
    return "\n".join(L)


def to_json(result: SimulationResult, *, contrast_obj: Contrast | None = None,
            ensemble: EnsembleResult | None = None,
            timeseries: bool = False) -> str:
    payload: dict[str, Any] = {"result": result.as_dict()}
    if timeseries:
        payload["timeseries"] = result.timeseries
    if contrast_obj is not None:
        payload["contrast"] = contrast_obj.deltas
    if ensemble is not None:
        payload["ensemble"] = {
            "compound": ensemble.compound, "n": ensemble.n,
            "n_failed": ensemble.n_failed, "endpoints": ensemble.endpoints,
            "deltas": ensemble.deltas, "sensitivity": ensemble.sensitivity,
            "calibration": ensemble.calibration, "sources": ensemble.sources,
        }
    return json.dumps(payload, indent=2, sort_keys=True, default=str)
