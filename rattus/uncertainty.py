"""R14 - Uncertainty engine.

A single run of this model is one draw from a distribution, not an answer.
Every parameter carries a prior; the affinity model carries a predictive
variance that widens as the query moves away from known chemistry; the
behavioural process is stochastic.  The uncertainty engine turns that into
what should actually be reported: an interval, a statement of which parameters
the interval is made of, and a check on whether the ensemble is wide enough to
be believed.

Three separate sources are propagated and can be switched independently, which
matters because they call for different remedies:

* **parameter uncertainty** - a measurement would narrow it,
* **structural prediction uncertainty** - affinity and efficacy drawn from the
  molecular model's posterior; a binding assay would narrow it,
* **biological variability** - different individuals; more animals would
  narrow it, but it never goes away.

Sensitivity is computed by rank correlation between each sampled parameter and
each endpoint across the ensemble, which identifies the measurements that
would do the most to tighten a prediction.  That list is the input to active
learning: the next experiment worth running is the one at the top of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

import numpy as np

from .core.parallel import default_workers, run_tasks
from .organism import (
    CompoundSpec,
    Contrast,
    ExperimentConfig,
    Individual,
    SimulationResult,
    VEHICLE,
    VirtualRat,
    contrast,
)

#: endpoints reported by default, with the group they live in
DEFAULT_ENDPOINTS = (
    ("behaviour", "distance_travelled_cm"),
    ("behaviour", "time_mobile_fraction"),
    ("behaviour", "catalepsy_index"),
    ("behaviour", "stereotypy_time_fraction"),
    ("behaviour", "rearing_rate_per_min"),
    ("behaviour", "grooming_time_s"),
    ("systemic", "heart_rate_bpm"),
    ("systemic", "mean_arterial_pressure_mmHg"),
    ("systemic", "core_temperature_c"),
    ("systemic", "QTc_ms"),
    ("exposure", "plasma_cmax_uM"),
    ("exposure", "brain_unbound_uM_final"),
)


@dataclass
class EnsembleResult:
    compound: str
    n: int
    n_failed: int
    endpoints: dict[str, dict[str, float]]
    deltas: dict[str, dict[str, float]] = field(default_factory=dict)
    sensitivity: dict[str, list[dict]] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    members: list[dict] = field(default_factory=list)
    sources: dict[str, bool] = field(default_factory=dict)

    def summary_table(self) -> list[dict]:
        rows = []
        for k, v in self.endpoints.items():
            row = {"endpoint": k, **v}
            if k in self.deltas:
                row["delta_vs_vehicle_median"] = self.deltas[k]["median"]
                row["delta_ci95"] = [self.deltas[k]["lo95"], self.deltas[k]["hi95"]]
                row["direction_consistency"] = self.deltas[k]["direction_consistency"]
            rows.append(row)
        return rows


def _quantiles(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": float("nan"), "mean": float("nan"), "sd": float("nan"),
                "lo95": float("nan"), "hi95": float("nan"), "n": 0}
    return {
        "median": round(float(np.median(x)), 5),
        "mean": round(float(np.mean(x)), 5),
        "sd": round(float(np.std(x, ddof=1)) if x.size > 1 else 0.0, 5),
        "lo95": round(float(np.percentile(x, 2.5)), 5),
        "hi95": round(float(np.percentile(x, 97.5)), 5),
        "n": int(x.size),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return 0.0
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def _run_member(args) -> dict:
    (spec, veh_spec, config, individual, seed, sources, affinity_csv) = args
    ind = replace(individual, seed=seed,
                  individual_id=f"{individual.individual_id}-r{seed:04d}")
    if sources["biological_variability"]:
        rng = np.random.default_rng(seed * 7919 + 13)
        # inter-individual differences in body weight and age, within strain
        ind = replace(
            ind,
            body_weight_kg=float(np.clip(
                individual.body_weight_kg * rng.lognormal(0.0, 0.10), 0.12, 0.6)),
            age_days=int(np.clip(individual.age_days + rng.normal(0, 6), 35, 400)),
        )
    cfg = replace(config, perturb_parameters=sources["parameter_uncertainty"],
                  sample_affinity=sources["structural_prediction"])
    rat = VirtualRat(individual=ind, affinity_csv=affinity_csv)
    try:
        treated = rat.run(spec, cfg)
        vehicle = rat.run(veh_spec, cfg) if veh_spec is not None else None
    except Exception as exc:  # a failed member is reported, never silently dropped
        return {"seed": seed, "failed": True, "error": f"{type(exc).__name__}: {exc}"}
    out = {"seed": seed, "failed": False,
           "treated": treated, "vehicle": vehicle,
           "theta": rat._last["orchestrator"].ctx.theta,
           "interactions": treated.interactions}
    return out


class UncertaintyEngine:
    def __init__(self, rat: VirtualRat | None = None, *,
                 affinity_csv: str | None = None):
        self.rat = rat or VirtualRat()
        self.affinity_csv = affinity_csv

    def ensemble(
        self,
        spec: CompoundSpec,
        config: ExperimentConfig | None = None,
        *,
        n: int = 24,
        against_vehicle: bool = True,
        endpoints: Sequence[tuple[str, str]] = DEFAULT_ENDPOINTS,
        parameter_uncertainty: bool = True,
        structural_prediction: bool = True,
        biological_variability: bool = True,
        workers: int | None = None,
        progress: bool = False,
    ) -> EnsembleResult:
        config = config or ExperimentConfig()
        sources = {
            "parameter_uncertainty": parameter_uncertainty,
            "structural_prediction": structural_prediction,
            "biological_variability": biological_variability,
        }
        jobs = [
            (spec, VEHICLE if against_vehicle else None, config,
             self.rat.individual, self.rat.individual.seed + 1 + i, sources,
             self.affinity_csv)
            for i in range(n)
        ]
        # One process per member, through the runner in ``core.parallel``.
        # An ensemble is the longest-running thing in the package -- dozens of
        # full organisms in sequence -- and each member allocates on the order
        # of a gigabyte in transient arrays that CPython keeps rather than
        # returns to the operating system.  Run in one process, resident
        # memory ratchets up across members until the run is killed, which
        # reads as an ensemble that cannot complete.  The runner also reports
        # a member whose worker died instead of waiting on it: a failed member
        # is already a first-class thing here, and it should stay that way
        # when the cause is the operating system rather than the model.
        done = [0]

        def note(_key: str, _value: Any, _err: str | None) -> None:
            done[0] += 1
            if progress:
                print(f"  ensemble {done[0]}/{n}", flush=True)

        got, bad = run_tasks(
            _run_member,
            [(str(i), j) for i, j in enumerate(jobs)],
            workers=default_workers(workers),
            task_timeout_s=(config.wall_budget_s or 900.0) * 2.0 + 120.0,
            on_done=note,
        )
        results: list[dict] = [got[k] for k in sorted(got, key=int)]
        for key in sorted(bad, key=int):
            results.append({"seed": jobs[int(key)][4], "failed": True,
                            "error": bad[key]})

        ok = [r for r in results if not r["failed"]]
        failed = [r for r in results if r["failed"]]
        if not ok:
            raise RuntimeError(
                "every ensemble member failed; first error: "
                + (failed[0]["error"] if failed else "unknown"))

        values: dict[str, np.ndarray] = {}
        dvalues: dict[str, np.ndarray] = {}
        for group, name in endpoints:
            key = f"{group}.{name}"
            vt, vd = [], []
            for r in ok:
                t = (getattr(r["treated"], group) or {}).get(name)
                if t is None or not isinstance(t, (int, float)):
                    continue
                vt.append(float(t))
                if r["vehicle"] is not None:
                    v = (getattr(r["vehicle"], group) or {}).get(name)
                    if isinstance(v, (int, float)):
                        vd.append(float(t) - float(v))
            if vt:
                values[key] = np.array(vt)
            if vd:
                dvalues[key] = np.array(vd)

        ep = {k: _quantiles(v) for k, v in values.items()}
        dl = {}
        for k, v in dvalues.items():
            q = _quantiles(v)
            pos = float(np.mean(v > 0))
            q["direction_consistency"] = round(max(pos, 1.0 - pos), 3)
            dl[k] = q

        sens = self._sensitivity(ok, values)
        calib = self._calibration_checks(ok, values, dvalues)

        return EnsembleResult(
            compound=spec.name, n=len(ok), n_failed=len(failed),
            endpoints=ep, deltas=dl, sensitivity=sens, calibration=calib,
            members=[{"seed": r["seed"],
                      "confidence": r["treated"].confidence,
                      "warnings": r["treated"].warnings} for r in ok]
            + [{"seed": r["seed"], "error": r["error"]} for r in failed],
            sources=sources,
        )

    # ---- which parameters the interval is made of -----------------------
    def _sensitivity(self, ok: list[dict], values: dict[str, np.ndarray],
                     top: int = 10) -> dict[str, list[dict]]:
        cols: dict[str, list[float]] = {}
        for r in ok:
            for model, params in r["theta"].items():
                for pname, pv in params.items():
                    cols.setdefault(f"{model}:{pname}", []).append(float(pv))
        # predicted affinities vary between members too, and often dominate
        for r in ok:
            for i in r["interactions"]:
                cols.setdefault(f"affinity:pKi@{i['target']}", []).append(
                    float(i["pKi"]))
        n = len(ok)
        cols = {k: v for k, v in cols.items() if len(v) == n and np.std(v) > 1e-12}
        out: dict[str, list[dict]] = {}
        for ep, vals in values.items():
            if len(vals) != n:
                continue
            scored = [
                {"parameter": k, "rank_correlation": round(_spearman(np.array(v), vals), 3)}
                for k, v in cols.items()
            ]
            scored.sort(key=lambda d: -abs(d["rank_correlation"]))
            out[ep] = scored[:top]
        return out

    @staticmethod
    def _calibration_checks(ok: list[dict], values: dict[str, np.ndarray],
                            dvalues: dict[str, np.ndarray]) -> dict:
        """Diagnostics on whether the ensemble can be trusted as an interval."""
        issues = []
        for k, v in values.items():
            if len(v) >= 8 and np.std(v, ddof=1) == 0:
                issues.append(
                    f"{k} has zero spread across the ensemble, which means no "
                    "sampled parameter reaches it; its interval is not a real "
                    "uncertainty estimate")
        n = len(ok)
        if n < 16:
            issues.append(
                f"n={n} is too small for a 95% interval to be stable; the "
                "percentile bounds are driven by single members")
        widths = {}
        for k, v in dvalues.items():
            q = _quantiles(v)
            if math.isfinite(q["median"]) and abs(q["median"]) > 1e-12:
                widths[k] = round((q["hi95"] - q["lo95"]) / abs(q["median"]), 3)
        return {
            "members_used": n,
            "issues": issues,
            "relative_interval_width_of_effect": dict(
                sorted(widths.items(), key=lambda kv: -kv[1])),
        }

    # ---- active learning -------------------------------------------------
    def next_experiments(self, ens: EnsembleResult, endpoint: str,
                         *, k: int = 5) -> list[dict]:
        """Rank the measurements that would most tighten a given endpoint.

        What comes back is a list of parameters, each with the non-animal route
        to measuring it where one exists.  A prediction that is limited by an
        in-vitro quantity should not be resolved with an animal study.
        """
        routes = {
            "molecular:kon_efficiency": "surface-plasmon-resonance binding kinetics",
            "molecular:tau_similarity_floor": "functional assay (cAMP, BRET, "
                                              "beta-arrestin) in a recombinant line",
            "pk.v1:clint_scale": "liver microsome or hepatocyte stability assay",
            "pk.v1:kpuu_scale": "MDCK-MDR1 bidirectional permeability, or brain "
                                "slice uptake",
            "pk.v1:fu_scale": "plasma protein binding by ultrafiltration",
            "pk.v1:ka_scale": "Caco-2 permeability",
            "receptor.v1:endogenous_kon": "published binding kinetics",
            "receptor.v1:desens_rate": "receptor internalisation time course in "
                                       "cell culture",
            "cellular.v1:gi_strength": "cAMP accumulation assay in the relevant "
                                       "primary or iPSC-derived neuron",
            "cellular.v1:gs_strength": "cAMP accumulation assay",
            "neural.v1:da_vmax_striatum": "published voltammetry, no new animals "
                                          "needed",
            "neural.v1:autoreceptor_release_gain": "synaptosome or brain-slice "
                                                   "release assay",
            "behaviour.v1:balance_to_initiation": "requires behavioural data; "
                                                  "check published open-field "
                                                  "datasets before generating any",
        }
        items = ens.sensitivity.get(endpoint, [])
        out = []
        for it in items[:k]:
            p = it["parameter"]
            route = routes.get(p)
            if route is None and p.startswith("affinity:"):
                route = "radioligand or SPR binding assay at this target"
            out.append({
                "parameter": p,
                "rank_correlation_with_endpoint": it["rank_correlation"],
                "how_to_measure": route or "no non-animal route recorded for this "
                                           "parameter",
                "animal_free": bool(route) and "behavioural data" not in (route or ""),
            })
        return out
