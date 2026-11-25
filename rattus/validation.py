"""R15 - Validation engine.

Two kinds of test, kept strictly apart.

**Internal.**  Cross-validation of the molecular models.  Row-wise
leave-one-out is reported alongside *compound-wise* leave-one-out, in which
every measurement for a held-out molecule is removed before refitting.  The two
numbers differ a lot, and the gap is the model's analogue leakage: when one
row of a congeneric series is held out, its siblings tell the kernel the
answer.  Only the compound-wise number describes performance on a molecule the
model has never seen, which is the only situation that matters here.

**External.**  Prospective, blinded prediction against reference behavioural
outcomes.  Predictions are written to a file and hashed *before* any reference
value is read; scoring then verifies the hash.  The development path cannot
reach the evaluation outcome, because the evaluation outcome is not in the
process that made the prediction.

The reference outcome table records the *direction* and approximate magnitude
class of well-replicated effects, not precise effect sizes, and is tagged as
such.  Direction agreement and rank correlation are therefore the scores
reported; a claim of quantitative accuracy would need a curated quantitative
dataset, which the user supplies through ``load_reference_csv``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from .engines.molecular import MolecularEngine, TargetGP
from .organism import (
    CompoundSpec,
    DoseSpec,
    ExperimentConfig,
    SimulationResult,
    VEHICLE,
    VirtualRat,
    contrast,
)
from .data import reference as ref

Direction = Literal["increase", "decrease", "no_change", "biphasic"]


@dataclass
class ReferenceCase:
    """One expected outcome, as a direction and a magnitude class."""

    compound: str
    smiles: str
    dose_mg_per_kg: float
    route: str
    endpoint_group: str
    endpoint: str
    expected: Direction
    magnitude: Literal["small", "moderate", "large"] = "moderate"
    source: str = "literature_consensus_direction"
    note: str = ""

    @property
    def case_id(self) -> str:
        return (f"{self.compound}|{self.dose_mg_per_kg}{self.route}|"
                f"{self.endpoint_group}.{self.endpoint}")

    @property
    def expected_sign(self) -> float:
        return {"increase": 1.0, "decrease": -1.0,
                "no_change": 0.0, "biphasic": float("nan")}[self.expected]

    @property
    def magnitude_rank(self) -> float:
        return {"small": 1.0, "moderate": 2.0, "large": 3.0}[self.magnitude]


def default_reference_cases() -> list[ReferenceCase]:
    """Well-replicated rat behavioural directions for the dopaminergic panel.

    Directions only.  Every entry is a consensus statement about the sign of a
    reproducible effect at the stated dose and route, not a measured effect
    size, and the scoring treats it that way.
    """
    hal = "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"
    amp = "CC(N)Cc1ccccc1"
    caf = "Cn1cnc2n(C)c(=O)n(C)c(=O)c12"
    clz = "CN1CCN(CC1)C1=Nc2cc(Cl)ccc2Nc2ccccc21"
    skf = "Oc1cc2c(cc1O)C(c1ccc(Cl)cc1)CNCC2"
    qnp = "CCCN1CCC2=C(C1)c1cn[nH]c1CC2"
    coc = "COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C"
    pzn = "COc1cc2nc(nc(N)c2cc1OC)N1CCN(CC1)C(=O)c1ccco1"
    return [
        ReferenceCase("haloperidol", hal, 0.5, "ip", "behaviour",
                      "distance_travelled_cm", "decrease", "large"),
        ReferenceCase("haloperidol", hal, 0.5, "ip", "behaviour",
                      "catalepsy_index", "increase", "large"),
        ReferenceCase("haloperidol", hal, 0.5, "ip", "behaviour",
                      "time_mobile_fraction", "decrease", "large"),
        ReferenceCase("haloperidol", hal, 0.5, "ip", "systemic",
                      "core_temperature_c", "decrease", "moderate"),
        ReferenceCase("amphetamine", amp, 2.0, "ip", "behaviour",
                      "distance_travelled_cm", "increase", "large"),
        ReferenceCase("amphetamine", amp, 2.0, "ip", "behaviour",
                      "time_mobile_fraction", "increase", "large"),
        ReferenceCase("amphetamine", amp, 2.0, "ip", "behaviour",
                      "stereotypy_time_fraction", "increase", "moderate",
                      note="marked at higher doses; moderate at 2 mg/kg"),
        ReferenceCase("cocaine", coc, 10.0, "ip", "behaviour",
                      "distance_travelled_cm", "increase", "large"),
        ReferenceCase("caffeine", caf, 10.0, "ip", "behaviour",
                      "distance_travelled_cm", "increase", "moderate"),
        ReferenceCase("clozapine", clz, 5.0, "ip", "behaviour",
                      "distance_travelled_cm", "decrease", "moderate"),
        ReferenceCase("clozapine", clz, 5.0, "ip", "behaviour",
                      "catalepsy_index", "no_change", "small",
                      note="clozapine is the reference non-cataleptogenic "
                           "antipsychotic; this case is the discriminating one"),
        ReferenceCase("SKF-81297", skf, 1.0, "ip", "behaviour",
                      "distance_travelled_cm", "increase", "moderate"),
        ReferenceCase("quinpirole", qnp, 0.5, "ip", "behaviour",
                      "distance_travelled_cm", "decrease", "moderate",
                      note="low dose acts preferentially at autoreceptors"),
        ReferenceCase("prazosin", pzn, 1.0, "ip", "systemic",
                      "mean_arterial_pressure_mmHg", "decrease", "large"),
        ReferenceCase("prazosin", pzn, 1.0, "ip", "systemic",
                      "heart_rate_bpm", "increase", "moderate",
                      note="baroreflex tachycardia; tests whether the reflex "
                           "loop is closed"),
    ]


def load_reference_csv(path: str | Path) -> list[ReferenceCase]:
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            out.append(ReferenceCase(
                compound=r["compound"], smiles=r["smiles"],
                dose_mg_per_kg=float(r["dose_mg_per_kg"]),
                route=r.get("route", "ip"),
                endpoint_group=r["endpoint_group"], endpoint=r["endpoint"],
                expected=r["expected"], magnitude=r.get("magnitude", "moderate"),
                source=r.get("source", str(path)), note=r.get("note", "")))
    return out


# ---------------------------------------------------------------------------
# internal: cross-validation of the molecular models
# ---------------------------------------------------------------------------


def compoundwise_cv(engine: MolecularEngine | None = None) -> dict:
    """Leave-one-compound-out cross-validation of the affinity models.

    Every row belonging to the held-out molecule is removed, the kernel is
    refitted, and the molecule is predicted cold.  Compared against the
    row-wise figure, the difference is the amount of apparent accuracy that
    came from the held-out row's own analogues.
    """
    eng = engine or MolecularEngine()
    rows = eng.rows
    compounds = sorted({r["name"] for r in rows})
    per_target: dict[str, list[tuple[float, float, float]]] = {}
    suppressed = 0
    for held in compounds:
        keep = [r for r in rows if r["name"] != held]
        sub = MolecularEngine(affinity_rows=None, inactive_pki=eng.inactive_pki,
                              min_similarity=0.0)
        sub.rows = keep
        sub.gps = {}
        sub._build_gps()
        held_rows = [r for r in rows if r["name"] == held]
        try:
            cmp = sub.register(held, held_rows[0]["smiles"])
        except Exception:
            continue
        xd = sub._gp_features(cmp.desc)
        for r in held_rows:
            gp = sub.gps.get(r["target"])
            if gp is None:
                suppressed += 1
                continue
            mu, sd, sim = gp.predict(cmp.fp, xd)
            per_target.setdefault(r["target"], []).append((r["pKi"], mu, sim))

    out: dict[str, Any] = {"targets": {}}
    all_err: list[float] = []
    for tgt, vals in sorted(per_target.items()):
        obs = np.array([v[0] for v in vals])
        pred = np.array([v[1] for v in vals])
        sim = np.array([v[2] for v in vals])
        err = pred - obs
        all_err += err.tolist()
        rowwise = eng.gps[tgt].loo_rmse if tgt in eng.gps else float("nan")
        out["targets"][tgt] = {
            "n": int(len(obs)),
            "compoundwise_rmse_pKi": round(float(np.sqrt(np.mean(err**2))), 3),
            "compoundwise_mae_pKi": round(float(np.mean(np.abs(err))), 3),
            "rowwise_loo_rmse_pKi": round(float(rowwise), 3),
            "leakage_gap_pKi": round(float(np.sqrt(np.mean(err**2)) - rowwise), 3),
            "mean_nearest_similarity": round(float(sim.mean()), 3),
            "r2": round(float(1 - np.sum(err**2) / max(np.sum((obs - obs.mean())**2), 1e-12)), 3),
        }
    e = np.array(all_err)
    out["overall"] = {
        "n": int(e.size),
        "compoundwise_rmse_pKi": round(float(np.sqrt(np.mean(e**2))), 3),
        "compoundwise_mae_pKi": round(float(np.mean(np.abs(e))), 3),
        "bias_pKi": round(float(np.mean(e)), 3),
        "targets_unavailable_after_holdout": suppressed,
    }
    out["interpretation"] = (
        "The compound-wise figure is the one that describes a molecule the model "
        "has not seen. Where the leakage gap is large, the row-wise number was "
        "being supplied by the held-out molecule's own analogues."
    )
    return out


# ---------------------------------------------------------------------------
# external: blinded prospective protocol
# ---------------------------------------------------------------------------


@dataclass
class LockedPredictions:
    created_utc: str
    model_version: str
    config: dict
    predictions: list[dict]
    sha256: str = ""

    def digest(self) -> str:
        body = json.dumps(
            {"created_utc": self.created_utc, "model_version": self.model_version,
             "config": self.config, "predictions": self.predictions},
            sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()

    def write(self, path: str | Path) -> str:
        self.sha256 = self.digest()
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True))
        return self.sha256

    @classmethod
    def read(cls, path: str | Path) -> "LockedPredictions":
        d = json.loads(Path(path).read_text())
        obj = cls(created_utc=d["created_utc"], model_version=d["model_version"],
                  config=d["config"], predictions=d["predictions"],
                  sha256=d["sha256"])
        if obj.digest() != obj.sha256:
            raise ValueError(
                f"{path}: prediction file does not match its own hash; it was "
                "modified after being locked, so it cannot be scored")
        return obj


class ValidationEngine:
    MODEL_VERSION = "RATTUS-ORGANISM-v0.1"

    def __init__(self, rat: VirtualRat | None = None):
        self.rat = rat or VirtualRat()

    # ---- step 1: predict, with no access to reference outcomes ----------
    def predict(self, cases: Sequence[ReferenceCase],
                config: ExperimentConfig | None = None,
                *, progress: bool = False) -> LockedPredictions:
        """Generate predictions for a set of cases.

        Only the compound, dose, route and endpoint name are read from each
        case.  The expected direction and magnitude are not touched, which is
        what makes the prediction blind rather than merely unscored.
        """
        config = config or ExperimentConfig(duration_hours=1.0)
        by_dose: dict[tuple[str, float, str], list[ReferenceCase]] = {}
        for c in cases:
            by_dose.setdefault((c.compound, c.dose_mg_per_kg, c.route), []).append(c)

        vehicle = self.rat.run(VEHICLE, config)
        preds: list[dict] = []
        for (name, dose, route), group in by_dose.items():
            spec = CompoundSpec(name, group[0].smiles, [DoseSpec(dose, route)])
            if progress:
                print(f"  predicting {name} {dose} mg/kg {route}", flush=True)
            res = self.rat.run(spec, config)
            ct = contrast(res, vehicle)
            for c in group:
                d = ct.deltas.get(c.endpoint_group, {}).get(c.endpoint)
                if d is None:
                    preds.append({"case_id": c.case_id, "status": "endpoint_missing"})
                    continue
                preds.append({
                    "case_id": c.case_id,
                    "status": "ok",
                    "vehicle": d["vehicle"],
                    "treated": d["treated"],
                    "absolute_change": d["absolute"],
                    "relative_change": d["relative"],
                    "predicted_direction": (
                        "increase" if d["absolute"] > 0 else
                        "decrease" if d["absolute"] < 0 else "no_change"),
                    "model_confidence": res.confidence,
                    "limiting_steps": [s["step"] for s in res.limiting_steps[:3]],
                })
        return LockedPredictions(
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            model_version=self.MODEL_VERSION,
            config={"duration_hours": config.duration_hours,
                    "resolution": config.resolution,
                    "neural_mode": config.neural_mode,
                    "seed": self.rat.individual.seed,
                    "perturb_parameters": config.perturb_parameters},
            predictions=preds,
        )

    # ---- step 2: score, after the predictions are locked ----------------
    @staticmethod
    def score(locked: LockedPredictions, cases: Sequence[ReferenceCase],
              *, no_change_tolerance: float = 0.10) -> dict:
        """Score locked predictions against reference directions.

        ``no_change_tolerance`` is the relative change below which a prediction
        counts as "no change"; a case whose reference direction is no_change is
        scored as correct only if the prediction stays inside it.
        """
        if locked.digest() != (locked.sha256 or locked.digest()):
            raise ValueError("locked prediction set fails its own hash check")
        by_id = {p["case_id"]: p for p in locked.predictions}
        rows = []
        for c in cases:
            p = by_id.get(c.case_id)
            if p is None or p.get("status") != "ok":
                rows.append({"case_id": c.case_id, "scored": False,
                             "reason": "no prediction"})
                continue
            rel = p["relative_change"]
            rel = 0.0 if not math.isfinite(rel) else rel
            if c.expected == "biphasic":
                rows.append({"case_id": c.case_id, "scored": False,
                             "reason": "reference direction is dose-dependent"})
                continue
            pred_dir = ("no_change" if abs(rel) < no_change_tolerance
                        else ("increase" if rel > 0 else "decrease"))
            correct = pred_dir == c.expected
            rows.append({
                "case_id": c.case_id,
                "scored": True,
                "expected": c.expected,
                "expected_magnitude": c.magnitude,
                "predicted_direction": pred_dir,
                "relative_change": round(rel, 4),
                "correct": bool(correct),
                "confidence": p.get("model_confidence"),
                "note": c.note,
            })
        scored = [r for r in rows if r["scored"]]
        n = len(scored)
        hits = sum(1 for r in scored if r["correct"])
        # rank agreement between expected magnitude class and predicted size,
        # over the directional cases only
        dirs = [r for r in scored
                if r["expected"] in ("increase", "decrease")]
        exp_rank = np.array([{"small": 1.0, "moderate": 2.0, "large": 3.0}[
            r["expected_magnitude"]] for r in dirs])
        got = np.array([abs(r["relative_change"]) for r in dirs])
        rho = 0.0
        if len(dirs) >= 4 and np.std(exp_rank) > 0 and np.std(got) > 0:
            ra = np.argsort(np.argsort(exp_rank)).astype(float)
            rb = np.argsort(np.argsort(got)).astype(float)
            ra -= ra.mean()
            rb -= rb.mean()
            rho = float((ra * rb).sum() /
                        math.sqrt(float((ra**2).sum() * (rb**2).sum())))
        # binomial tail against a coin flip on the directional cases
        k = sum(1 for r in dirs if r["correct"])
        m = len(dirs)
        p_value = float(sum(math.comb(m, i) for i in range(k, m + 1)) / 2**m) if m else 1.0
        return {
            "model_version": locked.model_version,
            "sha256": locked.sha256,
            "cases_total": len(rows),
            "cases_scored": n,
            "direction_accuracy": round(hits / n, 3) if n else None,
            "directional_cases": m,
            "directional_hits": k,
            "one_sided_p_vs_chance": round(p_value, 5) if m else None,
            "magnitude_rank_correlation": round(rho, 3),
            "cases": rows,
            "caveat": (
                "Reference entries state the direction of a reproducible effect, "
                "not a measured effect size. Direction accuracy is therefore the "
                "primary score; the rank correlation is weak evidence and the "
                "model is not validated for quantitative prediction of these "
                "endpoints."),
        }

    # ---- the replacement register ----------------------------------------
    @staticmethod
    def replacement_register(scoring: dict | None = None,
                             molecular: dict | None = None) -> list[dict]:
        """What this model would have to show before replacing an experiment.

        Status is derived from evidence actually in hand, and every row starts
        at not_established. Nothing here is marked replaced because running a
        simulation is not evidence about an animal.
        """
        def status(cond: bool, partial: bool = False) -> str:
            if cond:
                return "evidence_in_hand_not_sufficient"
            return "partial_evidence" if partial else "not_established"

        mol_ok = bool(molecular and molecular.get("overall", {}).get(
            "compoundwise_rmse_pKi", 9) < 1.0)
        dir_ok = bool(scoring and (scoring.get("direction_accuracy") or 0) >= 0.8
                      and (scoring.get("one_sided_p_vs_chance") or 1) < 0.05)
        return [
            {"application": "molecular interaction prediction",
             "evidence_required": "prospective affinity prediction on compounds "
                                  "absent from the training set, with calibrated "
                                  "intervals",
             "evidence_in_hand": (f"compound-wise CV RMSE "
                                  f"{molecular['overall']['compoundwise_rmse_pKi']} "
                                  f"log units over {molecular['overall']['n']} "
                                  f"measurements" if molecular else "none"),
             "status": status(False, partial=mol_ok)},
            {"application": "functional efficacy prediction",
             "evidence_required": "prospective classification of agonist, partial "
                                  "agonist, antagonist and inverse agonist for "
                                  "unseen chemotypes",
             "evidence_in_hand": "none; efficacy is inferred from annotated "
                                 "neighbours and is the weakest link in the chain",
             "status": "not_established"},
            {"application": "cellular signalling response",
             "evidence_required": "cAMP and phosphoprotein time courses in the "
                                  "relevant neuron types under perturbation",
             "evidence_in_hand": "none; the cascade is parameterised from nominal "
                                 "values",
             "status": "not_established"},
            {"application": "exposure prediction (PBPK)",
             "evidence_required": "observed plasma and brain concentration time "
                                  "courses for held-out compounds",
             "evidence_in_hand": "mass balance verified; no concentration data "
                                 "compared",
             "status": "not_established"},
            {"application": "neural activity prediction",
             "evidence_required": "in vivo electrophysiology or voltammetry for "
                                  "held-out interventions",
             "evidence_in_hand": "none",
             "status": "not_established"},
            {"application": "acute motor-response direction",
             "evidence_required": "blinded prospective direction prediction across "
                                  "mechanistically distinct compounds, with "
                                  "calibrated uncertainty, replicated externally",
             "evidence_in_hand": (f"direction accuracy "
                                  f"{scoring.get('direction_accuracy')} on "
                                  f"{scoring.get('cases_scored')} internal "
                                  f"consensus-direction cases"
                                  if scoring else "none"),
             "status": status(False, partial=dir_ok)},
            {"application": "cardiovascular and QT liability",
             "evidence_required": "telemetry comparison for held-out compounds; "
                                  "hERG model validated against patch clamp",
             "evidence_in_hand": "none",
             "status": "not_established"},
            {"application": "chronic and longitudinal effects",
             "evidence_required": "multi-day exposure with measured receptor and "
                                  "transcript adaptation",
             "evidence_in_hand": "none; the adaptation layer is assumption-driven",
             "status": "not_established"},
            {"application": "whole-organism prediction",
             "evidence_required": "integrated prospective validation across every "
                                  "layer simultaneously",
             "evidence_in_hand": "none",
             "status": "not_established"},
        ]
