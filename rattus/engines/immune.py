"""Immune and neuroinflammatory subsystem.

Included because it is a second, independent class of intervention.  A model
whose only input is a small molecule binding a receptor cannot be asked what an
inflammatory challenge does, and inflammation is one of the most reliable ways
to change a rat's behaviour: an endotoxin challenge produces fever, reduced
locomotion, reduced feeding and reduced reward-seeking within an hour, through
a mechanism that has nothing to do with the dopaminergic pharmacology above it.

Four couplings make it part of the organism rather than a separate model:

* **cytokines raise the temperature set point**, which the systemic engine
  reads, producing fever rather than a hand-coded temperature offset;
* **glucocorticoids suppress cytokine production**, so the stress axis and the
  immune axis regulate each other and an endotoxin challenge is self-limiting;
* **indoleamine dioxygenase induction diverts tryptophan**, which lowers the
  serotonin pool the neural engine maintains;
* **microglial activation lowers striatal and accumbens dopamine release**,
  which is the route by which inflammation reduces reward-seeking.

Beta-2 adrenergic signalling suppresses macrophage activation, so a compound
with beta-2 affinity has an immune effect it was not designed to have, which is
exactly the kind of consequence a mechanistic model should surface on its own.
"""

from __future__ import annotations

import numpy as np

from ..core.engine import BaseEngine, Context, hill, soft_relu
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout

MEDIATORS = ("tnf_pg_ml", "il1b_pg_ml", "il6_pg_ml", "il10_pg_ml",
             "pge2_nM", "microglia_activation", "ido_activity",
             "endotoxin_load")


class ImmuneEngine(BaseEngine):
    name = "immune"
    order = 74
    tick_hz = 0.5

    def __init__(self, receptor=None, challenges: list[dict] | None = None):
        self.receptor = receptor
        #: [{"agent": "LPS", "dose_ug_per_kg": 100, "at_hours": 0.0}]
        self.challenges = list(challenges or [])
        self.params = ParamSet(
            "immune.v1",
            {
                "tnf_basal": Param(12.0, "pg/mL", Evidence.MEASURED,
                                   "resting plasma TNF-alpha", cv=0.5,
                                   lower=0.5, upper=200.0),
                "il1b_basal": Param(8.0, "pg/mL", Evidence.MEASURED,
                                    "resting plasma IL-1 beta", cv=0.5,
                                    lower=0.5, upper=200.0),
                "il6_basal": Param(20.0, "pg/mL", Evidence.MEASURED,
                                   "resting plasma IL-6", cv=0.5,
                                   lower=1.0, upper=400.0),
                "il10_basal": Param(30.0, "pg/mL", Evidence.MEASURED,
                                    "resting plasma IL-10", cv=0.5,
                                    lower=1.0, upper=400.0),
                "pge2_basal": Param(1.2, "nM", Evidence.NOMINAL,
                                    "resting hypothalamic prostaglandin E2",
                                    cv=0.5, lower=0.05, upper=50.0),
                "tnf_tau": Param(1800.0, "s", Evidence.MEASURED,
                                 "TNF-alpha clearance time constant", cv=0.4,
                                 lower=120.0, upper=14400.0),
                "il1b_tau": Param(3600.0, "s", Evidence.MEASURED,
                                  "IL-1 beta time constant", cv=0.4,
                                  lower=300.0, upper=28800.0),
                "il6_tau": Param(5400.0, "s", Evidence.MEASURED,
                                 "IL-6 time constant", cv=0.4,
                                 lower=300.0, upper=43200.0),
                "il10_tau": Param(4800.0, "s", Evidence.MEASURED,
                                  "IL-10 time constant", cv=0.4,
                                  lower=300.0, upper=43200.0),
                "endotoxin_clearance": Param(
                    1.0 / 5400.0, "1/s", Evidence.NOMINAL,
                    "endotoxin clearance rate", cv=0.5,
                    lower=1e-6, upper=1e-1),
                "endotoxin_potency": Param(
                    55.0, "fold per unit load", Evidence.ASSUMED,
                    "fold rise in TNF production at unit endotoxin load",
                    cv=0.6, lower=1.0, upper=500.0),
                "endotoxin_ec50": Param(
                    0.35, "normalised load", Evidence.ASSUMED,
                    "endotoxin load producing a half-maximal cytokine response",
                    cv=0.5, lower=0.01, upper=10.0),
                "cort_suppression": Param(
                    0.80, "fraction", Evidence.MEASURED,
                    "maximal glucocorticoid suppression of cytokine production",
                    cv=0.25, lower=0.0, upper=0.98),
                "cort_suppression_ic50": Param(
                    3.0, "fold basal", Evidence.ASSUMED,
                    "corticosterone fold-rise giving half-maximal suppression",
                    cv=0.4, lower=1.1, upper=30.0),
                "beta2_suppression": Param(
                    0.45, "fraction", Evidence.ASSUMED,
                    "suppression of cytokine production at a full beta-2 "
                    "adrenergic response", cv=0.5, lower=0.0, upper=0.95),
                "il10_feedback": Param(
                    0.55, "fraction", Evidence.ASSUMED,
                    "maximal IL-10 suppression of the pro-inflammatory arm",
                    cv=0.4, lower=0.0, upper=0.95),
                "microglia_tau": Param(7200.0, "s", Evidence.NOMINAL,
                                       "microglial activation time constant",
                                       cv=0.5, lower=300.0, upper=172800.0),
                "microglia_gain": Param(
                    0.9, "per fold cytokine", Evidence.ASSUMED,
                    "microglial activation per fold rise in IL-1 beta", cv=0.5,
                    lower=0.0, upper=5.0),
                "ido_gain": Param(0.7, "per fold cytokine", Evidence.ASSUMED,
                                  "IDO induction per fold rise in interferon-"
                                  "driven signalling, taken here as IL-6",
                                  cv=0.6, lower=0.0, upper=4.0),
                "ido_tau": Param(10800.0, "s", Evidence.NOMINAL,
                                 "IDO activity time constant", cv=0.5,
                                 lower=600.0, upper=172800.0),
                "pge2_gain": Param(3.2, "per fold cytokine", Evidence.ASSUMED,
                                   "prostaglandin E2 production per fold rise "
                                   "in IL-1 beta", cv=0.5, lower=0.0, upper=20.0),
                "fever_per_pge2": Param(
                    0.45, "degC per nM", Evidence.ASSUMED,
                    "rise in the hypothalamic temperature set point per nM "
                    "prostaglandin E2", cv=0.5, lower=0.0, upper=3.0),
                "serotonin_depletion_max": Param(
                    0.35, "fraction", Evidence.ASSUMED,
                    "largest fractional fall in serotonin release from "
                    "tryptophan diversion", cv=0.5, lower=0.0, upper=0.9),
                "dopamine_suppression_max": Param(
                    0.30, "fraction", Evidence.ASSUMED,
                    "largest fractional fall in dopamine release at full "
                    "microglial activation", cv=0.5, lower=0.0, upper=0.9),
                "sickness_behaviour_gain": Param(
                    1.1, "per fold cytokine", Evidence.ASSUMED,
                    "strength of the sickness-behaviour drive per fold rise in "
                    "IL-1 beta", cv=0.5, lower=0.0, upper=6.0),
            },
        )

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("immune.mediator", MEDIATORS, units="mixed", scale=20.0,
                   lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl = layout.block("immune.mediator").slice
        self._i = {m: k for k, m in enumerate(MEDIATORS)}
        if self.receptor is not None:
            idx = self.receptor.index
            self._i_b2 = [idx[k] for k in idx if k.startswith("B2@")]
        else:
            self._i_b2 = []

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        th = self.theta(ctx)
        base = np.array([th["tnf_basal"], th["il1b_basal"], th["il6_basal"],
                         th["il10_basal"], th["pge2_basal"], 0.0, 0.0, 0.0])
        state.set("immune.mediator", base)
        self._base = base
        for c in self.challenges:
            if float(c.get("at_hours", 0.0)) <= 0.0:
                self._apply(state, c)
        if self.challenges:
            self.explain(
                ctx,
                "immune challenge registered as an intervention in its own "
                "right, with no pharmacological component",
                quantities={"challenges": self.challenges},
                evidence=Evidence.ASSUMED,
                confidence=Confidence.LOW,
            )

    def _apply(self, state: OrganismState, challenge: dict) -> None:
        # Normalised load: 100 ug/kg of endotoxin is taken as unit load, which
        # is a commonly used moderate inflammatory dose in a rat.
        load = float(challenge.get("dose_ug_per_kg", 0.0)) / 100.0
        j = state.layout.block("immune.mediator").start + self._i["endotoxin_load"]
        state.y[j] += load

    # ---- dynamics -------------------------------------------------------
    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        m = y[self._sl]
        i = self._i
        d = np.zeros(len(MEDIATORS))

        load = m[i["endotoxin_load"]]
        d[i["endotoxin_load"]] = -th["endotoxin_clearance"] * load

        # production drive, suppressed by glucocorticoid, beta-2 and IL-10
        drive = 1.0 + (th["endotoxin_potency"] - 1.0) * float(
            hill(load, th["endotoxin_ec50"], 1.5))
        cort_fold = float(ctx.read("endo.cort_fold", 1.0))
        supp_cort = 1.0 - th["cort_suppression"] * float(
            hill(soft_relu(cort_fold - 1.0, 0.02),
                 th["cort_suppression_ic50"] - 1.0, 1.5))
        d_b2 = self._delta(y, ctx, self._i_b2)
        supp_b2 = 1.0 - th["beta2_suppression"] * float(soft_relu(d_b2, 1e-3))
        il10_fold = m[i["il10_pg_ml"]] / max(th["il10_basal"], 1e-9)
        supp_il10 = 1.0 - th["il10_feedback"] * float(
            hill(soft_relu(il10_fold - 1.0, 0.02), 2.0, 1.5))
        pro = drive * max(supp_cort, 0.0) * max(supp_b2, 0.0) * max(supp_il10, 0.0)

        d[i["tnf_pg_ml"]] = (th["tnf_basal"] * pro - m[i["tnf_pg_ml"]]) / th["tnf_tau"]
        tnf_fold = m[i["tnf_pg_ml"]] / max(th["tnf_basal"], 1e-9)
        d[i["il1b_pg_ml"]] = (
            th["il1b_basal"] * (0.4 * pro + 0.6 * tnf_fold) - m[i["il1b_pg_ml"]]
        ) / th["il1b_tau"]
        d[i["il6_pg_ml"]] = (
            th["il6_basal"] * (0.3 * pro + 0.7 * tnf_fold) - m[i["il6_pg_ml"]]
        ) / th["il6_tau"]
        # the anti-inflammatory arm follows the pro-inflammatory one, delayed
        d[i["il10_pg_ml"]] = (
            th["il10_basal"] * (1.0 + 0.6 * (tnf_fold - 1.0)) - m[i["il10_pg_ml"]]
        ) / th["il10_tau"]

        il1_fold = m[i["il1b_pg_ml"]] / max(th["il1b_basal"], 1e-9)
        d[i["pge2_nM"]] = (
            th["pge2_basal"] * (1.0 + th["pge2_gain"]
                                * float(soft_relu(il1_fold - 1.0, 0.02)))
            - m[i["pge2_nM"]]) / 900.0
        d[i["microglia_activation"]] = (
            th["microglia_gain"] * float(soft_relu(il1_fold - 1.0, 0.02))
            - m[i["microglia_activation"]]) / th["microglia_tau"]
        il6_fold = m[i["il6_pg_ml"]] / max(th["il6_basal"], 1e-9)
        d[i["ido_activity"]] = (
            th["ido_gain"] * float(soft_relu(il6_fold - 1.0, 0.02))
            - m[i["ido_activity"]]) / th["ido_tau"]

        dy[self._sl] += d

    def _delta(self, y, ctx, idxs) -> float:
        if not idxs or self.receptor is None:
            return 0.0
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None:
            slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
            resp = self.receptor.responses(y, slope, ctx)
        base = self.receptor.baseline_responses(ctx)
        return float(np.mean(resp[idxs] - base[idxs]))

    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        for c in self.challenges:
            at = float(c.get("at_hours", 0.0)) * 3600.0
            if at > 0.0 and abs(t - at) < dt / 2:
                self._apply(state, c)
        m = state.y[self._sl]
        i = self._i
        il1_fold = m[i["il1b_pg_ml"]] / max(th["il1b_basal"], 1e-9)
        ctx.emit("immune.fever_offset_c",
                 float(th["fever_per_pge2"]
                       * (m[i["pge2_nM"]] - th["pge2_basal"])))
        ctx.emit("immune.serotonin_release_scale",
                 float(1.0 - th["serotonin_depletion_max"]
                       * min(m[i["ido_activity"]], 1.0)))
        ctx.emit("immune.dopamine_release_scale",
                 float(1.0 - th["dopamine_suppression_max"]
                       * min(m[i["microglia_activation"]], 1.0)))
        ctx.emit("immune.sickness_drive",
                 float(th["sickness_behaviour_gain"] * max(il1_fold - 1.0, 0.0)))
        for k, name in enumerate(MEDIATORS):
            ctx.emit(f"immune.{name}", float(m[k]))

    def table(self, state: OrganismState, ctx: Context) -> dict:
        m = state.y[self._sl]
        out = {}
        for k, name in enumerate(MEDIATORS):
            out[name] = round(float(m[k]), 4)
            if self._base[k] > 0:
                out[f"{name}_fold_basal"] = round(
                    float(m[k] / self._base[k]), 4)
        return out
