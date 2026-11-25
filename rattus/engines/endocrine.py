"""R05 extension - endocrine axes.

Hormonal control is where several of the most reliable drug effects in a rat
actually show up, and where the slowest feedback in the organism lives.

Four axes, each with its own loop closed:

* **Hypothalamic-pituitary-adrenal.**  Paraventricular firing drives
  corticotropin-releasing hormone, which drives corticotropin, which drives
  corticosterone, which inhibits both of the steps above it.  The loop has a
  delay at every stage, which is why an acute stressor produces a rise and
  overshoot rather than a step.
* **Prolactin.**  Tuberoinfundibular dopamine tonically *inhibits* lactotroph
  secretion through pituitary D2 receptors.  Blocking those receptors
  therefore raises prolactin, and a model that only looked at the brain would
  miss the most consistently measurable peripheral consequence of a D2
  antagonist in a rat.
* **Glucose and insulin.**  Beta-cell secretion against hepatic output and
  peripheral uptake, with locomotor demand drawing on it and adrenergic tone
  shifting it.
* **Thyroid.**  Thyrotropin, thyroxine and the triiodothyronine it is
  converted to, which sets basal metabolic rate and therefore the temperature
  set point the systemic engine works from.

Everything is in units a physiologist would recognise, and every rate is
relative to a measured resting value so that a reported change is a change.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.engine import BaseEngine, Context, hill, soft_relu
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout

HORMONES = (
    "crh_pg_ml", "acth_pg_ml", "corticosterone_ng_ml",
    "prolactin_ng_ml", "glucose_mM", "insulin_ng_ml", "glucagon_pg_ml",
    "tsh_ng_ml", "t4_nM", "t3_nM", "leptin_ng_ml", "ghrelin_pg_ml",
    "oxytocin_pg_ml", "vasopressin_pg_ml",
)


class EndocrineEngine(BaseEngine):
    name = "endocrine"
    order = 72
    tick_hz = 0.5
    mutates_state = False

    def __init__(self, receptor=None, bw_kg: float = 0.25):
        self.receptor = receptor
        self.bw = bw_kg
        self.params = ParamSet(
            "endocrine.v1",
            {
                # ---- HPA axis -----------------------------------------
                "crh_basal": Param(28.0, "pg/mL", Evidence.NOMINAL,
                                   "resting portal CRH", cv=0.4,
                                   lower=1.0, upper=500.0),
                "acth_basal": Param(45.0, "pg/mL", Evidence.MEASURED,
                                    "resting plasma ACTH, undisturbed rat",
                                    cv=0.35, lower=5.0, upper=800.0),
                "cort_basal": Param(55.0, "ng/mL", Evidence.MEASURED,
                                    "resting plasma corticosterone, nadir",
                                    cv=0.45, lower=5.0, upper=1000.0),
                "crh_tau": Param(120.0, "s", Evidence.NOMINAL,
                                 "CRH clearance time constant", cv=0.4,
                                 lower=10.0, upper=1200.0),
                "acth_tau": Param(300.0, "s", Evidence.MEASURED,
                                  "ACTH clearance time constant", cv=0.4,
                                  lower=30.0, upper=3600.0),
                "cort_tau": Param(1500.0, "s", Evidence.MEASURED,
                                  "corticosterone clearance time constant",
                                  cv=0.4, lower=120.0, upper=14400.0),
                "pvn_to_crh": Param(1.3, "per fold firing", Evidence.ASSUMED,
                                    "CRH secretion gain on paraventricular "
                                    "firing", cv=0.5, lower=0.0, upper=8.0),
                "cort_feedback_pituitary": Param(
                    0.75, "fraction", Evidence.ASSUMED,
                    "maximal glucocorticoid suppression of corticotropin "
                    "release", cv=0.3, lower=0.0, upper=0.98),
                "cort_feedback_ic50": Param(
                    140.0, "ng/mL", Evidence.ASSUMED,
                    "corticosterone producing half-maximal negative feedback",
                    cv=0.4, lower=10.0, upper=2000.0),
                # ---- prolactin -----------------------------------------
                "prolactin_basal": Param(6.0, "ng/mL", Evidence.MEASURED,
                                         "resting plasma prolactin, male rat",
                                         cv=0.5, lower=0.5, upper=200.0),
                "prolactin_tau": Param(900.0, "s", Evidence.MEASURED,
                                       "prolactin clearance time constant",
                                       cv=0.4, lower=60.0, upper=7200.0),
                "prolactin_d2_span": Param(
                    14.0, "fold", Evidence.ASSUMED,
                    "fold rise in prolactin secretion between full pituitary "
                    "D2 occupancy by dopamine and complete blockade", cv=0.5,
                    lower=1.0, upper=60.0),
                # ---- glucose and insulin -------------------------------
                "glucose_basal": Param(5.6, "mM", Evidence.MEASURED,
                                       "fasting plasma glucose", cv=0.15,
                                       lower=2.0, upper=20.0),
                "insulin_basal": Param(0.9, "ng/mL", Evidence.MEASURED,
                                       "fasting plasma insulin", cv=0.4,
                                       lower=0.05, upper=20.0),
                "glucagon_basal": Param(80.0, "pg/mL", Evidence.NOMINAL,
                                        "fasting plasma glucagon", cv=0.4,
                                        lower=10.0, upper=600.0),
                "insulin_tau": Param(240.0, "s", Evidence.MEASURED,
                                     "insulin clearance time constant", cv=0.4,
                                     lower=30.0, upper=1800.0),
                "glucose_tau": Param(420.0, "s", Evidence.NOMINAL,
                                     "glucose turnover time constant", cv=0.4,
                                     lower=60.0, upper=3600.0),
                "beta_cell_sensitivity": Param(
                    1.6, "per mM", Evidence.ASSUMED,
                    "beta-cell secretory gain on glucose above basal", cv=0.5,
                    lower=0.0, upper=10.0),
                "insulin_glucose_disposal": Param(
                    0.55, "per ng/mL", Evidence.ASSUMED,
                    "insulin-dependent glucose disposal gain", cv=0.5,
                    lower=0.0, upper=5.0),
                "locomotor_glucose_use": Param(
                    0.004, "mM per cm/s", Evidence.ASSUMED,
                    "glucose drawdown by locomotor work", cv=0.5,
                    lower=0.0, upper=0.2),
                "adrenergic_glycogenolysis": Param(
                    2.4, "mM per unit response", Evidence.ASSUMED,
                    "hepatic glucose output driven by beta-adrenergic tone",
                    cv=0.5, lower=0.0, upper=12.0),
                "cort_gluconeogenesis": Param(
                    0.012, "mM per ng/mL", Evidence.ASSUMED,
                    "glucocorticoid contribution to glucose output", cv=0.5,
                    lower=0.0, upper=0.2),
                # ---- thyroid -------------------------------------------
                "tsh_basal": Param(2.2, "ng/mL", Evidence.NOMINAL,
                                   "resting plasma thyrotropin", cv=0.4,
                                   lower=0.1, upper=30.0),
                "t4_basal": Param(55.0, "nM", Evidence.MEASURED,
                                  "resting plasma thyroxine", cv=0.25,
                                  lower=5.0, upper=300.0),
                "t3_basal": Param(1.1, "nM", Evidence.MEASURED,
                                  "resting plasma triiodothyronine", cv=0.25,
                                  lower=0.1, upper=10.0),
                "tsh_tau": Param(3600.0, "s", Evidence.NOMINAL,
                                 "thyrotropin time constant", cv=0.4,
                                 lower=300.0, upper=86400.0),
                "t4_tau": Param(86400.0, "s", Evidence.MEASURED,
                                "thyroxine time constant; days, so the thyroid "
                                "axis cannot move in an acute study", cv=0.3,
                                lower=3600.0, upper=1e6),
                "t3_tau": Param(21600.0, "s", Evidence.MEASURED,
                                "triiodothyronine time constant", cv=0.3,
                                lower=1800.0, upper=5e5),
                "t4_feedback_ic50": Param(70.0, "nM", Evidence.ASSUMED,
                                          "thyroxine producing half-maximal "
                                          "thyrotropin suppression", cv=0.3,
                                          lower=5.0, upper=400.0),
                "deiodination_rate": Param(0.022, "nM T3 per nM T4",
                                           Evidence.NOMINAL,
                                           "peripheral conversion of T4 to T3",
                                           cv=0.3, lower=0.001, upper=0.2),
                # ---- feeding signals ------------------------------------
                "leptin_basal": Param(2.4, "ng/mL", Evidence.MEASURED,
                                      "resting plasma leptin", cv=0.5,
                                      lower=0.1, upper=40.0),
                "ghrelin_basal": Param(600.0, "pg/mL", Evidence.MEASURED,
                                       "resting plasma ghrelin", cv=0.4,
                                       lower=50.0, upper=4000.0),
                "leptin_tau": Param(3600.0, "s", Evidence.NOMINAL,
                                    "leptin time constant", cv=0.4,
                                    lower=300.0, upper=86400.0),
                "ghrelin_tau": Param(1200.0, "s", Evidence.NOMINAL,
                                     "ghrelin time constant", cv=0.4,
                                     lower=120.0, upper=14400.0),
                # ---- posterior pituitary --------------------------------
                "oxytocin_basal": Param(12.0, "pg/mL", Evidence.NOMINAL,
                                        "resting plasma oxytocin", cv=0.5,
                                        lower=1.0, upper=200.0),
                "vasopressin_basal": Param(4.0, "pg/mL", Evidence.NOMINAL,
                                           "resting plasma vasopressin",
                                           cv=0.5, lower=0.2, upper=100.0),
                "posterior_tau": Param(600.0, "s", Evidence.NOMINAL,
                                       "posterior pituitary peptide clearance",
                                       cv=0.4, lower=60.0, upper=7200.0),
            },
        )

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("endo.hormone", HORMONES, units="mixed", scale=50.0,
                   lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl = layout.block("endo.hormone").slice
        self._i = {h: k for k, h in enumerate(HORMONES)}
        if self.receptor is not None:
            idx = self.receptor.index
            self._d2_pit = idx.get("D2@pituitary", -1)
            self._i_b2 = [idx[k] for k in idx if k.startswith("B2@")]
            self._i_b1 = [idx[k] for k in idx if k.startswith("B1@")]
            self._i_5ht2c = [idx[k] for k in idx if k.startswith("5HT2C@")]
            self._i_mor = [idx[k] for k in idx if k.startswith("MOR@")]
        else:
            self._d2_pit = -1
            self._i_b2 = self._i_b1 = self._i_5ht2c = self._i_mor = []

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        th = self.theta(ctx)
        base = np.array([
            th["crh_basal"], th["acth_basal"], th["cort_basal"],
            th["prolactin_basal"], th["glucose_basal"], th["insulin_basal"],
            th["glucagon_basal"], th["tsh_basal"], th["t4_basal"],
            th["t3_basal"], th["leptin_basal"], th["ghrelin_basal"],
            th["oxytocin_basal"], th["vasopressin_basal"],
        ])
        state.set("endo.hormone", base)
        self._base = base
        # baseline pituitary D2 response, so prolactin is reported as a change
        self._d2_base = (float(self.receptor.baseline_responses(ctx)[self._d2_pit])
                         if self._d2_pit >= 0 else 0.0)
        self.explain(
            ctx,
            "four endocrine axes initialised at resting values with their "
            "feedback loops closed",
            quantities={"corticosterone_ng_ml": th["cort_basal"],
                        "prolactin_ng_ml": th["prolactin_basal"],
                        "glucose_mM": th["glucose_basal"],
                        "t3_nM": th["t3_basal"]},
            evidence=Evidence.MEASURED,
            confidence=Confidence.LOW,
        )

    # ---- helpers --------------------------------------------------------
    def _delta(self, y, ctx, idxs) -> float:
        if not idxs or self.receptor is None:
            return 0.0
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None:
            slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
            resp = self.receptor.responses(y, slope, ctx)
        base = self.receptor.baseline_responses(ctx)
        return float(np.mean(resp[idxs] - base[idxs]))

    def _d2_pituitary(self, y, ctx) -> float:
        if self._d2_pit < 0 or self.receptor is None:
            return self._d2_base
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None:
            slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
            resp = self.receptor.responses(y, slope, ctx)
        return float(resp[self._d2_pit])

    # ---- dynamics -------------------------------------------------------
    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        h = y[self._sl]
        i = self._i
        d = np.zeros(len(HORMONES))

        pvn = float(ctx.read("neural.rate.PVN", 0.0))
        pvn_fold = pvn / 3.0 if pvn > 0 else 1.0
        speed = float(ctx.read("biomech.speed_cm_s", 0.0))
        feeding = float(ctx.read("behaviour.feeding", 0.0))
        d_b2 = self._delta(y, ctx, self._i_b2)
        d_b1 = self._delta(y, ctx, self._i_b1)
        d_2c = self._delta(y, ctx, self._i_5ht2c)
        d_mor = self._delta(y, ctx, self._i_mor)

        # ---- HPA axis ---------------------------------------------------
        cort = h[i["corticosterone_ng_ml"]]
        # Negative feedback normalised to its resting value, so the axis sits
        # exactly at the measured basal corticosterone rather than relaxing
        # away from it.  Without the normalisation an untreated organism's
        # stress axis drifts downward for the first hour of every run.
        k = th["cort_feedback_pituitary"]
        fb_now = 1.0 - k * float(hill(cort, th["cort_feedback_ic50"], 2.0))
        fb_rest = 1.0 - k * float(
            hill(th["cort_basal"], th["cort_feedback_ic50"], 2.0))
        fb = fb_now / max(fb_rest, 1e-9)
        crh_target = th["crh_basal"] * (
            1.0 + th["pvn_to_crh"] * (pvn_fold - 1.0) + 0.8 * d_2c + 0.5 * d_mor
        ) * fb
        d[i["crh_pg_ml"]] = (max(crh_target, 0.0) - h[i["crh_pg_ml"]]) / th["crh_tau"]
        acth_target = th["acth_basal"] * max(
            h[i["crh_pg_ml"]] / max(th["crh_basal"], 1e-9), 0.0) * fb
        d[i["acth_pg_ml"]] = (acth_target - h[i["acth_pg_ml"]]) / th["acth_tau"]
        cort_target = th["cort_basal"] * max(
            h[i["acth_pg_ml"]] / max(th["acth_basal"], 1e-9), 0.0)
        d[i["corticosterone_ng_ml"]] = (cort_target - cort) / th["cort_tau"]

        # ---- prolactin: tonic dopaminergic inhibition -------------------
        d2 = self._d2_pituitary(y, ctx)
        rel = float(np.clip(1.0 - d2 / max(self._d2_base, 1e-9), 0.0, 1.0))
        prl_target = th["prolactin_basal"] * (
            1.0 + (th["prolactin_d2_span"] - 1.0) * rel)
        d[i["prolactin_ng_ml"]] = (
            (prl_target - h[i["prolactin_ng_ml"]]) / th["prolactin_tau"])

        # ---- glucose, insulin, glucagon ---------------------------------
        glu = h[i["glucose_mM"]]
        ins = h[i["insulin_ng_ml"]]
        ins_target = th["insulin_basal"] * max(
            1.0 + th["beta_cell_sensitivity"] * (glu - th["glucose_basal"])
            - 0.6 * d_b2, 0.0)
        d[i["insulin_ng_ml"]] = (ins_target - ins) / th["insulin_tau"]
        glu_target = (
            th["glucose_basal"]
            + th["adrenergic_glycogenolysis"] * max(d_b2 + d_b1, -1.0)
            + th["cort_gluconeogenesis"] * (cort - th["cort_basal"])
            - th["insulin_glucose_disposal"] * (ins - th["insulin_basal"])
            - th["locomotor_glucose_use"] * speed
            + 1.2 * feeding
        )
        d[i["glucose_mM"]] = (max(glu_target, 0.5) - glu) / th["glucose_tau"]
        gcg_target = th["glucagon_basal"] * max(
            1.0 - 0.5 * (glu - th["glucose_basal"]) / max(th["glucose_basal"], 1e-9)
            + 0.4 * float(soft_relu(d_b2, 1e-3)), 0.0)
        d[i["glucagon_pg_ml"]] = (gcg_target - h[i["glucagon_pg_ml"]]) / 300.0

        # ---- thyroid ----------------------------------------------------
        t4 = h[i["t4_nM"]]
        tsh_target = th["tsh_basal"] * (
            1.0 - 0.9 * float(hill(t4, th["t4_feedback_ic50"], 3.0))) / \
            max(1.0 - 0.9 * float(hill(th["t4_basal"], th["t4_feedback_ic50"], 3.0)),
                1e-9)
        d[i["tsh_ng_ml"]] = (max(tsh_target, 0.0) - h[i["tsh_ng_ml"]]) / th["tsh_tau"]
        t4_target = th["t4_basal"] * max(
            h[i["tsh_ng_ml"]] / max(th["tsh_basal"], 1e-9), 0.0)
        d[i["t4_nM"]] = (t4_target - t4) / th["t4_tau"]
        t3_target = th["deiodination_rate"] * t4 / max(
            th["deiodination_rate"], 1e-12) * th["t3_basal"] / max(
            th["t4_basal"], 1e-9) * t4 / max(t4, 1e-9)
        t3_target = th["t3_basal"] * t4 / max(th["t4_basal"], 1e-9)
        d[i["t3_nM"]] = (t3_target - h[i["t3_nM"]]) / th["t3_tau"]

        # ---- feeding signals --------------------------------------------
        # Resting energy store of a fed animal; the leptin and ghrelin targets
        # are written relative to it so that both sit exactly at their basal
        # values when the store is full, rather than a few percent off it.
        e0 = 0.85
        energy = float(ctx.read("behaviour.energy", e0))
        lep_target = th["leptin_basal"] * max(0.30 + 0.70 * energy / e0, 0.0)
        d[i["leptin_ng_ml"]] = (lep_target - h[i["leptin_ng_ml"]]) / th["leptin_tau"]
        ghr_target = th["ghrelin_basal"] * max(
            1.0 + 1.2 * float(soft_relu((e0 - energy) / e0, 1e-3))
            - 1.5 * feeding, 0.0)
        d[i["ghrelin_pg_ml"]] = (ghr_target - h[i["ghrelin_pg_ml"]]) / th["ghrelin_tau"]

        # ---- posterior pituitary ----------------------------------------
        hydration = float(ctx.read("behaviour.hydration", 0.9))
        avp_target = th["vasopressin_basal"] * (
            1.0 + 3.0 * float(soft_relu((0.9 - hydration) / 0.9, 1e-3)))
        d[i["vasopressin_pg_ml"]] = (
            (avp_target - h[i["vasopressin_pg_ml"]]) / th["posterior_tau"])
        oxt_target = th["oxytocin_basal"] * max(1.0 + 0.5 * d_2c, 0.0)
        d[i["oxytocin_pg_ml"]] = (
            (oxt_target - h[i["oxytocin_pg_ml"]]) / th["posterior_tau"])

        dy[self._sl] += d

    def tick(self, t, dt, state, ctx) -> None:
        h = state.y[self._sl]
        for k, name in enumerate(HORMONES):
            ctx.emit(f"endo.{name}", float(h[k]))
        th = self.theta(ctx)
        # the thyroid axis sets the metabolic set point the systemic engine uses
        ctx.emit("endo.metabolic_scale",
                 float(h[self._i["t3_nM"]] / max(th["t3_basal"], 1e-9)))
        ctx.emit("endo.cort_fold",
                 float(h[self._i["corticosterone_ng_ml"]]
                       / max(th["cort_basal"], 1e-9)))

    def table(self, state: OrganismState, ctx: Context) -> dict:
        h = state.y[self._sl]
        out = {}
        for k, name in enumerate(HORMONES):
            out[name] = round(float(h[k]), 4)
            out[f"{name}_fold_basal"] = round(
                float(h[k] / max(self._base[k], 1e-12)), 4)
        return out
