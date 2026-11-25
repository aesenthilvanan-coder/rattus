"""R05 and R06 - organ function and whole-body integration.

The peripheral half of the organism, which is where most drug liabilities
actually appear.  Cardiovascular state is driven by autonomic outflow and by
direct receptor actions on the heart and vasculature; body temperature by
metabolic heat production, locomotor work and the receptor systems that set
vasomotor tone; respiration by metabolic demand.

Three things here are endpoints in their own right rather than scenery:

* **heart rate and blood pressure**, because alpha-1 blockade drops pressure
  and the baroreflex answers with tachycardia, and a model that reports only
  brain effects will miss the dose-limiting one;
* **QT interval**, because a compound with hERG affinity prolongs
  repolarisation in a rate-dependent way, and that is a decision-grade
  liability;
* **core temperature**, because drug-induced hypothermia changes every rate
  constant in the organism and confounds behavioural scoring.

Baroreflex gain closes the loop: pressure error drives sympathetic and vagal
outflow, which drives rate and resistance, which drives pressure.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.engine import BaseEngine, Context, sigmoid
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout


class SystemicEngine(BaseEngine):
    name = "systemic"
    order = 70
    tick_hz = 1.0
    mutates_state = False

    def __init__(self, receptor=None, bw_kg: float = 0.25):
        self.receptor = receptor
        self.bw = bw_kg
        self.params = ParamSet(
            "systemic.v1",
            {
                "hr_base": Param(350.0, "beats/min", Evidence.MEASURED,
                                 "resting heart rate, conscious rat", cv=0.12,
                                 lower=150.0, upper=600.0),
                "map_base": Param(100.0, "mmHg", Evidence.MEASURED,
                                  "resting mean arterial pressure", cv=0.12,
                                  lower=50.0, upper=180.0),
                "temp_base": Param(37.5, "degC", Evidence.MEASURED,
                                   "resting core temperature", cv=0.02,
                                   lower=33.0, upper=41.0),
                "resp_base": Param(85.0, "breaths/min", Evidence.MEASURED,
                                   "resting respiratory rate", cv=0.15,
                                   lower=30.0, upper=200.0),
                "baroreflex_gain": Param(1.9, "beats/min per mmHg",
                                         Evidence.MEASURED,
                                         "baroreflex sensitivity of heart rate",
                                         cv=0.35, lower=0.0, upper=10.0),
                "baro_tau": Param(6.0, "s", Evidence.NOMINAL,
                                  "baroreflex time constant", cv=0.4,
                                  lower=0.5, upper=60.0),
                "a1_vasoconstriction": Param(
                    38.0, "mmHg per unit response", Evidence.ASSUMED,
                    "pressure change spanned by full alpha-1 blockade to full "
                    "activation", cv=0.4, lower=0.0, upper=120.0),
                "hr_tau": Param(4.0, "s", Evidence.NOMINAL,
                                "heart rate time constant", cv=0.4,
                                lower=0.3, upper=60.0),
                "temp_tau": Param(900.0, "s", Evidence.MEASURED,
                                  "thermal time constant of a 250 g body", cv=0.3,
                                  lower=60.0, upper=7200.0),
                "temp_locomotor_gain": Param(0.010, "degC per cm/s",
                                             Evidence.ASSUMED,
                                             "heat production from locomotion",
                                             cv=0.5, lower=0.0, upper=0.2),
                "temp_5ht2a_gain": Param(0.9, "degC per unit response",
                                         Evidence.ASSUMED,
                                         "thermogenic contribution of cortical and "
                                         "hypothalamic Gq drive", cv=0.6,
                                         lower=-3.0, upper=3.0),
                "temp_d2_gain": Param(1.6, "degC per unit response",
                                      Evidence.ASSUMED,
                                      "temperature falls as dopaminergic D2 "
                                      "signalling falls, so the coefficient is "
                                      "positive and a blockade-driven negative "
                                      "response delta produces hypothermia",
                                      cv=0.6, lower=-2.0, upper=6.0),
                "temp_h1_gain": Param(0.7, "degC per unit response",
                                      Evidence.ASSUMED,
                                      "temperature falls with H1 blockade; same "
                                      "sign convention as the D2 term", cv=0.6,
                                      lower=-2.0, upper=4.0),
                "qt_base": Param(72.0, "ms", Evidence.MEASURED,
                                 "QT interval at resting heart rate", cv=0.10,
                                 lower=30.0, upper=200.0),
                "qt_herg_gain": Param(55.0, "ms per unit block", Evidence.ASSUMED,
                                      "QT prolongation at full hERG occupancy",
                                      cv=0.5, lower=0.0, upper=300.0),
                "resp_metabolic_gain": Param(0.55, "breaths/min per cm/s",
                                             Evidence.ASSUMED,
                                             "respiratory response to locomotor "
                                             "demand", cv=0.5, lower=0.0, upper=5.0),
            },
        )

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("sys.cardio", ["heart_rate_bpm", "map_mmHg", "baro_tone"],
                   units="mixed", scale=100.0)
        layout.add("sys.thermo", ["core_temp_c"], units="degC", scale=37.0,
                   lower=28.0, upper=43.0)
        layout.add("sys.resp", ["rate_per_min"], units="1/min", scale=85.0, lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_c = layout.block("sys.cardio").slice
        self._sl_t = layout.block("sys.thermo").slice
        self._sl_r = layout.block("sys.resp").slice
        if self.receptor is not None:
            idx = self.receptor.index
            self._i_a1 = [idx[k] for k in idx if k.startswith("A1A@")]
            self._i_herg = [idx[k] for k in idx if k.startswith("hERG@")]
            self._i_d2 = [idx[k] for k in idx if k.startswith("D2@dorsal")]
            self._i_h1 = [idx[k] for k in idx if k.startswith("H1@")]
            self._i_5ht2a = [idx[k] for k in idx if k.startswith("5HT2A@")]
        else:
            self._i_a1 = self._i_herg = self._i_d2 = self._i_h1 = self._i_5ht2a = []

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        th = self.theta(ctx)
        state.set("sys.cardio", [th["hr_base"], th["map_base"], 0.0])
        state.set("sys.thermo", th["temp_base"])
        state.set("sys.resp", th["resp_base"])
        self.explain(
            ctx,
            "peripheral physiology initialised; baroreflex loop closed",
            quantities={"heart_rate_bpm": th["hr_base"], "MAP_mmHg": th["map_base"],
                        "core_temp_C": th["temp_base"]},
            evidence=Evidence.MEASURED,
            confidence=Confidence.MODERATE,
        )

    # ---- receptor deltas ------------------------------------------------
    def _delta(self, y: np.ndarray, ctx: Context, idxs: list[int]) -> float:
        if not idxs or self.receptor is None:
            return 0.0
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None:
            slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
            resp = self.receptor.responses(y, slope, ctx)
        base = self.receptor.baseline_responses(ctx)
        return float(np.mean(resp[idxs] - base[idxs]))

    def _occ(self, y: np.ndarray, ctx: Context, idxs: list[int]) -> float:
        if not idxs or self.receptor is None:
            return 0.0
        occ = ctx.fast.get("occ") if ctx.fast else None
        od = occ[0] if occ else self.receptor.occupancies(y, ctx)[0]
        return float(np.mean(od[idxs]))

    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        hr, mapp, baro = y[self._sl_c]
        temp = y[self._sl_t][0]
        resp_rate = y[self._sl_r][0]
        speed = float(ctx.read("biomech.speed_cm_s", 0.0))

        d_a1 = self._delta(y, ctx, self._i_a1)
        d_d2 = self._delta(y, ctx, self._i_d2)
        d_h1 = self._delta(y, ctx, self._i_h1)
        d_2a = self._delta(y, ctx, self._i_5ht2a)

        # arterial pressure: vascular tone plus the reflex contribution
        map_target = (th["map_base"] + th["a1_vasoconstriction"] * d_a1
                      + 0.04 * (hr - th["hr_base"]) + 0.02 * speed)
        dy[self._sl_c.start + 1] += (map_target - mapp) / 2.0

        # baroreflex: pressure error integrated into autonomic tone
        err = th["map_base"] - mapp
        dy[self._sl_c.start + 2] += (err - baro) / th["baro_tau"]
        # heart rate is set by the baroreflex and by metabolic demand; direct
        # receptor effects on rate are routed through pressure, not added twice
        hr_target = th["hr_base"] + th["baroreflex_gain"] * baro + 0.45 * speed
        dy[self._sl_c.start] += (hr_target - hr) / th["hr_tau"]

        # core temperature
        temp_target = (th["temp_base"]
                       + float(ctx.read("immune.fever_offset_c", 0.0))
                       + 0.8 * (float(ctx.read("endo.metabolic_scale", 1.0)) - 1.0)
                       + th["temp_locomotor_gain"] * speed
                       + th["temp_5ht2a_gain"] * d_2a
                       + th["temp_d2_gain"] * d_d2
                       + th["temp_h1_gain"] * d_h1)
        dy[self._sl_t] += (temp_target - temp) / th["temp_tau"]

        # respiration follows metabolic demand
        resp_target = th["resp_base"] + th["resp_metabolic_gain"] * speed
        dy[self._sl_r] += (resp_target - resp_rate) / 8.0

    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        hr, mapp, _ = state.y[self._sl_c]
        herg = self._occ(state.y, ctx, self._i_herg)
        # Bazett-style rate correction: the measured interval shortens with
        # rate, the drug effect adds on top of the corrected value
        qtc = th["qt_base"] + th["qt_herg_gain"] * herg
        rr = 60.0 / max(hr, 1.0)
        qt = qtc * math.sqrt(rr / (60.0 / th["hr_base"]))
        ctx.emit("sys.heart_rate_bpm", float(hr))
        ctx.emit("sys.map_mmHg", float(mapp))
        ctx.emit("sys.core_temp_c", float(state.y[self._sl_t][0]))
        ctx.emit("sys.qt_ms", float(qt))
        ctx.emit("sys.qtc_ms", float(qtc))
        ctx.emit("sys.herg_block", herg)
        ctx.emit("cortical_gq_drive", self._delta(state.y, ctx, self._i_5ht2a))
        ctx.emit("cell.gain_cortex",
                 1.0 + 0.5 * self._delta(state.y, ctx, self._i_5ht2a))

    def table(self, state: OrganismState, ctx: Context) -> dict:
        th = self.theta(ctx)
        hr, mapp, baro = state.y[self._sl_c]
        herg = self._occ(state.y, ctx, self._i_herg)
        qtc = th["qt_base"] + th["qt_herg_gain"] * herg
        return {
            "heart_rate_bpm": round(float(hr), 1),
            "heart_rate_delta_bpm": round(float(hr - th["hr_base"]), 1),
            "mean_arterial_pressure_mmHg": round(float(mapp), 1),
            "map_delta_mmHg": round(float(mapp - th["map_base"]), 1),
            "core_temperature_c": round(float(state.y[self._sl_t][0]), 3),
            "temperature_delta_c": round(float(state.y[self._sl_t][0] - th["temp_base"]), 3),
            "respiratory_rate_per_min": round(float(state.y[self._sl_r][0]), 1),
            "hERG_occupancy": round(herg, 4),
            "QTc_ms": round(float(qtc), 1),
            "QTc_delta_ms": round(float(qtc - th["qt_base"]), 1),
            "baroreflex_tone": round(float(baro), 3),
        }
