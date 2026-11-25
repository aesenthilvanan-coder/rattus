"""R13 - Pharmacokinetics: a physiologically based (PBPK) rat.

Perfusion-limited tissue compartments on measured rat anatomy, with a
permeability-limited brain so that CNS exposure is not simply assumed to track
plasma.  State is carried as *amounts* (nmol) rather than concentrations, which
makes drug mass balance an exact, checkable invariant of the simulation:

    sum(all compartments) + eliminated == administered

Global time unit for the whole platform is the second.

Tissue:plasma partitioning follows the Poulin-Theil form driven by calibrated
logP, the neutral fraction at pH 7.4 and plasma protein binding.  Hepatic
intrinsic clearance is the weakest link in the chain and is flagged as such:
in the absence of a measured value it is predicted from lipophilicity with a
three-fold spread, and the uncertainty engine propagates that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..chem import Compound, fraction_ionised_base, fraction_neutral
from ..core.engine import BaseEngine, Context
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout

# ---------------------------------------------------------------------------
# rat physiology, for a 250 g adult male Sprague-Dawley
# ---------------------------------------------------------------------------

#: tissue volume as a fraction of body weight (mL/kg -> fraction, density 1)
V_FRACTION = {
    "plasma": 0.0312, "liver": 0.0366, "brain": 0.0057, "heart": 0.0033,
    "kidney": 0.0073, "muscle": 0.4040, "fat": 0.0700, "gut": 0.0270,
    "rest": 0.1649,
}
#: fraction of cardiac output
Q_FRACTION = {
    "liver_arterial": 0.021, "gut": 0.131, "brain": 0.020, "heart": 0.051,
    "kidney": 0.141, "muscle": 0.278, "fat": 0.070, "rest": 0.288,
}
#: tissue composition for Poulin-Theil partitioning (neutral lipid, phospholipid, water)
TISSUE_COMPOSITION = {
    "liver": (0.0138, 0.0303, 0.751),
    "brain": (0.0392, 0.0533, 0.788),
    "heart": (0.0115, 0.0166, 0.779),
    "kidney": (0.0121, 0.0240, 0.771),
    "muscle": (0.0100, 0.0072, 0.756),
    "fat": (0.8530, 0.0020, 0.144),
    "gut": (0.0375, 0.0124, 0.718),
    "rest": (0.0200, 0.0150, 0.740),
    "plasma": (0.0035, 0.0023, 0.945),
}

PERFUSED = ("liver", "gut", "brain", "heart", "kidney", "muscle", "fat", "rest")

# ---------------------------------------------------------------------------
# fittable disposition coefficients
# ---------------------------------------------------------------------------

#: The structure-to-disposition relationships are empirical regressions, and
#: these are their coefficients.  They are collected here, rather than written
#: into ``derive_disposition`` as literals, for one reason: the in vivo corpus
#: contains measured rat unbound fractions, brain partitioning and clearances,
#: so these coefficients can be *fitted* to rat data and reported with a
#: leave-one-compound-out error instead of being carried as textbook defaults.
#:
#: The defaults below are the textbook-prior values the platform shipped with.
#: ``rattus calibrate`` replaces them with fitted values and writes the fit,
#: its residuals and its cross-validated error to a file; ``load_fitted``
#: installs that file.  Whichever is in force is reported in the parameter
#: audit, so a prediction can always be traced to the version of the
#: relationship that produced it.
DISPOSITION_DEFAULTS: dict[str, float] = {
    # plasma protein binding: log10(fu/(1-fu)) = icpt - slope * logD(7.4)
    "fu_icpt_base": 0.65,
    "fu_slope_base": 0.60,
    "fu_icpt_acid": 0.20,
    "fu_slope_acid": 0.75,
    # tissue partitioning: a global scale, and the acidic-phospholipid term
    # that lets a protonated base accumulate in tissue above its neutral
    # partitioning
    "kp_scale": 1.0,
    "kp_ap_coeff": 0.50,
    "kp_ap_logp_exp": 0.30,
    # unbound brain-to-plasma partitioning: log10(Kp,uu) as a linear model in
    # the passive-permeability descriptors plus terms that correlate with
    # efflux liability, since the model has no explicit transporter
    "kpuu_icpt": 0.25,
    "kpuu_tpsa": -0.0075,
    "kpuu_hbd": -0.22,
    "kpuu_logp": 0.09,
    "kpuu_ion": -0.45,
    "kpuu_hba": 0.0,
    "kpuu_mw100": 0.0,
    # hepatic intrinsic clearance: log10(uL/min/mg microsomal protein)
    "clint_icpt": 0.90,
    "clint_logp": 0.45,
    "clint_tpsa": -0.008,
}

#: The coefficients actually in force.  Mutated only by ``load_fitted`` and
#: ``reset_coefficients``, never by a simulation.
DISPOSITION_COEFFS: dict[str, float] = dict(DISPOSITION_DEFAULTS)

#: Where the fitted values came from, carried into the parameter audit.
DISPOSITION_SOURCE: dict[str, str] = {
    "origin": "textbook priors shipped with the platform",
    "fitted_against": "",
    "loo_error": "",
}


def load_fitted(path: str | "Path" | None = None) -> dict[str, float]:
    """Install fitted disposition coefficients from a calibration file.

    A missing file is not an error: the platform runs on the shipped priors,
    and says so.  A file whose coefficients do not cover the full set is an
    error, because a partial override silently mixes two fits.
    """
    from pathlib import Path as _P

    p = _P(path) if path else _DEFAULT_FIT_PATH
    if not p.exists():
        return dict(DISPOSITION_COEFFS)
    import json

    blob = json.loads(p.read_text())
    coeffs = blob.get("coefficients", {})
    missing = sorted(set(DISPOSITION_DEFAULTS) - set(coeffs))
    if missing:
        raise ValueError(
            f"{p}: calibration file is missing coefficients {missing}; a "
            "partial override would mix a fitted relationship with a prior one")
    DISPOSITION_COEFFS.update({k: float(coeffs[k]) for k in DISPOSITION_DEFAULTS})
    DISPOSITION_SOURCE.update({
        "origin": f"fitted, {p.name}",
        "fitted_against": blob.get("dataset", ""),
        # cross-validated error, in log units, rounded to the precision the
        # number actually carries
        "loo_error": ", ".join(
            f"{k}={float(v):.2f}" for k, v in (blob.get("loo") or {}).items()
            if v is not None),
    })
    return dict(DISPOSITION_COEFFS)


def reset_coefficients() -> None:
    DISPOSITION_COEFFS.update(DISPOSITION_DEFAULTS)
    DISPOSITION_SOURCE.update({"origin": "textbook priors shipped with the "
                                         "platform",
                               "fitted_against": "", "loo_error": ""})


def _fit_path():
    from pathlib import Path as _P
    return _P(__file__).resolve().parent.parent / "data" / "disposition_fit.json"


_DEFAULT_FIT_PATH = _fit_path()

COMPARTMENTS = (
    "gut_lumen", "gut", "liver", "plasma", "brain_vascular", "brain",
    "heart", "kidney", "muscle", "fat", "rest",
    "cleared_hepatic", "cleared_renal", "cleared_other",
    "metabolite_plasma", "metabolite_cleared", "absorbed_total",
)


#: An intravenous dose delivered as a true instantaneous spike would put the
#: whole amount into the plasma volume at once: for a 2 mg/kg dose in a 7.8 mL
#: plasma compartment that is several hundred micromolar, which no injection
#: achieves and which drives concentration-dependent mechanisms far outside any
#: regime they were parameterised for.  A real bolus mixes over the circulation
#: time, so one is delivered as a short zero-order infusion unless a duration
#: is given explicitly.
DEFAULT_IV_INFUSION_S = 30.0


@dataclass
class Dose:
    """One administration event."""

    amount_nmol: float
    route: str = "ip"            # iv | ip | po | sc | icv | infusion
    t_start: float = 0.0
    duration: float = 0.0        # seconds; >0 means zero-order infusion
    label: str = ""

    def __post_init__(self) -> None:
        if self.route in ("iv", "icv") and self.duration <= 0.0:
            self.duration = DEFAULT_IV_INFUSION_S

    @classmethod
    def mg_per_kg(cls, mg_kg: float, mw: float, *, bw_kg: float = 0.25,
                  route: str = "ip", t_start: float = 0.0,
                  duration: float = 0.0, label: str = "") -> "Dose":
        nmol = mg_kg * bw_kg * 1e-3 / mw * 1e9
        return cls(nmol, route=route, t_start=t_start, duration=duration,
                   label=label or f"{mg_kg} mg/kg {route}")


@dataclass
class DispositionParameters:
    """Compound-specific disposition parameters, all derived or measured."""

    fu_plasma: float
    blood_plasma_ratio: float
    kp: dict[str, float]
    kp_uu_brain: float
    ps_brain_in: float         # mL/s unbound influx permeability-surface product
    ps_brain_out: float        # mL/s unbound efflux PS; PS_in/PS_out == Kp,uu
    clint_hepatic: float       # mL/s intrinsic clearance (whole liver)
    cl_renal: float            # mL/s
    ka: float                  # 1/s absorption rate constant
    f_abs: float               # fraction of an oral dose absorbed
    fu_tissue: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)

    def systemic_clearance_ml_min_kg(self, bw_kg: float = 0.25) -> float:
        """Plasma clearance by the well-stirred liver, plus the renal route.

        This is a derived quantity rather than a state variable, and it is
        reported so the disposition model can be scored against measured rat
        clearance directly.  The extraction form matters: writing it as
        ``fu * CLint`` instead of the saturating well-stirred expression
        over-predicts every high-clearance compound by exactly the factor by
        which intrinsic clearance exceeds hepatic blood flow, which for a
        lipophilic base is an order of magnitude.
        """
        q_hep = cardiac_output(bw_kg) * (Q_FRACTION["liver_arterial"]
                                         + Q_FRACTION["gut"])
        fu_blood = self.fu_plasma / max(self.blood_plasma_ratio, 1e-6)
        clint_b = fu_blood * self.clint_hepatic
        cl_blood = q_hep * clint_b / max(q_hep + clint_b, 1e-12)
        # blood clearance back to a plasma clearance, plus glomerular filtration
        cl_plasma = cl_blood * self.blood_plasma_ratio + self.cl_renal
        return cl_plasma * 60.0 / bw_kg

    def as_dict(self) -> dict:
        return {
            "fu_plasma": round(self.fu_plasma, 4),
            "blood_plasma_ratio": round(self.blood_plasma_ratio, 3),
            "Kp_tissue": {k: round(v, 3) for k, v in sorted(self.kp.items())},
            "Kp_uu_brain": round(self.kp_uu_brain, 4),
            "Kp_brain_effective": round(self.kp.get("brain", 0.0) * self.kp_uu_brain, 3),
            "PS_brain_in_mL_per_min": round(self.ps_brain_in * 60, 4),
            "CLint_hepatic_mL_per_min": round(self.clint_hepatic * 60, 3),
            "CL_renal_mL_per_min": round(self.cl_renal * 60, 4),
            "CL_systemic_mL_per_min_per_kg": round(
                self.systemic_clearance_ml_min_kg(), 3),
            "ka_per_h": round(self.ka * 3600, 3),
            "fraction_absorbed_oral": round(self.f_abs, 3),
            "provenance": self.provenance,
        }


def derive_disposition(cmp: Compound, *, measured_fu: float | None = None,
                       measured_clint_ml_min: float | None = None,
                       measured_kp_uu: float | None = None,
                       bw_kg: float = 0.25) -> DispositionParameters:
    d = cmp.desc
    logp = cmp.logp
    fn = fraction_neutral(d)
    prov: dict[str, str] = {}
    C = DISPOSITION_COEFFS
    prov["coefficients"] = DISPOSITION_SOURCE["origin"]

    # --- plasma protein binding -----------------------------------------
    if measured_fu is not None:
        fu = float(np.clip(measured_fu, 1e-4, 1.0))
        prov["fu_plasma"] = "measured"
    else:
        # Austin-type lipophilicity relationship; acids bind albumin harder
        logd = cmp.logd74
        acidic = d.strongest_acid_pka is not None and d.strongest_acid_pka < 7.0
        slope, icpt = ((C["fu_slope_acid"], C["fu_icpt_acid"]) if acidic
                       else (C["fu_slope_base"], C["fu_icpt_base"]))
        log_ratio = icpt - slope * logd           # log10(fu/(1-fu))
        fu = 1.0 / (1.0 + 10 ** (-log_ratio))
        fu = float(np.clip(fu, 5e-4, 1.0))
        prov["fu_plasma"] = "derived:lipophilicity_prior"

    # --- tissue partitioning (Poulin-Theil) ------------------------------
    pow_ = 10.0 ** logp
    kp: dict[str, float] = {}
    fu_tissue: dict[str, float] = {}
    nl_p, np_p, w_p = TISSUE_COMPOSITION["plasma"]
    denom_plasma = (nl_p + 0.3 * np_p) * pow_ + (w_p + 0.7 * np_p)
    for t in PERFUSED:
        nl, nph, w = TISSUE_COMPOSITION[t]
        # neutral-species partitioning plus water fraction
        num = (nl + 0.3 * nph) * pow_ + (w + 0.7 * nph)
        kp_t = (num / max(denom_plasma, 1e-9)) * fu * C["kp_scale"]
        # basic drugs additionally bind acidic phospholipids in tissue
        if d.strongest_base_pka and d.strongest_base_pka > 7.0:
            fi = fraction_ionised_base(d.strongest_base_pka, 7.0)
            kp_t *= 1.0 + C["kp_ap_coeff"] * fi * (
                10 ** (C["kp_ap_logp_exp"] * max(logp, 0.0)))
        kp[t] = float(np.clip(kp_t, 0.02, 250.0))
        fu_tissue[t] = float(np.clip(fu / max(kp[t], 1e-6), 1e-5, 1.0))
    prov["Kp"] = "derived:Poulin-Theil"

    # --- blood:plasma ratio ---------------------------------------------
    bp = 0.8 + 0.25 * max(min(logp, 5.0), 0.0) / 5.0
    if d.strongest_base_pka and d.strongest_base_pka > 8.0:
        bp += 0.25
    bp = float(np.clip(bp, 0.5, 2.0))
    prov["blood_plasma_ratio"] = "derived:lipophilicity_prior"

    # --- blood-brain barrier --------------------------------------------
    if measured_kp_uu is not None:
        kpuu = float(np.clip(measured_kp_uu, 1e-4, 10.0))
        prov["Kp_uu_brain"] = "measured"
    else:
        # Unbound brain-to-plasma partitioning.  Driven by polar surface and
        # hydrogen-bond donor count (the dominant passive-permeability terms),
        # modest lipophilicity credit, and a penalty for being a permanently
        # protonated base.  Known limitation: active efflux liability is not
        # structurally recognised, so established P-gp substrates are
        # over-predicted; the kpuu_scale prior carries that spread.
        f_ion = 0.0
        if d.strongest_base_pka and d.strongest_base_pka > 8.5:
            f_ion = fraction_ionised_base(d.strongest_base_pka, 7.4)
        z = (
            C["kpuu_icpt"]
            + C["kpuu_tpsa"] * d.tpsa
            + C["kpuu_hbd"] * d.hbd
            + C["kpuu_logp"] * min(cmp.logp, 4.0)
            + C["kpuu_ion"] * f_ion
            + C["kpuu_hba"] * d.hba
            + C["kpuu_mw100"] * (d.mw / 100.0)
        )
        kpuu = float(np.clip(10 ** z, 5e-3, 1.5))
        prov["Kp_uu_brain"] = "derived:physicochemical_prior"
    q_brain = cardiac_output(bw_kg) * Q_FRACTION["brain"]
    # Passive influx permeability, independent of the steady-state gradient:
    # how *fast* the barrier equilibrates.  Kp,uu sets the asymmetry, i.e. how
    # far from unity the gradient settles, and is carried by PS_out.
    kappa = float(np.clip(10 ** (0.50 * cmp.logd74 - 0.015 * d.tpsa + 0.30), 0.02, 20.0))
    ps_brain_in = kappa * q_brain
    ps_brain_out = ps_brain_in / max(kpuu, 1e-4)
    prov["PS_brain"] = "derived:permeability_prior"

    # --- hepatic intrinsic clearance ------------------------------------
    if measured_clint_ml_min is not None:
        clint = measured_clint_ml_min / 60.0
        prov["CLint_hepatic"] = "measured"
    else:
        # lipophilicity-driven prior for microsomal turnover, scaled to the
        # whole rat liver.  Explicitly the weakest parameter in the model.
        log_clint_ul_min_mg = (C["clint_logp"] * cmp.logp + C["clint_icpt"]
                               + C["clint_tpsa"] * d.tpsa)
        clint_ul_min_mg = float(np.clip(10 ** log_clint_ul_min_mg, 0.3, 3000.0))
        mg_microsomal_protein_per_g_liver = 45.0
        liver_g = V_FRACTION["liver"] * bw_kg * 1000.0
        clint = clint_ul_min_mg * mg_microsomal_protein_per_g_liver * liver_g * 1e-3 / 60.0
        prov["CLint_hepatic"] = "assumed:lipophilicity_prior(3x_spread)"

    # --- renal clearance -------------------------------------------------
    gfr = 0.0110 * bw_kg * 1000.0 / 60.0     # mL/s, from 1.1 mL/min per 100 g
    cl_renal = fu * gfr
    if cmp.logp > 3.0:
        cl_renal *= 0.35                      # tubular reabsorption of lipophiles
    prov["CL_renal"] = "derived:fu_times_GFR"

    # --- oral absorption -------------------------------------------------
    # Caco-2-like permeability surrogate -> first-order ka
    z = 0.40 * cmp.logd74 - 0.015 * d.tpsa - 0.35 * d.hbd + 0.9
    ka = float(np.clip(10 ** z, 0.05, 6.0)) / 3600.0
    f_abs = float(np.clip(1.0 / (1.0 + 10 ** (-(0.6 * cmp.logd74 - 0.012 * d.tpsa + 1.2))),
                          0.05, 1.0))
    prov["ka"] = "derived:permeability_prior"

    return DispositionParameters(
        fu_plasma=fu, blood_plasma_ratio=bp, kp=kp, kp_uu_brain=kpuu,
        ps_brain_in=ps_brain_in, ps_brain_out=ps_brain_out,
        clint_hepatic=clint, cl_renal=cl_renal,
        ka=ka, f_abs=f_abs, fu_tissue=fu_tissue, provenance=prov,
    )


def cardiac_output(bw_kg: float = 0.25) -> float:
    """Rat cardiac output in mL/s (allometric, 296 mL/min/kg at 0.25 kg)."""
    return 296.0 * bw_kg * (bw_kg / 0.25) ** -0.25 / 60.0


class PharmacokineticsEngine(BaseEngine):
    """Perfusion-limited PBPK with a permeability-limited brain."""

    name = "pharmacokinetics"
    order = 20
    #: ticks only to apply scheduled boluses and infusion increments
    tick_hz = 0.5

    def __init__(self, compound: Compound | None = None,
                 disposition: DispositionParameters | None = None,
                 doses: list[Dose] | None = None, bw_kg: float = 0.25,
                 metabolite_fraction: float = 1.0,
                 metabolite_cl_ml_min: float = 2.0):
        self.compound = compound
        self.disp = disposition
        self.doses = list(doses or [])
        self.bw = bw_kg
        self.metabolite_fraction = metabolite_fraction
        self.metabolite_cl = metabolite_cl_ml_min / 60.0
        self.V = {k: v * bw_kg * 1000.0 for k, v in V_FRACTION.items()}
        self.V["brain_vascular"] = 0.03 * self.V["brain"]
        self.V["brain"] = 0.97 * self.V["brain"]
        self.CO = cardiac_output(bw_kg)
        self.Q = {k: v * self.CO for k, v in Q_FRACTION.items()}
        self.params = ParamSet(
            "pk.v1",
            {
                "cardiac_output": Param(self.CO * 60, "mL/min", Evidence.MEASURED,
                                        "rat cardiac output, 296 mL/min/kg", cv=0.15),
                "clint_scale": Param(1.0, "x", Evidence.ASSUMED,
                                     "multiplier on predicted hepatic CLint",
                                     cv=1.0, lower=0.05, upper=20.0,
                                     note="3-fold spread reflects the prior's real error"),
                "kpuu_scale": Param(1.0, "x", Evidence.ASSUMED,
                                    "multiplier on predicted brain Kp,uu",
                                    cv=0.6, lower=0.05, upper=10.0),
                "fu_scale": Param(1.0, "x", Evidence.ASSUMED,
                                  "multiplier on predicted plasma fu",
                                  cv=0.35, lower=0.1, upper=5.0),
                "ka_scale": Param(1.0, "x", Evidence.ASSUMED,
                                  "multiplier on absorption rate", cv=0.5,
                                  lower=0.05, upper=10.0),
            },
        )
        self._scaled: dict[str, float] = {}

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("pk.amount", COMPARTMENTS, units="nmol", scale=1e3, lower=0.0)
        layout.add("pk.administered", ["total"], units="nmol", scale=1e3, lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        b = layout.block("pk.amount")
        self._i_brain = b.start + list(COMPARTMENTS).index("brain")
        self._i_plasma = b.start + list(COMPARTMENTS).index("plasma")
        self._i_met = b.start + list(COMPARTMENTS).index("metabolite_plasma")

    def unbound_from_y(self, y) -> tuple[float, float]:
        """(unbound brain, unbound plasma) in uM, read straight from the state.

        Downstream engines call this inside the solver's right-hand side, so
        receptor occupancy tracks exposure continuously instead of stepping at
        a tick boundary.
        """
        if self.compound is None or self.disp is None:
            return 0.0, 0.0
        fu = self._scaled.get("fu", self.disp.fu_plasma)
        fu_brain = self.disp.fu_tissue.get("brain", fu)
        cu_brain = y[self._i_brain] / self.V["brain"] * fu_brain
        cu_plasma = y[self._i_plasma] / self.V["plasma"] * fu
        return float(cu_brain), float(cu_plasma)

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        state.set("pk.amount", 0.0)
        state.set("pk.administered", 0.0)
        if self.compound is None:
            return
        th = self.theta(ctx)
        self._scaled = {
            "clint": self.disp.clint_hepatic * th["clint_scale"],
            "fu": float(np.clip(self.disp.fu_plasma * th["fu_scale"], 1e-4, 1.0)),
            "ps_in": self.disp.ps_brain_in,
            "ps_out": self.disp.ps_brain_out / th["kpuu_scale"],
            "kpuu": self.disp.kp_uu_brain * th["kpuu_scale"],
            "ka": self.disp.ka * th["ka_scale"],
        }
        # instantaneous boluses at t=0 are placed directly
        for dose in self.doses:
            if dose.t_start <= 0.0 and dose.duration <= 0.0:
                self._deposit(state, dose)
        self.explain(
            ctx,
            f"{self.compound.name} disposition parameters derived from structure",
            quantities={
                "fu_plasma": self._scaled["fu"],
                "Kp_uu_brain": self.disp.kp_uu_brain,
                "CLint_hepatic_mL_min": self.disp.clint_hepatic * 60 * th["clint_scale"],
                "CL_renal_mL_min": self.disp.cl_renal * 60,
                "Kp_brain": self.disp.kp.get("brain"),
            },
            evidence=Evidence.DERIVED,
            confidence=Confidence.MODERATE,
        )

    def _deposit(self, state: OrganismState, dose: Dose) -> None:
        route = dose.route
        amt = dose.amount_nmol
        if route == "iv":
            target = "plasma"
        elif route == "po":
            target = "gut_lumen"
            amt *= self.disp.f_abs if self.disp else 1.0
        elif route in ("ip", "sc"):
            target = "gut_lumen"       # absorbed via a first-order depot
        elif route == "icv":
            target = "brain"
        else:
            target = "plasma"
        b = state.layout.block("pk.amount")
        i = b.start + list(COMPARTMENTS).index(target)
        state.y[i] += amt
        j = state.layout.block("pk.administered").start
        state.y[j] += dose.amount_nmol

    # ---- derivatives ----------------------------------------------------
    def rhs(self, t, y, dy, state, ctx) -> None:
        if self.compound is None or self.disp is None:
            return
        b = state.layout.block("pk.amount")
        A = y[b.slice]
        idx = {c: i for i, c in enumerate(COMPARTMENTS)}
        d = np.zeros(len(COMPARTMENTS))

        fu = self._scaled.get("fu", self.disp.fu_plasma)
        ka = self._scaled.get("ka", self.disp.ka)
        clint = self._scaled.get("clint", self.disp.clint_hepatic)
        ps_in = self._scaled.get("ps_in", self.disp.ps_brain_in)
        ps_out = self._scaled.get("ps_out", self.disp.ps_brain_out)
        bp = self.disp.blood_plasma_ratio

        V = self.V
        Q = self.Q
        c_plasma = A[idx["plasma"]] / V["plasma"]
        c_blood = c_plasma * bp

        # absorption from the depot
        flux_abs = ka * A[idx["gut_lumen"]]
        d[idx["gut_lumen"]] -= flux_abs
        d[idx["gut"]] += flux_abs
        d[idx["absorbed_total"]] += flux_abs

        # ---- perfusion-limited tissues (venous equilibrium) -------------
        # Arterial outflow CO*c_blood is partitioned by Q_FRACTION, which sums
        # to exactly 1, so systemic mass balance closes by construction.
        venous_in = 0.0
        for tis in ("heart", "kidney", "muscle", "fat", "rest"):
            c_out = (A[idx[tis]] / V[tis]) / max(self.disp.kp[tis] / bp, 1e-6)
            d[idx[tis]] += Q[tis] * (c_blood - c_out)
            venous_in += Q[tis] * c_out

        # gut drains into the portal vein, not the systemic circulation
        c_gut_out = (A[idx["gut"]] / V["gut"]) / max(self.disp.kp["gut"] / bp, 1e-6)
        d[idx["gut"]] += Q["gut"] * (c_blood - c_gut_out)

        # liver receives hepatic artery plus portal vein
        q_liver_in = Q["liver_arterial"] + Q["gut"]
        c_liver_out = (A[idx["liver"]] / V["liver"]) / max(self.disp.kp["liver"] / bp, 1e-6)
        d[idx["liver"]] += (
            Q["liver_arterial"] * c_blood + Q["gut"] * c_gut_out
            - q_liver_in * c_liver_out
        )
        venous_in += q_liver_in * c_liver_out

        # ---- brain: perfusion into a vascular space, then permeability ----
        # Unbound influx and efflux are separate fluxes; their ratio is Kp,uu,
        # so an efflux-transported compound settles below plasma unbound even
        # though passive permeability is high.
        c_bv = A[idx["brain_vascular"]] / V["brain_vascular"]
        cu_vasc = c_bv * fu / bp
        fu_brain = self.disp.fu_tissue.get("brain", fu)
        cu_brain = (A[idx["brain"]] / V["brain"]) * fu_brain
        perm = ps_in * cu_vasc - ps_out * cu_brain
        d[idx["brain_vascular"]] += Q["brain"] * (c_blood - c_bv) - perm
        d[idx["brain"]] += perm
        venous_in += Q["brain"] * c_bv

        # ---- arterial supply is drawn from the central plasma pool --------
        d[idx["plasma"]] += venous_in - self.CO * c_blood

        # hepatic metabolism, well-stirred, on unbound liver concentration
        fu_liver = self.disp.fu_tissue.get("liver", fu)
        cl_hep_flux = clint * (A[idx["liver"]] / V["liver"]) * fu_liver
        d[idx["liver"]] -= cl_hep_flux
        d[idx["cleared_hepatic"]] += cl_hep_flux

        # renal elimination from plasma
        cl_ren_flux = self.disp.cl_renal * c_plasma
        d[idx["plasma"]] -= cl_ren_flux
        d[idx["cleared_renal"]] += cl_ren_flux

        # metabolite formation and its own elimination
        met_in = self.metabolite_fraction * cl_hep_flux
        c_met = A[idx["metabolite_plasma"]] / (V["plasma"] + V["rest"])
        met_out = self.metabolite_cl * c_met
        d[idx["metabolite_plasma"]] += met_in - met_out
        d[idx["metabolite_cleared"]] += met_out

        dy[b.slice] += d

    # ---- dosing events --------------------------------------------------
    def apply_doses(self, state: OrganismState, t: float, dt: float) -> None:
        for dose in self.doses:
            if dose.duration > 0.0:
                if dose.t_start <= t < dose.t_start + dose.duration:
                    frac = dt / dose.duration
                    self._deposit_fraction(state, dose, frac)
            elif dose.t_start > 0.0 and abs(t - dose.t_start) < dt / 2:
                self._deposit(state, dose)

    def _deposit_fraction(self, state: OrganismState, dose: Dose, frac: float) -> None:
        sub = Dose(dose.amount_nmol * frac, route=dose.route)
        self._deposit(state, sub)

    def tick(self, t, dt, state, ctx) -> None:
        if self.compound is None:
            return
        self.apply_doses(state, t, dt)
        ctx.emit("drug.unbound_brain_uM", self.unbound_brain_uM(state))
        ctx.emit("drug.unbound_plasma_uM", self.unbound_plasma_uM(state))
        ctx.emit("drug.metabolite_plasma_uM",
                 state.at("pk.amount", "metabolite_plasma")
                 / (self.V["plasma"] + self.V["rest"]))

    # ---- readouts -------------------------------------------------------
    def concentrations(self, state: OrganismState) -> dict[str, float]:
        """Total concentrations in uM (nmol/mL)."""
        A = state.named("pk.amount")
        out = {}
        for c in ("plasma", "liver", "brain", "heart", "kidney", "muscle", "fat", "gut"):
            v = self.V.get(c, 1.0)
            out[c] = A[c] / v
        out["brain_vascular"] = A["brain_vascular"] / self.V["brain_vascular"]
        return out

    def unbound_brain_uM(self, state: OrganismState) -> float:
        if self.disp is None:
            return 0.0
        c_brain_total = state.at("pk.amount", "brain") / self.V["brain"]
        fu_brain = self.disp.fu_tissue.get(
            "brain", self._scaled.get("fu", self.disp.fu_plasma)
        )
        return c_brain_total * fu_brain

    def unbound_plasma_uM(self, state: OrganismState) -> float:
        fu = self._scaled.get("fu", self.disp.fu_plasma if self.disp else 1.0)
        return state.at("pk.amount", "plasma") / self.V["plasma"] * fu

    def mass_balance_error(self, state: OrganismState) -> float:
        A = state.named("pk.amount")
        body = sum(
            A[c] for c in COMPARTMENTS
            if c not in ("absorbed_total", "metabolite_plasma", "metabolite_cleared")
        )
        # metabolite mass is tracked separately; parent mass must be conserved
        given = state.scalar("pk.administered")
        if given <= 0:
            return abs(body)
        return (body - given) / given
