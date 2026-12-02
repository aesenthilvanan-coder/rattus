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

from ..chem import (Compound, carboxylic_ester_groups, efflux_ratio,
                    fraction_ionised_base, fraction_neutral)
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
    # Plasma protein binding:
    #
    #   log10(fu/(1-fu)) = icpt - slope_logd * logD(7.4) - slope_logp * logP
    #
    # Two lipophilicity slopes per ionisation class, of which the calibration
    # installs at most one: which of the two scales a class binds on is a
    # question about the binding protein, and it is decided by
    # leave-one-compound-out error rather than assumed.
    #
    # It matters because the two scales differ by orders of magnitude for an
    # ionised compound.  Albumin binds the *anion* of an acidic drug, so for
    # an acid with a pKa of four the distribution coefficient at pH 7.4 sits
    # three log units below the partition coefficient and carries almost no
    # information about how hard it binds.  Alpha-1-acid glycoprotein binds
    # the *cation* of a basic drug, which is the same argument with the sign
    # reversed, and on this corpus's thirteen basic compounds the partition
    # coefficient does generalise better: leave-one-out 0.536 against 0.596
    # log-odds units, with fluoxetine -- whose measured unbound fraction is
    # 0.015 -- moving from a held-out prediction of 0.156 to 0.044.
    #
    # The shipped prior is the single logD relationship the platform started
    # with, so a checkout with no calibration file behaves as it did.
    "fu_icpt_base": 0.65,
    "fu_slope_base": 0.60,
    "fu_slope_base_logp": 0.0,
    "fu_icpt_acid": 0.20,
    "fu_slope_acid": 0.75,
    "fu_slope_acid_logp": 0.0,
    # tissue partitioning: a global scale, and the acidic-phospholipid term
    # that lets a protonated base accumulate in tissue above its neutral
    # partitioning
    "kp_scale": 1.0,
    # Tubular reabsorption strength, fitted against the only two compounds
    # whose RENAL clearance can be isolated from a measured fraction excreted
    # unchanged and a measured total clearance: amphetamine (fe 0.13 x CL 40 =
    # 5.2 mL/min/kg) and methylphenidate (fe <0.01 x CL 111.5 = 0.56).  They
    # ask for 1.10 and 2.75 respectively; 1.7 is between them and leaves both
    # within 1.5x.  Two observations determine this weakly, and what would
    # determine it properly is a measured renal clearance, which the
    # literature pass could not find for any compound in this corpus.
    "renal_reabs_coeff": 1.7,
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
    # active efflux: log10 Kp,uu lost at a P-gp liability score of one.  Zero
    # in the shipped prior -- the passive model is what the platform shipped
    # with -- and negative once calibration finds that the term improves the
    # leave-one-compound-out error.  See ``chem.pgp_efflux_score``.
    "kpuu_pgp": 0.0,
    # hepatic intrinsic clearance: log10(uL/min/mg microsomal protein)
    "clint_icpt": 0.90,
    "clint_logp": 0.45,
    "clint_tpsa": -0.008,
    # Class offset for carboxylic acids in the intrinsic-clearance prior; zero
    # until the calibration installs one, so the shipped prior is unchanged
    # for every compound unless leave-one-out says the term belongs.
    "clint_acid": 0.0,
}

#: Coefficients that did not exist when the calibration file format was first
#: written, and whose prior value switches the mechanism off.  A fit file that
#: lacks them is usable; see ``load_fitted``.
_COEFFS_ADDED_AFTER_V1: frozenset[str] = frozenset({
    "kpuu_pgp", "fu_slope_base_logp", "fu_slope_acid_logp"})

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
    # A coefficient introduced after a calibration file was written cannot be
    # in it.  Those named here fall back to their prior, which is a no-op by
    # construction (the mechanism is switched off), and the fallback is
    # recorded in the parameter audit rather than passed over in silence.  Any
    # other missing coefficient is still an error, because substituting a
    # prior for a relationship the file does fit would mix two fits.
    fell_back = [k for k in missing if k in _COEFFS_ADDED_AFTER_V1]
    missing = [k for k in missing if k not in _COEFFS_ADDED_AFTER_V1]
    if missing:
        raise ValueError(
            f"{p}: calibration file is missing coefficients {missing}; a "
            "partial override would mix a fitted relationship with a prior one")
    DISPOSITION_COEFFS.update({
        k: float(coeffs[k]) if k in coeffs else DISPOSITION_DEFAULTS[k]
        for k in DISPOSITION_DEFAULTS})
    DISPOSITION_SOURCE.update({
        "origin": f"fitted, {p.name}" + (
            f" (predates {', '.join(sorted(fell_back))}; prior kept for "
            "those, so that mechanism is off)" if fell_back else ""),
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
    # Two depots, not one.  An intraperitoneal dose used to be put into
    # `gut_lumen` and absorbed with the oral rate constant, which is the wrong
    # barrier: see `parenteral_ka`.  A separate depot lets each route carry its
    # own absorption rate while both still drain into the portal circulation,
    # so hepatic first pass continues to apply to both.
    "gut_lumen", "parenteral_depot",
    "gut", "liver", "plasma", "brain_vascular", "brain",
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


#: How much faster a drug crosses the peritoneal mesothelium than the
#: intestinal epithelium, as a ratio of permeability-surface products.
#:
#: The peritoneum is a single layer of mesothelial cells over a richly
#: vascularised serosa, with no mucus layer, no tight-junction barrier of the
#: enterocyte kind, no efflux at the apical membrane and no transit: an
#: injected bolus is in contact with the whole surface immediately.  Published
#: rat absorption half-lives bear the difference out -- minutes by the
#: intraperitoneal route against tens of minutes to hours by mouth for the same
#: small molecules -- and a factor of around twenty is the middle of that
#: range.  It is a ratio of surfaces and barriers, not a number chosen to match
#: any endpoint this model is scored on.
IP_ABSORPTION_ADVANTAGE = 20.0

#: The same ratio for the subcutaneous route.  Subcutis is a diffusion-limited
#: depot in poorly perfused tissue, so it is faster than the gut but far slower
#: than the peritoneum, and for anything hydrophilic the limit is perfusion of
#: the depot rather than permeability.
SC_ABSORPTION_ADVANTAGE = 4.0

#: Fastest absorption each depot route can show, 1/s.  Beyond this the step is
#: no longer membrane-limited but limited by perfusion of the depot itself, so
#: a more permeable molecule cannot be absorbed any faster.  The two limits
#: differ because the depots differ: the peritoneal serosa is richly
#: vascularised and a freely permeable small molecule leaves it with a
#: half-life of about ninety seconds, whereas subcutis is among the more poorly
#: perfused tissues in the body and cannot clear a depot faster than minutes
#: however permeable the molecule is.  Without the second limit the two routes
#: collapse onto each other for every lipophilic compound, which would make
#: them indistinguishable in exactly the regime where they are not.
DEPOT_PERFUSION_LIMIT_PER_S = {
    # Unchanged at ninety seconds, and the attempt to calibrate it against
    # measured times to peak is written up here because the attempt is the
    # result.
    #
    # The model's plasma peak is early: 7.0 min against a measured 15 for
    # amphetamine and 6.0 against 20 for morphine (`pk.tmax_plasma`).  Slowing
    # this cap does fix that -- at 15 min the two come out at 14.7 and 15.3,
    # the Cmax rows with a primary citation improve from 6.44x to about 2.4x,
    # and their spread narrows from 0.611 to 0.44 log10.  Three measured
    # quantities moving together is usually the signature of a parameter that
    # was simply wrong.
    #
    # It is not, for two reasons that only showed up when the change was
    # checked against things other than the rows it was aimed at.
    #
    # FIRST, 15 min is SLOWER THAN THE SUBCUTANEOUS CAP of 8 min, and the
    # peritoneum cannot be slower than subcutis: it is a single mesothelial
    # layer over richly vascularised serosa, against a diffusion-limited
    # depot in one of the body's more poorly perfused tissues.  An invariant
    # test asserts that ordering, it failed, and it was right to.
    #
    # SECOND, and this is the part worth keeping: absorption is not what the
    # time to peak is short by.  Solving tmax = ln(ka/ke)/(ka-ke) for the ka
    # that would put the peak at the measured time, using the MODEL'S OWN
    # elimination rate, gives an absorption half-life of 3.3 min for
    # amphetamine and 4.8 for morphine -- FASTER than the 7.4 min these
    # compounds already have, not slower.  A one-compartment animal with this
    # model's clearance and volume would peak at the measured time with the
    # absorption the model already uses.  The simulation peaks early anyway
    # because its plasma peak is shaped by distribution out of the central
    # pool, so fifteen minutes of absorption was buying a correct tmax by
    # cancelling a distribution error against an absorption one -- the same
    # trick this project has caught twice elsewhere, and the reason the two
    # `pk.tmax_plasma` rows are kept as a TEST rather than converted into
    # training data for this constant.
    #
    # What to revisit instead: how fast drug leaves the central compartment
    # in the first few minutes, which is the mixing and distribution
    # behaviour, not the depot.
    "ip": 0.0077,      # t1/2 = 90 s
    "sc": 0.0014,      # t1/2 = 8 min
}


#: Fraction of an absorbed depot dose that drains into the *portal* vein, and
#: so passes the liver before reaching the rest of the body.
#:
#: This is anatomy and not a fitted number.  The visceral peritoneum -- the
#: sheet over gut, mesentery and omentum -- drains portally, but the parietal
#: peritoneum lining the abdominal wall and diaphragm drains into lumbar,
#: intercostal and internal thoracic veins, and the diaphragmatic lymphatics
#: carry a further share to the thoracic duct.  Both of those reach the
#: systemic circulation without seeing the liver, and the parietal sheet is
#: about a third of the peritoneal surface in a rat.
#:
#: Sending the whole dose portally is what the first version of this did, and
#: it is not a small error: with the shipped intrinsic clearance it gives
#: amphetamine an intraperitoneal bioavailability of 8.8% and caffeine 16%,
#: against the high availability both actually show, and it was the reason the
#: simulated unbound brain concentration sat about eightfold below what the
#: model's own volume and clearance imply.
#:
#: Subcutis is not peritoneum and has no portal drainage at all: a
#: subcutaneous dose reaches the systemic veins directly, so none of it is
#: subject to hepatic first pass.  Routing it through the liver was simply
#: wrong.
DEPOT_PORTAL_FRACTION = {
    "ip": 0.67,
    "sc": 0.0,
}


def parenteral_ka(ka_oral: float, route: str) -> float:
    """Absorption rate constant for a depot route, from the oral one.

    Intraperitoneal dosing used to reuse ``ka``, the oral constant, which is a
    mechanism error with large consequences rather than an approximation.  For
    amphetamine that constant is 0.28 per hour -- a two-and-a-half-hour
    absorption half-life -- so at fifteen simulated minutes less than seven per
    cent of an intraperitoneal dose had been absorbed, unbound brain
    concentration came out near ten nanomolar against a dissociation constant
    of 1.6 micromolar, dopamine transporter occupancy was under one per cent,
    and a releasing dose of amphetamine therefore moved striatal dopamine less
    than a blocking dose of cocaine.  The ordering of two mechanisms was
    inverted by an absorption constant belonging to a different barrier.

    Intraperitoneal is the dominant route in the rat literature, so this is
    also the route most of the corpus depends on.  The rate is scaled by the
    ratio of permeability-surface products between the two barriers and then
    capped, because once the membrane stops being the obstacle the depot's own
    perfusion is, and no molecule crosses faster than blood carries it away.

    Both the advantage and the cap are physiology.  Neither was fitted, and in
    particular neither was chosen against any transmitter or behavioural
    endpoint this model is scored on.
    """
    advantage = {"ip": IP_ABSORPTION_ADVANTAGE,
                 "sc": SC_ABSORPTION_ADVANTAGE}.get(route)
    if advantage is None:
        return ka_oral
    return float(min(ka_oral * advantage, DEPOT_PERFUSION_LIMIT_PER_S[route]))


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
    ka: float                  # 1/s absorption rate constant, oral
    f_abs: float               # fraction of an oral dose absorbed
    #: Absorption rate constants for the parenteral depot routes, 1/s.  These
    #: are not the oral constant: see :func:`parenteral_ka` for why borrowing
    #: it understates an intraperitoneal dose by more than an order of
    #: magnitude over the first quarter of an hour.
    ka_ip: float = 0.0
    ka_sc: float = 0.0
    #: First-order hydrolysis rate constant in BLOOD, 1/s, applied to the
    #: central pool only.  Zero unless a measured rat blood or plasma
    #: hydrolysis rate was supplied for the compound.
    #:
    #: This is the model's only elimination route outside the liver and the
    #: kidney, and it exists because a measured rat clearance can be several
    #: times hepatic blood flow, which no hepatic term can reach however large
    #: its intrinsic clearance: at the flow limit the liver cannot clear what
    #: is not delivered to it.  Rat plasma carries carboxylesterase activity
    #: about eighty times the human level (Rudakova et al. 2011), so for a
    #: carboxylesterase substrate the blood itself is an eliminating organ --
    #: clevidipine's in vitro half-life in rat blood is 0.6 min, which alone
    #: is a clearance above hepatic blood flow.
    #:
    #: **It is applied to the central compartment and NOT to the tissues, and
    #: that restriction is the whole lesson of parameterising it.** The first
    #: version of this route applied the rate everywhere the drug was, which
    #: looked like the more mechanistic choice -- an esterase is not an organ.
    #: But every measured rate available is a BLOOD or PLASMA rate, and the
    #: drug in blood is a few per cent of the drug in the body, so applying a
    #: plasma-measured constant body-wide multiplies its clearance by
    #: Vss/V_blood: for cocaine, fifty-fold. Tissue hydrolysis is real and is
    #: probably what clears cocaine, but nothing retrieved measures its rate
    #: in the rat, so it is a NAMED ABSENCE here rather than a plasma number
    #: applied where it was not measured.
    k_hydrolysis: float = 0.0
    fu_tissue: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)
    #: Apparent P-glycoprotein efflux ratio applied to the passive Kp,uu.
    #: 1.0 means no efflux was attributed, which is the case for every
    #: compound when the efflux coefficient is at its prior, and for any
    #: compound whose Kp,uu was supplied as a measurement.
    efflux_ratio_brain: float = 1.0
    #: Passive Kp,uu before efflux, kept so the two can be reported apart.
    kp_uu_brain_passive: float = 0.0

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
        # Hydrolysis in blood: a rate constant times the volume it acts in,
        # which is the central pool and not the whole body -- see
        # `k_hydrolysis`.  It is not a flow, so it has no ceiling at hepatic
        # blood flow, but it is also not large unless the compound is rapidly
        # hydrolysed in blood specifically.
        cl_plasma += self.k_hydrolysis * V_FRACTION["plasma"] * bw_kg * 1000.0
        return cl_plasma * 60.0 / bw_kg

    def volume_of_distribution_ml(self, bw_kg: float = 0.25) -> float:
        """Steady-state distribution volume, mL, on a plasma basis.

        The sum of each perfused tissue's volume times its partition
        coefficient, plus plasma.  Kept here, next to the clearance it is
        needed by, rather than recomputed by every caller: the audit script
        and the twin reader each had their own copy and one of them divided by
        the wrong body weight.
        """
        total = V_FRACTION["plasma"] * bw_kg * 1000.0
        for t in PERFUSED:
            v = V_FRACTION[t] * bw_kg * 1000.0
            if t == "brain":
                v *= 0.97
            total += v * self.kp.get(t, 1.0)
        return total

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
            "k_hydrolysis_per_h": round(self.k_hydrolysis * 3600, 5),
            "CL_systemic_mL_per_min_per_kg": round(
                self.systemic_clearance_ml_min_kg(), 3),
            "ka_per_h": round(self.ka * 3600, 3),
            "fraction_absorbed_oral": round(self.f_abs, 3),
            "provenance": self.provenance,
        }


def derive_disposition(cmp: Compound, *, measured_fu: float | None = None,
                       measured_clint_ml_min: float | None = None,
                       measured_kp_uu: float | None = None,
                       measured_blood_hydrolysis_half_life_min: float | None = None,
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
        # Austin-type lipophilicity relationship; acids bind albumin harder.
        # Both lipophilicity scales appear, and the calibration decides which
        # one each class binds on by leaving the other's coefficient at zero.
        # Applying a coefficient on a different scale from the one it was
        # fitted against is the defect this replaced: the acid slope has
        # always been fitted against logP, for the stated reason that albumin
        # binds the anion, and was being applied to logD(7.4).
        logd = cmp.logd74
        acidic = d.strongest_acid_pka is not None and d.strongest_acid_pka < 7.0
        cls = "acid" if acidic else "base"
        log_ratio = (C[f"fu_icpt_{cls}"]
                     - C[f"fu_slope_{cls}"] * logd
                     - C[f"fu_slope_{cls}_logp"] * logp)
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
        # Basic drugs additionally bind acidic phospholipids in tissue, in
        # proportion to how much of the drug is actually protonated at
        # intracellular pH.  No pKa threshold: the ionised fraction is already
        # the physical quantity and it goes to zero on its own for a weak
        # base, whereas a cut-off makes two compounds a tenth of a pKa unit
        # apart get treated completely differently -- and shifts which
        # compounds qualify every time the pKa model is improved.
        if d.strongest_base_pka:
            fi = fraction_ionised_base(d.strongest_base_pka, 7.0)
            kp_t *= 1.0 + C["kp_ap_coeff"] * fi * (
                10 ** (C["kp_ap_logp_exp"] * max(logp, 0.0)))
        kp[t] = float(np.clip(kp_t, 0.02, 250.0))
        fu_tissue[t] = float(np.clip(fu / max(kp[t], 1e-6), 1e-5, 1.0))
    prov["Kp"] = "derived:Poulin-Theil"

    # --- blood:plasma ratio ---------------------------------------------
    bp = 0.8 + 0.25 * max(min(logp, 5.0), 0.0) / 5.0
    if d.strongest_base_pka:
        # a protonated base partitions into the erythrocyte, in proportion to
        # the protonated fraction rather than above a threshold pKa
        bp += 0.25 * fraction_ionised_base(d.strongest_base_pka, 7.4)
    bp = float(np.clip(bp, 0.5, 2.0))
    prov["blood_plasma_ratio"] = "derived:lipophilicity_prior"

    # --- blood-brain barrier --------------------------------------------
    efflux_ratio_brain = 1.0
    kpuu_passive = 0.0
    if measured_kp_uu is not None:
        kpuu = float(np.clip(measured_kp_uu, 1e-4, 10.0))
        kpuu_passive = kpuu
        prov["Kp_uu_brain"] = "measured"
    else:
        # Unbound brain-to-plasma partitioning, in two steps.  First the
        # passive gradient: polar surface and hydrogen-bond donor count (the
        # dominant passive-permeability terms), modest lipophilicity credit,
        # and a penalty for being a permanently protonated base.  Then active
        # efflux, as a transporter-recognition score times a calibrated log
        # efflux ratio, which divides the passive gradient.  The second step is
        # a no-op unless calibration has installed a non-zero ``kpuu_pgp``.
        f_ion = (fraction_ionised_base(d.strongest_base_pka, 7.4)
                 if d.strongest_base_pka else 0.0)
        z = (
            C["kpuu_icpt"]
            + C["kpuu_tpsa"] * d.tpsa
            + C["kpuu_hbd"] * d.hbd
            + C["kpuu_logp"] * min(cmp.logp, 4.0)
            + C["kpuu_ion"] * f_ion
            + C["kpuu_hba"] * d.hba
            + C["kpuu_mw100"] * (d.mw / 100.0)
        )
        kpuu_passive = float(np.clip(10 ** z, 5e-3, 1.5))
        efflux_ratio_brain = efflux_ratio(d, C["kpuu_pgp"])
        kpuu = float(np.clip(kpuu_passive / efflux_ratio_brain, 1e-4, 1.5))
        # a ratio within a few percent of unity is not an attributed
        # mechanism, and labelling it as one would read as a finding
        prov["Kp_uu_brain"] = (
            "derived:physicochemical_prior"
            if efflux_ratio_brain < 1.05 else
            f"derived:physicochemical_prior/efflux({efflux_ratio_brain:.1f}x)")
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
        # The acid term is a class offset, not a descriptor, and it is here
        # for the same reason the unbound-fraction fit has separate acid and
        # base branches: the two classes are handled by different enzymes.  A
        # carboxylic acid is largely conjugated -- glucuronidated, or
        # beta-oxidised -- rather than oxidised by cytochrome P450, and
        # microsomal turnover measured on a P450 substrate does not describe
        # it.  With acids in the corpus a single lipophilicity line had to
        # pass near gabapentin, which is barely metabolised at all, and
        # haloperidol, which is cleared at hepatic blood flow, and it served
        # neither.  Whether the offset earns its place is decided by
        # leave-one-out in `calibrate.fit_clint`, not here.
        acid = 1.0 if (d.strongest_acid_pka is not None
                       and d.strongest_acid_pka < 7.0) else 0.0
        log_clint_ul_min_mg = (C["clint_logp"] * cmp.logp + C["clint_icpt"]
                               + C["clint_tpsa"] * d.tpsa
                               + C["clint_acid"] * acid)
        clint_ul_min_mg = float(np.clip(10 ** log_clint_ul_min_mg, 0.3, 3000.0))
        mg_microsomal_protein_per_g_liver = 45.0
        liver_g = V_FRACTION["liver"] * bw_kg * 1000.0
        clint = clint_ul_min_mg * mg_microsomal_protein_per_g_liver * liver_g * 1e-3 / 60.0
        prov["CLint_hepatic"] = "assumed:lipophilicity_prior(3x_spread)"

    # --- renal clearance -------------------------------------------------
    # Filtration, then tubular REABSORPTION as a continuous function of
    # permeability.  It used to be a step: the filtered load was multiplied by
    # 0.35 if logP exceeded 3 and left alone otherwise, so two compounds a
    # hundredth of a log unit apart differed threefold, and caffeine -- logP
    # 0.71, freely permeable, barely excreted unchanged in any species -- was
    # given no reabsorption at all and a quarter of its predicted clearance
    # went out in the urine.  The same objection this project already made to
    # a pKa threshold in tissue partitioning: the physical quantity is
    # continuous and goes to zero on its own.
    #
    # Back-diffusion out of the tubule is passive permeation, so it is driven
    # by the same permeability surrogate the oral absorption rate uses, below.
    # The unreabsorbed fraction is 1 / (1 + c * P): it tends to 1 for a polar
    # molecule that cannot cross back, and towards 0 for a freely permeable
    # one, with no cut-off anywhere.
    gfr = 0.0110 * bw_kg * 1000.0 / 60.0     # mL/s, from 1.1 mL/min per 100 g
    perm = 10 ** (0.40 * cmp.logd74 - 0.015 * d.tpsa - 0.35 * d.hbd + 0.9)
    unreabsorbed = 1.0 / (1.0 + C["renal_reabs_coeff"] * perm)
    cl_renal = fu * gfr * unreabsorbed
    prov["CL_renal"] = (
        f"derived:fu_times_GFR_times_unreabsorbed({unreabsorbed:.3f})")

    # --- oral absorption -------------------------------------------------
    # Caco-2-like permeability surrogate -> first-order ka
    z = 0.40 * cmp.logd74 - 0.015 * d.tpsa - 0.35 * d.hbd + 0.9
    ka = float(np.clip(10 ** z, 0.05, 6.0)) / 3600.0
    f_abs = float(np.clip(1.0 / (1.0 + 10 ** (-(0.6 * cmp.logd74 - 0.012 * d.tpsa + 1.2))),
                          0.05, 1.0))
    prov["ka"] = "derived:permeability_prior"
    ka_ip = parenteral_ka(ka, "ip")
    ka_sc = parenteral_ka(ka, "sc")
    prov["ka_parenteral"] = "derived:serosal_area_and_perfusion_limit"

    # --- hydrolysis in blood, which is measured or absent ----------------
    # There is no structure-to-rate relationship here on purpose.  Ester
    # lability in rat blood spans FOUR ORDERS of magnitude between compounds
    # that look alike: clevidipine 0.6 min, aspirin 13 min, spironolactone
    # 12 min in plasma, cocaine over 5 HOURS -- and cocaine is the one with
    # the fastest systemic clearance of the four, because its hydrolysis
    # happens in tissue and not in blood.  A guessed rate here would be a
    # guess spanning four orders of magnitude on an elimination route.  So
    # the rate comes from a measurement or the route is off, and the
    # structural count below exists to make the second case VISIBLE rather
    # than silent: a compound with a hydrolysable ester and no measured rate
    # is a known missing elimination route, not a compound without one.
    esters = carboxylic_ester_groups(cmp.mol) if cmp.mol is not None else 0
    k_hyd = 0.0
    if measured_blood_hydrolysis_half_life_min:
        k_hyd = math.log(2.0) / (
            float(measured_blood_hydrolysis_half_life_min) * 60.0)
        prov["hydrolysis"] = (
            f"measured:blood_t_half_"
            f"{measured_blood_hydrolysis_half_life_min:g}_min"
            f"; {esters} ester group{'' if esters == 1 else 's'}")
    elif esters:
        prov["hydrolysis"] = (
            f"ABSENT: {esters} hydrolysable ester group"
            f"{'' if esters == 1 else 's'} but no measured hydrolysis rate, "
            "so this compound's extrahepatic clearance is not represented and "
            "its exposure is over-predicted by however much of its clearance "
            "is hydrolytic")
    else:
        prov["hydrolysis"] = "no hydrolysable ester group"

    return DispositionParameters(
        fu_plasma=fu, blood_plasma_ratio=bp, kp=kp, kp_uu_brain=kpuu,
        ps_brain_in=ps_brain_in, ps_brain_out=ps_brain_out,
        clint_hepatic=clint, cl_renal=cl_renal,
        ka=ka, f_abs=f_abs, ka_ip=ka_ip, ka_sc=ka_sc, k_hydrolysis=k_hyd,
        fu_tissue=fu_tissue, provenance=prov,
        efflux_ratio_brain=efflux_ratio_brain,
        kp_uu_brain_passive=kpuu_passive,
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
        # One rate per depot.  A simulation that mixes intraperitoneal and
        # subcutaneous dosing takes the slower of the two, which is the
        # conservative reading and is also the only case the single parenteral
        # depot cannot represent exactly; mixing them in one experiment is not
        # something the corpus does, and if it ever is the depot splits again.
        routes = {d.route for d in self.doses}
        depot_route = "sc" if "sc" in routes else "ip"
        if self.disp is None:
            self._ka_parenteral = 0.0
        else:
            self._ka_parenteral = (self.disp.ka_sc if depot_route == "sc"
                                   else self.disp.ka_ip)
        self._portal_fraction = DEPOT_PORTAL_FRACTION[depot_route]

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        # The scale sets this block's absolute solver tolerance
        # (``StateLayout.atol``: scale x 1e-6), so it has to be sized by the
        # SMALLEST compartment that matters, not by the dose.  It was 1e3 --
        # the characteristic amount of a whole-body compartment after a
        # 1 mg/kg dose -- which gave an absolute tolerance of 1e-3 nmol.  The
        # brain vascular space is three per cent of the brain, holds of order
        # 1e-5 nmol in a terminal phase, and has the whole cerebral blood flow
        # passing through it, so at that tolerance the integrator returned
        # small negative amounts for it, the bounds clamp deleted them, and
        # the deleted mass accumulated: a twelve-hour cocaine run lost 2.3e-5
        # of the dose and broke the exact mass-balance invariant 4203 times.
        # The leak was silent because it needs a compound that empties the
        # body far enough for a tiny compartment to ring around zero, and it
        # was found by adding a hydrolysis route that empties it faster.
        #
        # Measured, twelve hours of cocaine with an eleven-minute hydrolysis
        # half-life, which is the most demanding case in the corpus:
        #
        #   scale   atol      mass drift   invariant breaks   runtime
        #   1e3     1e-3      2.3e-5       4203               1.7 s
        #   1e0     1e-6      4.8e-9       16376              1.6 s
        #   1e-2    1e-8      4.7e-11      0                  1.7 s
        #   1e-3    1e-9      4.7e-12      0                  1.7 s
        #
        # 1e-2 is taken: an absolute tolerance of 1e-8 nmol is ten attomoles,
        # far below anything that can matter physically, it leaves fifty times
        # the margin under the invariant's own 1e-9 threshold, and it costs
        # nothing measurable.  Tightening further buys more margin and is
        # there if a longer run ever needs it.
        layout.add("pk.amount", COMPARTMENTS, units="nmol", scale=1e-2,
                   lower=0.0)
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
        elif route in ("ip", "sc"):
            # Its own depot, absorbed at the serosal rather than the enteral
            # rate.  Nothing is lost to the gut lumen or the gut wall, so no
            # `f_abs` applies; the drainage is portal, so hepatic first pass
            # still does.
            target = "parenteral_depot"
        elif route == "icv":
            target = "brain"
        else:
            target = "plasma"
        b = state.layout.block("pk.amount")
        i = b.start + list(COMPARTMENTS).index(target)
        if route == "po":
            # The fraction an oral dose does not absorb is *excreted*, not
            # deleted.  It used to be multiplied out of the deposited amount
            # while the full dose was still recorded as administered, so the
            # mass balance -- the one invariant in this package that is exact
            # by construction -- was out by exactly `1 - f_abs` on every oral
            # run, 31% for amphetamine.  An invariant that is wrong for one
            # route cannot catch a flux error in any of them, which is the
            # whole reason it is checked after every macro step.
            f_abs = self.disp.f_abs if self.disp else 1.0
            state.y[i] += amt * f_abs
            k = b.start + list(COMPARTMENTS).index("cleared_other")
            state.y[k] += amt * (1.0 - f_abs)
        else:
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

        # absorption from each depot at that route's own rate
        flux_abs = ka * A[idx["gut_lumen"]]
        d[idx["gut_lumen"]] -= flux_abs
        flux_par = self._ka_parenteral * A[idx["parenteral_depot"]]
        d[idx["parenteral_depot"]] -= flux_par
        # An oral dose is entirely portal.  A depot dose is split: see
        # DEPOT_PORTAL_FRACTION.  The systemic share arrives in plasma without
        # passing the liver, which is why it exists -- with the shipped
        # clearance, first pass removes nine tenths of a portal dose.
        portal = self._portal_fraction * flux_par
        d[idx["gut"]] += flux_abs + portal
        d[idx["plasma"]] += flux_par - portal
        d[idx["absorbed_total"]] += flux_abs + flux_par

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

        # hydrolysis, wherever the drug is.  An esterase is not an organ: rat
        # plasma and rat tissues both carry the activity, so the loss is
        # proportional to the amount present in each compartment and not to
        # any blood flow.  That is the whole point of the route -- a
        # flow-limited term cannot produce a clearance above hepatic blood
        # flow, and the measurement that demanded this route is four times it.
        # The depots are excluded: drug still in the peritoneal cavity has not
        # met the enzyme.
        k_hyd = self.disp.k_hydrolysis
        if k_hyd > 0.0:
            # the central pool and the brain's vascular space are blood; the
            # tissues are not, and a blood-measured rate does not belong in
            # them (see `DispositionParameters.k_hydrolysis`)
            hyd_total = 0.0
            for tis in ("plasma", "brain_vascular"):
                flux = k_hyd * A[idx[tis]]
                d[idx[tis]] -= flux
                hyd_total += flux
            d[idx["cleared_other"]] += hyd_total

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
