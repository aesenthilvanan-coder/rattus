"""R02/R03 boundary - receptor occupancy and transduction.

Three facts are kept apart here, because conflating them is the commonest way
a drug-effect model goes wrong:

* **occupancy** is a kinetic quantity.  It is integrated from kon/koff against
  the *unbound* local concentration, in competition with the endogenous
  agonist, so two drugs with identical KD but hundred-fold different koff
  behave differently while exposure is rising and falling.
* **stimulus** is occupancy times intrinsic efficacy (Black-Leff tau), summed
  over every ligand sharing the receptor, plus constitutive activity.
* **response** is a saturating function of stimulus.  An inverse agonist can
  therefore push signalling below baseline while a neutral antagonist can only
  remove the endogenous contribution.

Receptor reserve falls out of this: a high-tau agonist reaches a near-maximal
response at low occupancy, which is why occupancy alone is never reported as
the effect.

The engine reads local drug concentration and extracellular dopamine straight
out of the shared state vector, so occupancy is driven by the solver's own
instantaneous values rather than by a value latched at the last tick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.engine import BaseEngine, Context
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout
from ..data import reference as ref
from .molecular import Interaction

#: endogenous agonist for each target
ENDOGENOUS = {
    "D1": "dopamine", "D2": "dopamine", "D3": "dopamine",
    "5HT1A": "serotonin", "5HT2A": "serotonin",
    "DAT": "dopamine", "SERT": "serotonin", "NET": "norepinephrine",
    "M1": "acetylcholine", "H1": "histamine", "A1A": "norepinephrine",
    "A2A": "adenosine", "A1R": "adenosine",
}

#: pKi and Black-Leff tau of each endogenous agonist at its own receptor
ENDOGENOUS_PHARMACOLOGY = {
    ("dopamine", "D1"): (5.3, 12.0),
    ("dopamine", "D2"): (6.3, 12.0),
    ("dopamine", "D3"): (7.1, 12.0),
    ("dopamine", "DAT"): (6.1, 0.0),
    ("serotonin", "5HT1A"): (8.5, 12.0),
    ("serotonin", "5HT2A"): (7.0, 10.0),
    ("serotonin", "SERT"): (6.3, 0.0),
    ("norepinephrine", "A1A"): (6.0, 10.0),
    ("norepinephrine", "NET"): (6.5, 0.0),
    ("acetylcholine", "M1"): (5.0, 12.0),
    ("histamine", "H1"): (5.3, 12.0),
    ("adenosine", "A1R"): (7.0, 10.0),
    ("adenosine", "A2A"): (6.3, 10.0),
}

#: basal extracellular transmitter concentration in uM.  Dopamine and
#: serotonin entries are reference values used to define the baseline
#: response; during simulation both are read from the neural engine's state.
BASAL_TONE_uM = {
    ("serotonin", "default"): 0.0015,
    ("norepinephrine", "default"): 0.0020,
    ("acetylcholine", "default"): 0.0300,
    ("histamine", "default"): 0.0010,
    ("adenosine", "default"): 0.2000,
    ("dopamine", "dorsal_striatum"): 0.0100,
    ("dopamine", "nucleus_accumbens"): 0.0080,
    ("dopamine", "substantia_nigra"): 0.0060,
    ("dopamine", "vta"): 0.0060,
    ("dopamine", "prefrontal_cortex"): 0.0008,
    ("dopamine", "pituitary"): 0.0150,
    ("dopamine", "default"): 0.0060,
}

#: constitutive (agonist-independent) activity, as equivalent stimulus
CONSTITUTIVE = {"D1": 0.06, "D2": 0.10, "D3": 0.10, "5HT2A": 0.08,
                "5HT1A": 0.05, "M1": 0.04, "H1": 0.04, "A1A": 0.03,
                "A2A": 0.05, "A1R": 0.05}

@dataclass
class ReceptorSite:
    target: str
    site: str
    density_nM: float
    transduction: str
    key: str = ""

    def __post_init__(self) -> None:
        self.key = f"{self.target}@{self.site}"


class ReceptorEngine(BaseEngine):
    name = "receptor"
    order = 30
    tick_hz = 0.5
    #: the tick only republishes algebraic values and readouts
    mutates_state = False

    def __init__(self, interactions: list[Interaction] | None = None,
                 pk=None, sites: list[str] | None = None,
                 desensitisation: bool = True):
        self.interactions = {i.target: i for i in (interactions or [])}
        self.pk = pk
        self.desensitisation = desensitisation
        self.sites: list[ReceptorSite] = []
        for tgt, tg in ref.TARGETS.items():
            for site, dens in tg.density_nM.items():
                if sites and site not in sites:
                    continue
                self.sites.append(ReceptorSite(tgt, site, dens, tg.transduction))
        self.sites.sort(key=lambda s: s.key)
        self.index = {s.key: i for i, s in enumerate(self.sites)}
        n = len(self.sites)

        # ---- precomputed per-site arrays (the rhs touches only these) ----
        self.kon_d = np.zeros(n)
        self.koff_d = np.zeros(n)
        self.tau_d = np.zeros(n)
        self.rel_d = np.zeros(n)
        #: measured EC50 for releasing, in M, or zero where unmeasured
        self.rel_ec50 = np.zeros(n)
        self.has_drug = np.zeros(n, dtype=bool)
        self.tau_e = np.zeros(n)
        self.koff_e_unit = np.zeros(n)   # koff per unit kon
        self.has_endo = np.zeros(n, dtype=bool)
        self.const = np.zeros(n)
        self.tone_const = np.zeros(n)    # uM, used when the tone is static
        #: index of the transmitter pool supplying each population's agonist
        self.pool_idx = np.full(n, -1, dtype=int)
        self.in_brain = np.zeros(n, dtype=bool)
        self.is_gpcr = np.zeros(n, dtype=bool)
        self.is_transporter = np.zeros(n, dtype=bool)
        self.is_channel = np.zeros(n, dtype=bool)

        for i, s in enumerate(self.sites):
            self.const[i] = CONSTITUTIVE.get(s.target, 0.0)
            self.in_brain[i] = ref.SITE_TO_TISSUE.get(s.site, "plasma") == "brain"
            self.is_gpcr[i] = s.transduction in ("Gs", "Gi", "Gq")
            self.is_transporter[i] = s.transduction == "transporter"
            self.is_channel[i] = s.transduction == "channel"
            inter = self.interactions.get(s.target)
            if inter is not None:
                self.has_drug[i] = True
                self.kon_d[i] = inter.kon
                self.koff_d[i] = inter.koff
                self.tau_d[i] = inter.tau
                self.rel_d[i] = inter.releaser_efficacy
                self.rel_ec50[i] = inter.release_ec50_nM * 1e-9
            lig = ENDOGENOUS.get(s.target)
            if lig:
                pki, tau = ENDOGENOUS_PHARMACOLOGY.get((lig, s.target), (0.0, 0.0))
                if pki > 0:
                    self.has_endo[i] = True
                    self.tau_e[i] = tau
                    self.koff_e_unit[i] = 10 ** (-pki)
                self.tone_const[i] = BASAL_TONE_uM.get(
                    (lig, s.site), BASAL_TONE_uM.get((lig, "default"), 0.0))

        from ..data.transmitters import assign as _assign_pools, pools as _pools
        self.pool_idx = np.array(_assign_pools(
            [(st.site, ENDOGENOUS.get(st.target, "")) for st in self.sites]),
            dtype=int)
        # The resting tone of a population supplied by a pool is that pool's
        # own basal concentration.  Taking it from a separate table instead
        # leaves the baseline response inconsistent with the pool the
        # simulation actually reads, and the organism then drifts from the
        # first step in a way that is indistinguishable from a drug effect.
        _basal = [p.basal_uM for p in _pools()]
        for i, k in enumerate(self.pool_idx):
            if k >= 0:
                self.tone_const[i] = _basal[k]

        self.params = ParamSet(
            "receptor.v1",
            {
                "endogenous_kon": Param(5.0e7, "1/(M s)", Evidence.NOMINAL,
                                        "association rate of small endogenous agonists",
                                        cv=0.5, lower=1e5, upper=1e9),
                "desens_rate": Param(1.0 / 1800.0, "1/s", Evidence.NOMINAL,
                                     "agonist-driven receptor desensitisation",
                                     cv=0.7, lower=1e-7, upper=1e-1),
                "resens_rate": Param(1.0 / 7200.0, "1/s", Evidence.NOMINAL,
                                     "recovery of desensitised receptors", cv=0.7,
                                     lower=1e-8, upper=1e-1),
                "desens_max": Param(0.6, "fraction", Evidence.ASSUMED,
                                    "maximum desensitisable receptor fraction",
                                    cv=0.3, lower=0.0, upper=0.95),
                "transducer_slope": Param(1.0, "dimensionless", Evidence.ASSUMED,
                                          "Hill slope of the operational transducer",
                                          cv=0.25, lower=0.5, upper=3.0),
                "qss_koff_threshold": Param(
                    1.0e-3, "1/s", Evidence.ASSUMED,
                    "dissociation rate above which occupancy is solved at "
                    "equilibrium rather than integrated",
                    cv=0.0, lower=0.0, upper=1e6,
                    note="Occupancy relaxes at kon*[D] + koff, not at koff "
                         "alone. At a pharmacologically relevant concentration "
                         "the association term alone is tens to hundreds per "
                         "second, so binding is at quasi-equilibrium with a "
                         "concentration that changes over minutes to hours, and "
                         "integrating it contributes a very stiff equation and "
                         "no information. Kinetics only carry information when "
                         "the dissociation rate approaches the rate at which "
                         "exposure itself changes, which for systemic dosing "
                         "means a residence time of tens of minutes; those "
                         "ligands are integrated. Lower the threshold further, "
                         "or raise it, to study residence-time effects "
                         "explicitly, at a cost in runtime."),
            },
        )
        self._sl_d = self._sl_e = self._sl_a = None
        self._sl_pool = None
        self._baseline: np.ndarray | None = None
        self._rest: tuple[np.ndarray, np.ndarray] | None = None
        self.kd_d = np.where(self.kon_d > 0,
                             self.koff_d / np.maximum(self.kon_d, 1e-30), np.inf)
        self.kd_e = self.koff_e_unit.copy()      # M, independent of kon
        self._partition()

    # ---- which populations actually need to be integrated ---------------
    def _partition(self) -> None:
        """Split receptor populations into integrated and algebraic sets.

        The organism expresses several hundred receptor populations.  Carrying
        three ODE variables for each would put well over a thousand equations in
        front of the solver, and an implicit method would then spend a thousand
        derivative evaluations refreshing one Jacobian.

        Most of those variables cannot move:

        * a ligand that dissociates faster than the quasi-steady-state
          threshold is at equilibrium with its concentration at all times,
        * a population with no drug interaction and a *static* endogenous tone
          has a response that is constant for the whole simulation, so its
          contribution to every downstream deviation is identically zero,
        * desensitisation can only change where an agonist's occupancy changes.

        Those are exact statements, not approximations, so the reduction costs
        nothing.  The partition is decided from nominal parameter values rather
        than sampled ones, which keeps the state layout identical across the
        members of an uncertainty ensemble and therefore comparable.
        """
        th = self.params.nominal()
        thr = th["qss_koff_threshold"]
        kon_e = th["endogenous_kon"]
        self.qss_d = self.has_drug & (self.koff_d > thr)
        self.qss_e = self.has_endo & ((kon_e * self.koff_e_unit) > thr)
        self.slow_d = self.has_drug & ~self.qss_d
        self.slow_e = self.has_endo & ~self.qss_e
        self.dynamic_tone = self.pool_idx >= 0
        agonist_present = (self.has_endo & self.dynamic_tone) | (self.tau_d > 0.5)
        self.desens_active = agonist_present if self.desensitisation else \
            np.zeros(len(self.sites), dtype=bool)
        self.idx_d = np.flatnonzero(self.slow_d)
        self.idx_e = np.flatnonzero(self.slow_e)
        self.idx_a = np.flatnonzero(self.desens_active)
        # populations whose response is constant for the whole run
        self.static = ~self.has_drug & ~self.dynamic_tone
        self._av_static = np.ones(len(self.sites))
        self._by_target: dict[str, np.ndarray] = {}
        for tgt in set(st.target for st in self.sites):
            self._by_target[tgt] = np.array(
                [i for i, st in enumerate(self.sites) if st.target == tgt],
                dtype=int)
        # sign of each ligand's action at a channel: +1 potentiates, -1 reduces
        # conductance, 0 occupies the site without changing it
        self.chan_sign = np.where(self.tau_d > 0.05, 1.0,
                                  np.where(self.tau_d < -0.05, -1.0, 0.0))
        self.chan_sign = np.where(self.is_channel, self.chan_sign, 0.0)
        from ..data.panel import CHANNEL_POLARITY
        self.chan_polarity = np.array(
            [CHANNEL_POLARITY.get(st.target, 0.0) for st in self.sites])
        #: multiplier on total receptor number, written by the genome engine.
        #: Receptor *number* and the desensitised *fraction* are different
        #: quantities, and giving them one shared variable would let two
        #: engines drive the same state towards different targets.
        self.density_scale = np.ones(len(self.sites))

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        keys = [s.key for s in self.sites]
        if len(self.idx_d):
            layout.add("rec.occ_drug", [keys[i] for i in self.idx_d],
                       units="fraction", scale=1.0, lower=0.0, upper=1.0)
        if len(self.idx_e):
            layout.add("rec.occ_endo", [keys[i] for i in self.idx_e],
                       units="fraction", scale=1.0, lower=0.0, upper=1.0)
        if len(self.idx_a):
            layout.add("rec.available", [keys[i] for i in self.idx_a],
                       units="fraction", scale=1.0, lower=0.02, upper=1.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_d = (layout.block("rec.occ_drug").slice if len(self.idx_d)
                      else None)
        self._sl_e = (layout.block("rec.occ_endo").slice if len(self.idx_e)
                      else None)
        self._sl_a = (layout.block("rec.available").slice if len(self.idx_a)
                      else None)
        try:
            self._sl_pool = layout.block("neural.transmitter").slice
        except Exception:
            self._sl_pool = None

    # ---- tone -----------------------------------------------------------
    def tone_uM(self, y: np.ndarray, ctx: Context | None = None,
                pool: np.ndarray | None = None,
                _unused: float | None = None) -> np.ndarray:
        """Per-site extracellular agonist concentration in uM.

        Taken from the fast-subsystem solution for this derivative pass when
        one exists, otherwise from the state vector, otherwise from the static
        resting value.  A population whose ligand has no modelled pool keeps
        its static tone, and is excluded from the integrated set on that basis.
        """
        tone = self.tone_const.copy()
        if pool is None and ctx is not None and ctx.fast:
            pool = ctx.fast.get("pools")
        if pool is None and self._sl_pool is not None:
            pool = y[self._sl_pool]
        if pool is not None:
            m = self.pool_idx >= 0
            if m.any():
                tone[m] = np.asarray(pool)[self.pool_idx[m]]
        return np.maximum(tone, 0.0)

    def drug_conc_M(self, y: np.ndarray) -> np.ndarray:
        if self.pk is None or not self.has_drug.any():
            return np.zeros(len(self.sites))
        cu_brain, cu_plasma = self.pk.unbound_from_y(y)
        c = np.where(self.in_brain, cu_brain, cu_plasma)
        return np.maximum(c, 0.0) * 1e-6

    # ---- occupancy ------------------------------------------------------
    def occupancies(self, y: np.ndarray, ctx: Context | None = None,
                    pool: np.ndarray | None = None,
                    _unused: float | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
        """Current (drug, endogenous) occupancy with fast sites at equilibrium.

        Sites whose ligand dissociates faster than the quasi-steady-state
        threshold are solved from competitive equilibrium against the available
        receptor pool; the rest are read from the integrated state.
        """
        n = len(self.sites)
        od = np.zeros(n)
        oe = np.zeros(n)
        av = self._av_full(y)
        if self._sl_d is not None:
            od[self.idx_d] = y[self._sl_d]
        if self._sl_e is not None:
            oe[self.idx_e] = y[self._sl_e]
        cd = self.drug_conc_M(y)
        ce = self.tone_uM(y, ctx, pool) * 1e-6
        a = np.where(self.has_endo, ce / np.maximum(self.kd_e, 1e-30), 0.0)
        b = np.where(self.has_drug, cd / np.maximum(self.kd_d, 1e-30), 0.0)

        both = self.qss_d & self.qss_e
        if both.any():
            denom = 1.0 + a[both] + b[both]
            od[both] = av[both] * b[both] / denom
            oe[both] = av[both] * a[both] / denom
        only_e = self.qss_e & ~self.qss_d
        if only_e.any():
            pool = np.maximum(av[only_e] - od[only_e], 0.0)
            oe[only_e] = pool * a[only_e] / (1.0 + a[only_e])
        only_d = self.qss_d & ~self.qss_e
        if only_d.any():
            pool = np.maximum(av[only_d] - oe[only_d], 0.0)
            od[only_d] = pool * b[only_d] / (1.0 + b[only_d])
        return od, oe

    def subset_state(self, y: np.ndarray, idx: np.ndarray) -> dict:
        """Everything about a few sites that does not depend on transmitter tone.

        The fast-subsystem fixed point iterates on dopamine, which changes only
        the endogenous term at a handful of autoreceptor and transporter sites.
        Recomputing all expressed receptor populations on each iteration was the
        single largest cost in the derivative; this precomputes the rest once.
        """
        cd = self.drug_conc_M(y)
        od_full = np.zeros(len(self.sites))
        oe_full = np.zeros(len(self.sites))
        if self._sl_d is not None:
            od_full[self.idx_d] = y[self._sl_d]
        if self._sl_e is not None:
            oe_full[self.idx_e] = y[self._sl_e]
        return {
            "idx": idx,
            "av": self._av_full(y)[idx],
            "od_state": od_full[idx],
            "oe_state": oe_full[idx],
            "b": np.where(self.has_drug[idx],
                          cd[idx] / np.maximum(self.kd_d[idx], 1e-30), 0.0),
            "kd_e": self.kd_e[idx],
            "has_endo": self.has_endo[idx],
            "qss_d": self.qss_d[idx],
            "qss_e": self.qss_e[idx],
            "tau_e": self.tau_e[idx],
            "tau_d": self.tau_d[idx],
            "const": self.const[idx],
            "rel_d": self.rel_d[idx],
            "rel_drive": self.release_drive(cd)[idx],
        }

    @staticmethod
    def subset_response(sub: dict, tone_uM: np.ndarray, slope: float = 1.0
                        ) -> tuple[np.ndarray, np.ndarray]:
        """(response, drug occupancy) for the precomputed subset at this tone."""
        a = np.where(sub["has_endo"],
                     (tone_uM * 1e-6) / np.maximum(sub["kd_e"], 1e-30), 0.0)
        b = sub["b"]
        av = sub["av"]
        od = sub["od_state"].copy()
        oe = sub["oe_state"].copy()
        both = sub["qss_d"] & sub["qss_e"]
        if both.any():
            den = 1.0 + a[both] + b[both]
            od[both] = av[both] * b[both] / den
            oe[both] = av[both] * a[both] / den
        only_e = sub["qss_e"] & ~sub["qss_d"]
        if only_e.any():
            pool = np.maximum(av[only_e] - od[only_e], 0.0)
            oe[only_e] = pool * a[only_e] / (1.0 + a[only_e])
        only_d = sub["qss_d"] & ~sub["qss_e"]
        if only_d.any():
            pool = np.maximum(av[only_d] - oe[only_d], 0.0)
            od[only_d] = pool * b[only_d] / (1.0 + b[only_d])
        stim = np.maximum(sub["const"] + sub["tau_e"] * oe + sub["tau_d"] * od, 0.0)
        if slope != 1.0:
            stim = stim**slope
        return stim / (stim + 1.0), od

    # ---- kinetics -------------------------------------------------------
    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        od, oe = self.occupancies(y, ctx)
        av = self._av_full(y)
        free = np.maximum(av - od - oe, 0.0)

        if self._sl_d is not None:
            i = self.idx_d
            cd = self.drug_conc_M(y)
            dy[self._sl_d] += (self.kon_d[i] * cd[i] * free[i]
                               - self.koff_d[i] * od[i])
        if self._sl_e is not None:
            i = self.idx_e
            kon_e = th["endogenous_kon"]
            ce = self.tone_uM(y, ctx)[i] * 1e-6
            dy[self._sl_e] += (kon_e * ce * free[i]
                               - kon_e * self.koff_e_unit[i] * oe[i])
        if self._sl_a is not None:
            i = self.idx_a
            drive = oe[i] + np.where(self.tau_d[i] > 0.5, od[i], 0.0)
            floor = 1.0 - th["desens_max"]
            dy[self._sl_a] += (
                -th["desens_rate"] * drive * (av[i] - floor)
                + th["resens_rate"] * (1.0 - av[i])
            )

    def _av_full(self, y: np.ndarray) -> np.ndarray:
        av = self._av_static.copy()
        if self._sl_a is not None:
            av[self.idx_a] = y[self._sl_a]
        return av * self.density_scale

    # ---- transduction ---------------------------------------------------
    def responses(self, y: np.ndarray, slope: float = 1.0,
                  ctx: Context | None = None,
                  occ: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        """Operational response of every receptor population, on [0, 1]."""
        od, oe = occ if occ is not None else self.occupancies(y, ctx)
        stim = np.maximum(self.const + self.tau_e * oe + self.tau_d * od, 0.0)
        if slope == 1.0:
            return stim / (stim + 1.0)
        s = stim**slope
        return s / (s + 1.0)

    def resting_equilibrium(self, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
        """Self-consistent resting (available fraction, endogenous occupancy).

        Occupancy depends on how many receptors are available, and
        desensitisation depends on occupancy, so the two have to be solved
        together.  Taking the resting occupancy with a fully available pool and
        the resting available fraction from that occupancy gives an
        inconsistent pair: the response then starts away from its own steady
        state and the whole organism drifts for the first hour of every run,
        which is indistinguishable from a drug effect.

        With u = a/(1+a) the pair satisfies

            occ = av * u
            av  = (kd*occ*floor + kr) / (kd*occ + kr)

        which reduces to a quadratic in av with one positive root.
        """
        if self._rest is None:
            th = self.theta(ctx)
            kd_uM = self.koff_e_unit * 1e6
            a = np.where(self.has_endo,
                         self.tone_const / np.maximum(kd_uM, 1e-30), 0.0)
            u = a / (1.0 + a)
            if self.desensitisation:
                floor = 1.0 - th["desens_max"]
                kdr = th["desens_rate"]
                krr = th["resens_rate"]
                A = kdr * u
                B = krr - kdr * u * floor
                C = -krr
                av = np.where(
                    A > 1e-30,
                    (-B + np.sqrt(np.maximum(B * B - 4 * A * C, 0.0)))
                    / np.maximum(2 * A, 1e-30),
                    1.0)
                av = np.clip(av, floor, 1.0)
            else:
                av = np.ones(len(self.sites))
            self._rest = (av, av * u)
        return self._rest

    def baseline_responses(self, ctx: Context) -> np.ndarray:
        if self._baseline is None:
            slope = self.theta(ctx)["transducer_slope"]
            _, occ = self.resting_equilibrium(ctx)
            stim = np.maximum(self.const + self.tau_e * occ, 0.0)
            s = stim**slope
            self._baseline = s / (s + 1.0)
        return self._baseline

    def channel_modulation(self, y: np.ndarray, ctx: Context | None = None,
                           occ: tuple[np.ndarray, np.ndarray] | None = None
                           ) -> np.ndarray:
        """Fractional change in each channel's conductance.

        Positive where a ligand potentiates the channel, negative where it
        reduces conductance, zero for a silent site antagonist such as
        flumazenil, which occupies the benzodiazepine site without changing
        chloride flux and whose only action is to exclude other ligands.
        """
        od = (occ[0] if occ is not None else self.occupancies(y, ctx)[0])
        return self.chan_sign * od

    def release_drive(self, cd: np.ndarray) -> np.ndarray:
        """How hard reverse transport is being driven, per site, 0 to rel_d.

        Driven by the *release* concentration-response where that has been
        measured, and only by binding occupancy where it has not.  The two are
        not interchangeable.  Occupying a carrier is what stops it carrying,
        and the dissociation constant describes that; being carried through it
        is a transport cycle with its own potency, and for the amphetamines
        that potency sits one to two orders of magnitude lower -- 24.8 nM for
        dopamine release against a dissociation constant this model puts at
        1756 nM.

        The difference is not a refinement.  It decides the regime: at any
        dose that moves an animal, release is saturated at every carrier the
        compound is a substrate of, so the drive carries no regional
        information, and the ratio of two dissociation constants -- which is
        what the occupancy route silently substitutes -- invents some.

        Where no release assay has been entered, the fallback is the old
        occupancy term, flagged at the interaction.  It is a known-wrong
        potency rather than a missing number, and it is left in because
        refusing every unmeasured releaser would take out more of the corpus
        than it would clean up.
        """
        measured = self.is_transporter & self.has_drug & (self.rel_ec50 > 0.0)
        drive = np.zeros(len(self.sites))
        if measured.any():
            c = cd[measured]
            drive[measured] = (self.rel_d[measured] * c
                               / (c + self.rel_ec50[measured]))
        return drive

    def transporter_arrays(self, y: np.ndarray, ctx: Context | None = None,
                           occ: tuple[np.ndarray, np.ndarray] | None = None
                           ) -> tuple[np.ndarray, np.ndarray]:
        """(uptake blockade fraction, releasing drive) per site."""
        od = (occ[0] if occ is not None else self.occupancies(y, ctx)[0])
        blk = np.where(self.is_transporter & self.has_drug, od, 0.0)
        cd = self.drug_conc_M(y)
        rel = np.where(self.rel_ec50 > 0.0, self.release_drive(cd),
                       blk * self.rel_d)
        return blk, rel

    # ---- initialisation and reporting -----------------------------------
    def initialise(self, state: OrganismState, ctx: Context) -> None:
        self._rest = None
        self._baseline = None
        av_ss, occ = self.resting_equilibrium(ctx)
        self._av_static = av_ss.copy()
        self.density_scale = np.ones(len(self.sites))
        if self._sl_d is not None:
            state.set("rec.occ_drug", 0.0)
        if self._sl_e is not None:
            state.set("rec.occ_endo", occ[self.idx_e])
        if self._sl_a is not None:
            state.set("rec.available", av_ss[self.idx_a])
        self.baseline_responses(ctx)
        if self.interactions:
            self.explain(
                ctx,
                f"{len(self.interactions)} drug-target interactions compete with "
                f"endogenous agonists across {len(self.sites)} expressed receptor "
                "populations",
                quantities={"targets": sorted(self.interactions),
                            "receptor_populations": len(self.sites)},
                evidence=Evidence.DERIVED,
                confidence=Confidence.HIGH,
            )

    #: targets whose aggregate response deviation downstream engines consume
    #: by name; these are the organism's own signalling variables, not the
    #: identity of whatever compound happened to change them
    REPORTED_DELTAS = ("5HT2A", "5HT2C", "D1", "D2", "D3", "M1", "M2", "H1",
                       "A1A", "A2A_adr", "MOR", "KOR", "B1", "B2", "GABAA_BZ",
                       "NMDA", "CB1", "A2A", "A1R", "ACHE", "MAO_A", "MAO_B")

    def target_deltas(self, y: np.ndarray, ctx: Context,
                      occ: tuple[np.ndarray, np.ndarray] | None = None
                      ) -> dict[str, float]:
        slope = self.theta(ctx)["transducer_slope"]
        resp = self.responses(y, slope, ctx, occ)
        base = self.baseline_responses(ctx)
        d = resp - base
        out: dict[str, float] = {}
        for tgt in self.REPORTED_DELTAS:
            idx = self._by_target.get(tgt)
            if idx is not None and len(idx):
                out[tgt] = float(np.mean(d[idx]))
        return out

    def tick(self, t, dt, state, ctx) -> None:
        # write the resolved algebraic occupancies back for reporting
        od, oe = self.occupancies(state.y, ctx)
        if self._sl_d is not None:
            state.y[self._sl_d] = od[self.idx_d]
        if self._sl_e is not None:
            state.y[self._sl_e] = oe[self.idx_e]
        slope = self.theta(ctx)["transducer_slope"]
        ctx.emit("rec.response_vector", self.responses(state.y, slope, ctx, (od, oe)))
        for tgt, v in self.target_deltas(state.y, ctx, (od, oe)).items():
            ctx.emit(f"drive.{tgt}", v)
        ctx.emit("occupancy.max_drug", float(od.max()) if len(od) else 0.0)

    def partition_report(self) -> dict:
        """How many receptor populations are integrated versus algebraic."""
        return {
            "receptor_populations": len(self.sites),
            "integrated_drug_occupancy": int(len(self.idx_d)),
            "integrated_endogenous_occupancy": int(len(self.idx_e)),
            "integrated_desensitisation": int(len(self.idx_a)),
            "algebraic_quasi_steady_state": int((self.qss_d | self.qss_e).sum()),
            "constant_response_populations": int(self.static.sum()),
            "state_variables": int(len(self.idx_d) + len(self.idx_e)
                                   + len(self.idx_a)),
        }

    def drug_occupancy_trajectory(
            self, state: OrganismState) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Drug occupancy at each recorded time, per site, for sites with a drug.

        An occupancy observation is made at a stated interval after dosing --
        thirty to ninety minutes, for every row in this corpus -- and the
        simulation that serves it runs past that window so the elimination
        phase is covered for the exposure rows sharing the same run.  Reading
        occupancy out of the final state therefore reads it at a time no
        measurement was made, after the concentration has fallen: over these
        compounds the unbound brain concentration averaged across the stated
        window is two to four times the end-of-run value, and because
        occupancy is a saturating function of it, a final-state reading is
        biased *downwards* on every row that is not already saturated.  That
        is the same defect that was found in the dialysis reader, in a
        different reader, and it has the same remedy: hand the window back to
        the reader and let it take a statistic over it.

        Occupancy here is reconstructed from each recorded state vector rather
        than carried as its own integrated variable, which is exact: a fast
        site is at competitive equilibrium in the concentrations that the
        state vector holds at that instant, and a slow one is read straight
        out of it.  Passing no context is deliberate -- the transmitter tone
        then comes from the recorded state rather than from the fast
        subsystem's last solution, which belongs to the end of the run.
        """
        if state.history:
            times = np.array([h[0] for h in state.history], dtype=float)
            rows = np.array([h[1] for h in state.history])
        else:
            times = np.array([state.t], dtype=float)
            rows = state.y[None, :]
        keys = [s.key for i, s in enumerate(self.sites) if self.has_drug[i]]
        idx = np.flatnonzero(self.has_drug)
        if not len(idx):
            return times, {}
        out = np.empty((rows.shape[0], len(idx)))
        for n in range(rows.shape[0]):
            od, _ = self.occupancies(rows[n], None)
            out[n] = od[idx]
        return times, {k: out[:, j] for j, k in enumerate(keys)}

    def occupancy_table(self, state: OrganismState, ctx: Context) -> list[dict]:
        y = state.y
        slope = self.theta(ctx)["transducer_slope"]
        od, oe = self.occupancies(y, ctx)
        resp = self.responses(y, slope, ctx, (od, oe))
        base = self.baseline_responses(ctx)
        av = self._av_full(y)
        blk, rel = self.transporter_arrays(y, ctx, (od, oe))
        rows = []
        for i, s in enumerate(self.sites):
            if not self.has_drug[i] and oe[i] < 1e-6:
                continue
            row = {
                "site": s.key,
                "transduction": s.transduction,
                "drug_occupancy": round(float(od[i]), 4),
                "endogenous_occupancy": round(float(oe[i]), 4),
                "available_receptors": round(float(av[i]), 4),
            }
            if self.is_gpcr[i]:
                row["response"] = round(float(resp[i]), 4)
                row["baseline_response"] = round(float(base[i]), 4)
                row["delta_response"] = round(float(resp[i] - base[i]), 4)
            if self.is_transporter[i]:
                row["uptake_blockade"] = round(float(blk[i]), 4)
                row["releasing_drive"] = round(float(rel[i]), 4)
            rows.append(row)
        rows.sort(key=lambda r: -abs(r.get("drug_occupancy", 0.0)))
        return rows
