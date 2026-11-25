"""R03 - Cellular engine: intracellular signalling to excitability.

Receptor activation is not a cellular effect.  What a cell does with a
G-protein signal depends on which cyclase, phosphodiesterase, phosphatase and
channel complement it expresses, which is why the same D2 occupancy produces
opposite consequences in a striatal projection neuron and in a nigral
dopamine neuron.

For each modelled population this engine integrates

    cAMP  <- adenylyl cyclase (Gs up, Gi down) minus PDE hydrolysis
    PKA   <- cooperative activation by cAMP (algebraic, fast)
    DARPP-32 Thr34  <- PKA phosphorylation vs calcineurin dephosphorylation,
                       the positive-feedback switch that makes striatal
                       neurons sensitive to small, sustained changes in tone
    Ca_slow <- activity- and Gq-driven calcium load
    gain    <- the resulting intrinsic excitability multiplier

and publishes one excitability multiplier per population, which is the only
quantity the neural engine is allowed to read.  Everything above it is
mechanism; everything below it is circuit dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.engine import BaseEngine, Context, hill
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout


@dataclass
class CellPopulation:
    """One modelled cell class at one anatomical site."""

    name: str
    site: str
    gs: list[str] = field(default_factory=list)      # receptor keys raising cAMP
    gi: list[str] = field(default_factory=list)      # receptor keys lowering cAMP
    gq: list[str] = field(default_factory=list)      # receptor keys raising Ca
    #: ligand-gated channels; blocking them changes synaptic drive directly
    #: rather than through a second messenger
    ionotropic: list[str] = field(default_factory=list)
    #: enzymes; inhibiting them changes transmitter clearance, handled by the
    #: neural engine rather than by this population's own signalling
    enzymes: list[str] = field(default_factory=list)
    #: tonic cyclase drive independent of the modelled receptors
    basal_ac: float = 1.0
    #: how strongly PKA raises intrinsic excitability in this cell type
    pka_to_gain: float = 0.9
    #: how strongly the Gq/calcium arm raises excitability
    gq_to_gain: float = 0.5
    #: DARPP-32 feedback strength (striatal projection neurons only)
    darpp: float = 0.0
    note: str = ""


def default_populations() -> list[CellPopulation]:
    """Build every population from the declarative catalogue.

    A population declares the targets it expresses; which G protein each one
    couples to is read from the target table, and whether the receptor exists
    at that population's site is read from the regional density map.  Receptors
    that the region does not express are collected in ``unresolved`` and
    reported, so a gap in the density map shows up as a gap rather than as a
    population that quietly stops responding.
    """
    from ..data import reference as ref
    from ..data.populations import catalogue

    pops: list[CellPopulation] = []
    unresolved: list[tuple[str, str]] = []
    for spec in catalogue():
        gs: list[str] = []
        gi: list[str] = []
        gq: list[str] = []
        ionotropic: list[str] = []
        enzymes: list[str] = []
        for tgt in spec.targets:
            t = ref.TARGETS.get(tgt)
            if t is None or spec.site not in t.density_nM:
                unresolved.append((spec.name, tgt))
                continue
            key = f"{tgt}@{spec.site}"
            if t.transduction == "Gs":
                gs.append(key)
            elif t.transduction == "Gi":
                gi.append(key)
            elif t.transduction == "Gq":
                gq.append(key)
            elif t.transduction == "enzyme":
                enzymes.append(key)
            else:
                ionotropic.append(key)
        pops.append(CellPopulation(
            name=spec.name, site=spec.site, gs=gs, gi=gi, gq=gq,
            ionotropic=ionotropic, enzymes=enzymes,
            basal_ac=spec.basal_ac, pka_to_gain=spec.pka_to_gain,
            gq_to_gain=spec.gq_to_gain, darpp=spec.darpp, note=spec.note,
        ))
    default_populations.unresolved = unresolved
    return pops


def population_report() -> dict:
    """Receptor wiring actually achieved, and what could not be resolved."""
    pops = default_populations()
    unresolved = getattr(default_populations, "unresolved", [])
    return {
        "populations": len(pops),
        "sites": len({p.site for p in pops}),
        "receptor_links": sum(len(p.gs) + len(p.gi) + len(p.gq)
                              + len(p.ionotropic) + len(p.enzymes)
                              for p in pops),
        "gs_links": sum(len(p.gs) for p in pops),
        "gi_links": sum(len(p.gi) for p in pops),
        "gq_links": sum(len(p.gq) for p in pops),
        "ionotropic_links": sum(len(p.ionotropic) for p in pops),
        "enzyme_links": sum(len(p.enzymes) for p in pops),
        "unresolved": [f"{a}:{b}" for a, b in unresolved],
    }


class CellularEngine(BaseEngine):
    name = "cellular"
    order = 40
    tick_hz = 0.5
    mutates_state = False

    def __init__(self, populations: list[CellPopulation] | None = None,
                 receptor=None):
        self.pops = populations or default_populations()
        self.index = {p.name: i for i, p in enumerate(self.pops)}
        self.receptor = receptor
        n = len(self.pops)
        self.basal_ac = np.array([p.basal_ac for p in self.pops])
        self.pka_gain = np.array([p.pka_to_gain for p in self.pops])
        self.gq_gain = np.array([p.gq_to_gain for p in self.pops])
        self.darpp_w = np.array([p.darpp for p in self.pops])
        self.M_gs = self.M_gi = self.M_gq = self.M_chan = None
        self.params = ParamSet(
            "cellular.v1",
            {
                "camp_basal": Param(0.50, "uM", Evidence.NOMINAL,
                                    "resting cytosolic cAMP", cv=0.4,
                                    lower=0.01, upper=20.0),
                "ac_scale": Param(1.0, "x", Evidence.ASSUMED,
                                  "multiplier on the calibrated cyclase rate; the "
                                  "base rate itself is solved at initialisation so "
                                  "that a population with unit tonic drive rests at "
                                  "camp_basal",
                                  cv=0.30, lower=0.05, upper=10.0),
                "pde_vmax": Param(4.0, "uM/s", Evidence.NOMINAL,
                                  "maximal phosphodiesterase rate", cv=0.5,
                                  lower=0.05, upper=100.0),
                "pde_km": Param(1.0, "uM", Evidence.NOMINAL,
                                "PDE Michaelis constant for cAMP", cv=0.4,
                                lower=0.05, upper=20.0),
                "gs_strength": Param(2.2, "x", Evidence.ASSUMED,
                                     "fold cyclase stimulation at full Gs response",
                                     cv=0.35, lower=1.0, upper=10.0),
                "gi_strength": Param(0.80, "fraction", Evidence.ASSUMED,
                                     "maximal fractional cyclase inhibition via Gi",
                                     cv=0.25, lower=0.05, upper=0.98),
                "pka_ec50": Param(1.0, "uM cAMP", Evidence.NOMINAL,
                                  "half-maximal PKA activation", cv=0.3,
                                  lower=0.05, upper=20.0),
                "pka_hill": Param(2.0, "dimensionless", Evidence.NOMINAL,
                                  "cooperativity of PKA activation", cv=0.2,
                                  lower=1.0, upper=4.0),
                "darpp_kon": Param(0.02, "1/s", Evidence.NOMINAL,
                                   "PKA phosphorylation of DARPP-32 Thr34",
                                   cv=0.5, lower=1e-4, upper=1.0),
                "darpp_koff": Param(0.02, "1/s", Evidence.NOMINAL,
                                    "calcineurin dephosphorylation of Thr34",
                                    cv=0.5, lower=1e-4, upper=1.0),
                "darpp_gain": Param(0.5, "x", Evidence.ASSUMED,
                                    "contribution of pThr34-DARPP-32 to excitability",
                                    cv=0.4, lower=0.0, upper=3.0),
                "ca_tau": Param(20.0, "s", Evidence.NOMINAL,
                                "time constant of the slow calcium pool", cv=0.4,
                                lower=0.5, upper=600.0),
                "gq_strength": Param(1.0, "x", Evidence.ASSUMED,
                                     "calcium load at full Gq response", cv=0.4,
                                     lower=0.0, upper=5.0),
                "gain_floor": Param(0.15, "x", Evidence.ASSUMED,
                                    "lowest attainable excitability multiplier",
                                    cv=0.2, lower=0.0, upper=0.9),
                "gain_ceiling": Param(3.0, "x", Evidence.ASSUMED,
                                      "highest attainable excitability multiplier",
                                      cv=0.2, lower=1.1, upper=10.0),
                "channel_gain": Param(0.85, "x", Evidence.ASSUMED,
                                      "excitability change at full modulation of "
                                      "one ligand-gated channel population",
                                      cv=0.4, lower=0.0, upper=4.0),
            },
        )
        self._base: dict[str, dict[str, float]] = {}

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        names = [p.name for p in self.pops]
        # cAMP is *not* a state variable.  Cyclic AMP equilibrates with its
        # cyclase and phosphodiesterase activities in well under a second,
        # while the receptor occupancy driving it changes over minutes.  Keeping
        # it as an ODE made it the fastest equation in the organism and set the
        # step size for the whole simulation; its steady state is a closed-form
        # expression in the slow variables, so it is solved rather than
        # integrated.  Phospho-DARPP-32 and the calcium pool are genuinely slow
        # and stay as equations.
        layout.add("cell.pdarpp", names, units="fraction", scale=1.0,
                   lower=0.0, upper=1.0)
        layout.add("cell.ca_slow", names, units="normalised", scale=1.0,
                   lower=0.0, upper=10.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_pd = layout.block("cell.pdarpp").slice
        self._sl_ca = layout.block("cell.ca_slow").slice
        if self.receptor is None:
            return
        # projection matrices from receptor populations onto cell populations,
        # built once so the right-hand side is a pair of matrix products
        ns = len(self.receptor.sites)
        idx = self.receptor.index
        mats = {}
        for attr, field_name in (("M_gs", "gs"), ("M_gi", "gi"), ("M_gq", "gq"),
                                 ("M_chan", "ionotropic")):
            M = np.zeros((len(self.pops), ns))
            missing = []
            for i, p in enumerate(self.pops):
                for key in getattr(p, field_name):
                    j = idx.get(key)
                    if j is None:
                        missing.append(key)
                        continue
                    M[i, j] = 1.0
            mats[attr] = M
            if missing:
                self._missing = missing
        self.M_gs, self.M_gi, self.M_gq = mats["M_gs"], mats["M_gi"], mats["M_gq"]
        # the channel matrix carries each channel's excitatory or inhibitory
        # polarity, so potentiating an inhibitory channel and blocking an
        # excitatory one both come out as a fall in excitability
        self.M_chan = mats["M_chan"] * self.receptor.chan_polarity[None, :]

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        from scipy.optimize import brentq

        th = self.theta(ctx)
        cb = th["camp_basal"]
        # Calibrate the cyclase rate so that a population with unit tonic drive
        # rests exactly at camp_basal; every other population's resting cAMP is
        # then a prediction of its own receptor and cyclase complement.
        self._ac_base = th["pde_vmax"] * cb / (th["pde_km"] + cb)

        def pka_of(c: float) -> float:
            return float(c ** th["pka_hill"] /
                         (c ** th["pka_hill"] + th["pka_ec50"] ** th["pka_hill"] + 1e-300))

        def pd_of(c: float) -> float:
            a = th["darpp_kon"] * pka_of(c)
            return a / (a + th["darpp_koff"] + 1e-300)

        camp0 = np.zeros(len(self.pops))
        pd0 = np.zeros(len(self.pops))
        for i, p in enumerate(self.pops):
            prod = self._ac_base * th["ac_scale"] * p.basal_ac

            def resid(c: float, p=p, prod=prod) -> float:
                deg = (th["pde_vmax"] * c / (th["pde_km"] + c)
                       * (1.0 - 0.25 * p.darpp * pd_of(c)))
                return prod - deg

            hi = 1e4
            if resid(hi) > 0:
                # tonic drive exceeds maximal hydrolysis: the population has no
                # bounded resting cAMP, which is a parameterisation error
                raise ValueError(
                    f"{p.name}: tonic cyclase drive {prod:.3g} uM/s exceeds maximal "
                    f"PDE capacity; reduce basal_ac or raise pde_vmax"
                )
            camp0[i] = brentq(resid, 1e-9, hi, xtol=1e-12, rtol=1e-12)
            pd0[i] = pd_of(camp0[i])

        state.set("cell.ca_slow", 1.0)
        state.set("cell.pdarpp", pd0)
        self._pka_base = np.array([pka_of(c) for c in camp0])
        self._pd_base = pd0.copy()
        for i, p in enumerate(self.pops):
            self._base[p.name] = {"camp": float(camp0[i]),
                                  "pka": float(self._pka_base[i]),
                                  "pdarpp": float(pd0[i]), "ca": 1.0}
        resid_max = 0.0
        dy = np.zeros(len(state.y))
        self.explain(
            ctx,
            f"{len(self.pops)} cell populations placed at their individual "
            "cAMP / PKA / DARPP-32 steady states",
            quantities={
                "camp_uM_by_population": {p.name: round(float(camp0[i]), 4)
                                          for i, p in enumerate(self.pops)},
                "calibrated_cyclase_rate_uM_s": round(self._ac_base, 4),
            },
            evidence=Evidence.NOMINAL,
            confidence=Confidence.MODERATE,
        )

    # ---- receptor drive -------------------------------------------------
    def _drives(self, y: np.ndarray, ctx: Context) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Net (Gs, Gi, Gq) drive per population, as deviation from baseline."""
        n = len(self.pops)
        if self.receptor is None or self.M_gs is None:
            z = np.zeros(n)
            return z, z.copy(), z.copy()
        slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None:
            resp = self.receptor.responses(y, slope, ctx)
        delta = resp - self.receptor.baseline_responses(ctx)
        return self.M_gs @ delta, self.M_gi @ delta, self.M_gq @ delta

    def camp(self, y: np.ndarray, ctx: Context,
             drives: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
             ) -> np.ndarray:
        """Steady-state cyclic AMP of every population, in uM.

        Production is set by the cyclase, which the Gs and Gi arms modulate.
        Hydrolysis is Michaelis-Menten in cAMP, slowed by phospho-DARPP-32
        acting through PP1, and the DARPP-32 level is a slow state variable
        rather than a function of cAMP on this timescale.  The balance is
        therefore linear in the unknown after clearing the denominator:

            P = V' * C / (Km + C)   =>   C = Km * P / (V' - P)

        with V' the DARPP-32-reduced maximal hydrolysis rate.  When production
        exceeds maximal hydrolysis there is no bounded solution, which is a real
        regime for a strongly stimulated cell; the concentration is capped
        there and the cap is reported.
        """
        th = self.theta(ctx)
        gs, gi, gq = drives if drives is not None else self._drives(y, ctx)
        ac = self.basal_ac * (1.0 + (th["gs_strength"] - 1.0) * np.maximum(gs, -1.0))
        ac = ac * (1.0 - th["gi_strength"] * np.clip(gi, -1.0, 1.0))
        ac = np.maximum(ac, 0.0)
        prod = self._ac_base * th["ac_scale"] * ac
        pd = y[self._sl_pd]
        vmax_eff = th["pde_vmax"] * (1.0 - 0.25 * self.darpp_w * pd)
        head = vmax_eff - prod
        cap = 200.0
        return np.where(head > 1e-9,
                        np.minimum(th["pde_km"] * prod / np.maximum(head, 1e-9), cap),
                        cap)

    def rhs(self, t, y, dy, state, ctx) -> None:
        th = self.theta(ctx)
        pd = y[self._sl_pd]
        ca = y[self._sl_ca]
        drives = self._drives(y, ctx)
        camp = self.camp(y, ctx, drives)
        gq = drives[2]

        pka = self._pka(camp, th)
        dy[self._sl_pd] += (
            th["darpp_kon"] * pka * (1.0 - pd) - th["darpp_koff"] * ca * pd
        )
        ca_target = 1.0 + th["gq_strength"] * np.maximum(gq, -0.99)
        dy[self._sl_ca] += (ca_target - ca) / th["ca_tau"]

    @staticmethod
    def _pka(camp, th) -> np.ndarray:
        n = th["pka_hill"]
        c = np.maximum(camp, 0.0) ** n
        return c / (c + th["pka_ec50"] ** n + 1e-300)

    def gains(self, y: np.ndarray, ctx: Context,
              drives: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
              ) -> np.ndarray:
        """Excitability multiplier of every population, baseline-relative."""
        th = self.theta(ctx)
        pka = self._pka(self.camp(y, ctx, drives), th)
        g = (
            1.0
            + self.pka_gain * (pka - self._pka_base)
            + th["darpp_gain"] * self.darpp_w * (y[self._sl_pd] - self._pd_base)
            + self.gq_gain * (y[self._sl_ca] - 1.0)
        )
        if self.M_chan is not None and self.receptor is not None:
            occ = ctx.fast.get("occ") if ctx.fast else None
            mod = self.receptor.channel_modulation(y, ctx, occ)
            g = g + th["channel_gain"] * (self.M_chan @ mod)
        return np.clip(g, th["gain_floor"], th["gain_ceiling"])

    # ---- outputs --------------------------------------------------------
    def excitability(self, state: OrganismState, ctx: Context, pop: str) -> float:
        return float(self.gains(state.y, ctx)[self.index[pop]])

    def tick(self, t, dt, state, ctx) -> None:
        ctx.emit("cell.gain_vector", self.gains(state.y, ctx))
        ctx.emit("cell.camp_vector", self.camp(state.y, ctx))

    def table(self, state: OrganismState, ctx: Context) -> list[dict]:
        th = self.theta(ctx)
        camp_all = self.camp(state.y, ctx)
        rows = []
        for i, p in enumerate(self.pops):
            camp = float(camp_all[i])
            base = self._base.get(p.name, {})
            rows.append({
                "population": p.name,
                "site": p.site,
                "cAMP_uM": round(camp, 4),
                "cAMP_fold_baseline": round(camp / max(base.get("camp", 1.0), 1e-9), 3),
                "PKA_activity": round(float(hill(camp, th["pka_ec50"], th["pka_hill"])), 4),
                "pThr34_DARPP32": round(float(state.get("cell.pdarpp")[i]), 4),
                "Ca_slow": round(float(state.get("cell.ca_slow")[i]), 3),
                "excitability_multiplier": round(self.excitability(state, ctx, p.name), 4),
            })
        return rows
