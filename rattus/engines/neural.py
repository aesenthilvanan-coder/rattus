"""R07 - Neural engine: transmitter dynamics and the basal ganglia motor loop.

Two coupled subsystems.

**Transmitter dynamics.**  Extracellular dopamine is a state variable, not a
parameter: it is produced by impulse-dependent release from nigrostriatal and
mesolimbic terminals, cleared by Michaelis-Menten uptake through DAT, and
controlled by terminal and somatodendritic D2 autoreceptors.  That is what
lets the same model express the difference between an uptake blocker (raises
dopamine by lowering clearance, saturable, autoreceptor-opposed) and a
substrate releaser (raises dopamine by reversing the transporter, far less
self-limiting).

**Circuit dynamics.**  A firing-rate network over the canonical rat basal
ganglia with the published signs of each projection: cortex excites both
striatal projection populations and the subthalamic nucleus; the direct
pathway inhibits the output nucleus; the indirect pathway disinhibits it
through the external pallidum and subthalamic nucleus; the output nucleus
inhibits motor thalamus and the mesencephalic locomotor region.  Each
population's input-output gain is the excitability multiplier computed by the
cellular engine, so a drug reaches behaviour only through signalling.

Baseline bias currents are solved at initialisation so that the network sits
exactly at its measured resting rates, which means every rate change reported
later is attributable to the intervention rather than to drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.engine import BaseEngine, Context
from ..core.provenance import Confidence, Evidence, Param, ParamSet
from ..core.state import OrganismState, StateLayout
from ..data.transmitters import ADENOSINE_SOURCE_NODES, Pool, pools as _pool_spec

# ---------------------------------------------------------------------------
# network definition
# ---------------------------------------------------------------------------


@dataclass
class Node:
    name: str
    baseline_hz: float
    tau_s: float
    r_max: float
    #: cellular population whose excitability multiplier gates this node
    gain_pop: str | None = None
    site: str = ""


NODES: list[Node] = [
    # ---- cortex ----------------------------------------------------------
    Node("ctx_motor", 5.0, 0.020, 60.0, "pyramidal_motor", "motor_cortex"),
    Node("ctx_pfc", 5.0, 0.020, 60.0, "pyramidal_pfc", "prefrontal_cortex"),
    Node("ctx_sensory", 4.0, 0.020, 60.0, "pyramidal_sensory", "somatosensory_cortex"),
    Node("ctx_cingulate", 4.0, 0.020, 60.0, "pyramidal_cingulate", "cingulate_cortex"),
    Node("ctx_insular", 3.0, 0.020, 50.0, "pyramidal_insular", "insular_cortex"),
    Node("pv_int_pfc", 12.0, 0.010, 120.0, "pv_interneuron", "prefrontal_cortex"),
    Node("sst_int_pfc", 6.0, 0.015, 80.0, "sst_interneuron", "prefrontal_cortex"),
    Node("pv_int_motor", 12.0, 0.010, 120.0, "pv_interneuron_motor", "motor_cortex"),
    # ---- striatum --------------------------------------------------------
    # Striatal resting rates from Yael et al. 2013 (Front Syst Neurosci
    # 7:110), recorded in AWAKE FREELY MOVING rats, which is the state this
    # model simulates.  They replace uncited constants that were 0.63x, 0.46x
    # and 0.95x of the measured values, and the corresponding
    # `electro.firing_rate_*` rows now hold them to it.  The accumbens pair
    # keeps its own value: no row measures that region.
    Node("D1_MSN", 1.9, 0.030, 30.0, "D1_MSN_dorsal", "dorsal_striatum"),
    Node("D2_MSN", 1.9, 0.030, 30.0, "D2_MSN_dorsal", "dorsal_striatum"),
    Node("D1_MSN_acc", 1.0, 0.030, 30.0, "D1_MSN_accumbens", "nucleus_accumbens"),
    Node("D2_MSN_acc", 1.0, 0.030, 30.0, "D2_MSN_accumbens", "nucleus_accumbens"),
    Node("chol_int", 4.2, 0.030, 25.0, "cholinergic_interneuron", "dorsal_striatum"),
    Node("fsi", 17.5, 0.015, 60.0, "fs_interneuron", "dorsal_striatum"),
    Node("lts_int", 3.0, 0.025, 30.0, "lts_interneuron", "dorsal_striatum"),
    # ---- pallidum, subthalamus, output nuclei ---------------------------
    Node("GPe_proto", 50.0, 0.015, 200.0, "pallidal_prototypic", "globus_pallidus"),
    Node("GPe_arky", 20.0, 0.020, 120.0, "pallidal_arkypallidal", "globus_pallidus"),
    # 9.3 +/- 0.8 Hz over 55 cells in locally anaesthetised, unanaesthetised
    # rats (Kreiss et al. 1997, J Neurosci 17:6807); chloral hydrate gives
    # the same mean with a far larger spread (Hollerman & Grace 1992).
    Node("STN", 9.3, 0.015, 150.0, "stn_neuron", "subthalamic_nucleus"),
    Node("SNr", 40.0, 0.015, 150.0, "snr_neuron", "substantia_nigra"),
    # NOT corrected to the one measurement available, and the reason is the
    # preparation.  Darbin et al. 2016 report 21.96 Hz in the rat
    # entopeduncular nucleus, half of this value -- under URETHANE at 1.4
    # g/kg, which depresses basal ganglia output firing.  This model
    # simulates a resting awake animal, and the striatal rates above are
    # awake measurements, so substituting an anaesthetised rate here would
    # mix two states inside one circuit.  The disagreement is recorded as a
    # row (`electro.firing_rate_epn`, note included) rather than resolved by
    # guessing which way urethane moves it; an awake rodent entopeduncular
    # rate is the measurement this constant needs.
    Node("GPi", 45.0, 0.015, 150.0, "gpi_neuron", "entopeduncular_nucleus"),
    Node("VP", 25.0, 0.018, 120.0, "ventral_pallidal", "ventral_pallidum"),
    # ---- thalamus --------------------------------------------------------
    Node("thal_motor", 8.0, 0.020, 60.0, "thalamocortical_motor", "thalamus"),
    Node("thal_md", 6.0, 0.020, 60.0, "thalamocortical_md", "thalamus"),
    Node("thal_retic", 15.0, 0.015, 100.0, "thalamic_reticular", "thalamus"),
    # ---- midbrain and brainstem -----------------------------------------
    Node("DA_SNc", 4.5, 0.100, 20.0, "DA_neuron_SNc", "substantia_nigra"),
    Node("DA_VTA", 4.5, 0.100, 20.0, "DA_neuron_VTA", "vta"),
    Node("raphe", 1.5, 0.100, 10.0, "serotonergic_raphe", "raphe"),
    Node("LC", 2.0, 0.080, 12.0, "noradrenergic_lc", "locus_coeruleus"),
    Node("PPN", 8.0, 0.040, 40.0, "cholinergic_ppn", "brainstem"),
    Node("MLR", 10.0, 0.050, 60.0, "mlr_neuron", "brainstem"),
    Node("PAG", 5.0, 0.040, 40.0, "pag_neuron", "brainstem"),
    Node("NTS", 6.0, 0.040, 40.0, "nts_neuron", "brainstem"),
    Node("DMV", 4.0, 0.040, 30.0, "dmv_neuron", "brainstem"),
    Node("RVLM", 8.0, 0.040, 50.0, "rvlm_neuron", "brainstem"),
    Node("spinal_CPG", 6.0, 0.030, 50.0, "spinal_interneuron", "spinal_cord"),
    Node("motor_neuron", 10.0, 0.015, 80.0, "alpha_motor_neuron", "spinal_cord"),
    # ---- limbic ----------------------------------------------------------
    Node("CA1", 1.5, 0.025, 40.0, "pyramidal_ca1", "hippocampus"),
    Node("CA3", 2.0, 0.025, 40.0, "pyramidal_ca3", "hippocampus"),
    Node("DG", 0.5, 0.030, 30.0, "granule_cell", "hippocampus"),
    Node("BLA", 2.0, 0.025, 40.0, "bla_pyramidal", "amygdala"),
    Node("CeA", 1.5, 0.030, 30.0, "cea_neuron", "amygdala"),
    Node("BNST", 2.0, 0.030, 30.0, "bnst_neuron", "bnst"),
    Node("LHb", 8.0, 0.030, 50.0, "habenula_neuron", "lateral_habenula"),
    Node("septum", 5.0, 0.030, 40.0, "septal_neuron", "septum"),
    # ---- hypothalamus ----------------------------------------------------
    Node("PVN", 3.0, 0.060, 30.0, "pvn_neuron", "hypothalamus"),
    Node("LH_orexin", 2.5, 0.080, 20.0, "orexin_neuron", "hypothalamus"),
    Node("ARC", 3.0, 0.080, 25.0, "arc_neuron", "hypothalamus"),
    Node("TMN", 2.0, 0.080, 15.0, "histaminergic_tmn", "hypothalamus"),
    Node("VLPO", 1.5, 0.080, 15.0, "vlpo_neuron", "hypothalamus"),
    # ---- cerebellum ------------------------------------------------------
    Node("purkinje", 50.0, 0.015, 200.0, "purkinje_cell", "cerebellum"),
    Node("DCN", 30.0, 0.020, 150.0, "dcn_neuron", "cerebellum"),
]

#: (source, target, weight).  The sign of every entry is the physiological sign
#: of that projection; magnitudes are in Hz of effective input per Hz of
#: presynaptic rate, and are the model's free parameters.
CONNECTIONS: list[tuple[str, str, float]] = [
    # ---- corticocortical and cortical inhibition ------------------------
    ("thal_motor", "ctx_motor", 0.45),
    ("thal_md", "ctx_pfc", 0.40),
    ("ctx_sensory", "ctx_motor", 0.25),
    ("ctx_pfc", "ctx_cingulate", 0.20),
    ("ctx_cingulate", "ctx_pfc", 0.18),
    ("ctx_insular", "ctx_cingulate", 0.15),
    ("ctx_pfc", "pv_int_pfc", 0.55),
    ("pv_int_pfc", "ctx_pfc", -0.22),
    ("ctx_pfc", "sst_int_pfc", 0.35),
    ("sst_int_pfc", "ctx_pfc", -0.14),
    ("ctx_motor", "pv_int_motor", 0.55),
    ("pv_int_motor", "ctx_motor", -0.22),
    ("CA1", "ctx_pfc", 0.18),
    ("BLA", "ctx_pfc", 0.12),
    # ---- corticostriatal and corticosubthalamic -------------------------
    ("ctx_motor", "D1_MSN", 0.55),
    ("ctx_motor", "D2_MSN", 0.55),
    ("ctx_sensory", "D1_MSN", 0.18),
    ("ctx_sensory", "D2_MSN", 0.18),
    ("ctx_motor", "fsi", 0.80),
    ("ctx_motor", "lts_int", 0.25),
    ("ctx_motor", "STN", 0.45),              # hyperdirect
    ("ctx_pfc", "D1_MSN_acc", 0.50),
    ("ctx_pfc", "D2_MSN_acc", 0.50),
    ("ctx_cingulate", "D1_MSN_acc", 0.15),
    ("BLA", "D1_MSN_acc", 0.14),
    ("CA1", "D1_MSN_acc", 0.12),
    ("thal_motor", "D1_MSN", 0.15),
    ("thal_motor", "D2_MSN", 0.15),
    # ---- striatal microcircuit ------------------------------------------
    ("fsi", "D1_MSN", -0.12),
    ("fsi", "D2_MSN", -0.12),
    ("lts_int", "D1_MSN", -0.06),
    ("lts_int", "D2_MSN", -0.06),
    ("chol_int", "D1_MSN", 0.05),
    ("chol_int", "D2_MSN", 0.08),
    ("chol_int", "fsi", 0.06),
    ("D2_MSN", "D1_MSN", -0.05),             # lateral inhibition
    ("D1_MSN", "D2_MSN", -0.03),
    ("thal_motor", "chol_int", 0.20),
    # ---- striatal output ------------------------------------------------
    ("D1_MSN", "SNr", -2.20),                # direct pathway
    ("D1_MSN", "GPi", -2.00),
    ("D2_MSN", "GPe_proto", -2.60),          # indirect pathway
    ("D2_MSN", "GPe_arky", -1.20),
    ("D1_MSN_acc", "VP", -1.40),
    ("D2_MSN_acc", "VP", -0.60),
    ("D1_MSN_acc", "SNr", -0.45),
    ("D2_MSN_acc", "GPe_proto", -0.50),
    # ---- pallidum and subthalamus ---------------------------------------
    ("GPe_proto", "STN", -0.32),
    ("GPe_proto", "SNr", -0.26),
    ("GPe_proto", "GPi", -0.24),
    ("GPe_proto", "GPe_arky", -0.10),
    ("GPe_arky", "fsi", -0.08),
    ("GPe_arky", "D1_MSN", -0.04),
    ("GPe_arky", "D2_MSN", -0.04),
    ("STN", "SNr", 1.10),
    ("STN", "GPi", 1.00),
    ("STN", "GPe_proto", 0.55),
    ("VP", "thal_md", -0.12),
    ("VP", "MLR", -0.10),
    # ---- output nuclei to thalamus and brainstem ------------------------
    ("SNr", "thal_motor", -0.14),
    ("GPi", "thal_motor", -0.12),
    ("SNr", "MLR", -0.16),
    ("SNr", "PPN", -0.12),
    ("SNr", "DA_SNc", -0.08),
    ("GPi", "thal_md", -0.08),
    # ---- thalamic reticular gating --------------------------------------
    ("ctx_motor", "thal_retic", 0.30),
    ("ctx_pfc", "thal_retic", 0.25),
    ("thal_motor", "thal_retic", 0.20),
    ("thal_retic", "thal_motor", -0.22),
    ("thal_retic", "thal_md", -0.20),
    # ---- descending motor pathway ---------------------------------------
    ("ctx_motor", "MLR", 0.40),
    ("DCN", "MLR", 0.20),
    ("PPN", "MLR", 0.18),
    ("MLR", "spinal_CPG", 0.65),
    ("ctx_motor", "motor_neuron", 0.45),
    ("spinal_CPG", "motor_neuron", 0.55),
    ("DCN", "thal_motor", 0.22),
    ("ctx_motor", "DCN", 0.25),              # via pontine nuclei
    ("purkinje", "DCN", -0.55),
    ("ctx_sensory", "purkinje", 0.20),
    ("DG", "purkinje", 0.0),                 # placeholder, no projection
    # ---- brainstem arousal and autonomic --------------------------------
    ("PPN", "thal_motor", 0.15),
    ("PPN", "DA_SNc", 0.12),
    ("PPN", "LC", 0.10),
    ("LH_orexin", "LC", 0.30),
    ("LH_orexin", "TMN", 0.28),
    ("LH_orexin", "DA_VTA", 0.22),
    ("LH_orexin", "PPN", 0.18),
    ("VLPO", "TMN", -0.35),
    ("VLPO", "LC", -0.30),
    ("VLPO", "LH_orexin", -0.28),
    ("VLPO", "raphe", -0.22),
    ("TMN", "VLPO", -0.15),
    ("LC", "VLPO", -0.12),
    ("NTS", "DMV", 0.40),
    ("NTS", "PVN", 0.25),
    ("NTS", "RVLM", -0.30),
    ("NTS", "LC", 0.18),
    ("CeA", "NTS", 0.20),
    ("CeA", "PAG", 0.35),
    ("CeA", "PVN", 0.28),
    ("PAG", "RVLM", 0.18),
    ("RVLM", "spinal_CPG", 0.05),
    # ---- hippocampal and amygdalar circuits -----------------------------
    ("DG", "CA3", 0.60),
    ("CA3", "CA1", 0.55),
    ("CA3", "CA3", 0.15),                    # recurrent collaterals
    ("CA1", "septum", 0.25),
    ("septum", "DG", 0.30),
    ("septum", "CA3", 0.20),
    ("ctx_sensory", "DG", 0.35),
    ("ctx_pfc", "BLA", 0.25),
    ("ctx_sensory", "BLA", 0.20),
    ("BLA", "CeA", 0.45),
    ("BLA", "BNST", 0.20),
    ("BNST", "PVN", 0.22),
    ("CA1", "BLA", 0.12),
    ("ctx_pfc", "CeA", -0.10),               # prefrontal suppression of fear output
    # ---- habenula and reward --------------------------------------------
    ("ctx_pfc", "LHb", 0.20),
    ("LHb", "raphe", 0.30),
    ("LHb", "DA_VTA", -0.35),                # via the rostromedial tegmentum
    ("LHb", "DA_SNc", -0.20),
    ("D1_MSN_acc", "DA_VTA", -0.12),
    ("D1_MSN", "DA_SNc", -0.12),
    # ---- hypothalamic feeding and stress --------------------------------
    ("ARC", "PVN", 0.25),
    ("ARC", "LH_orexin", 0.20),
    ("PVN", "DMV", 0.12),
    ("LH_orexin", "ARC", 0.10),
    ("ctx_insular", "NTS", 0.15),
    ("ctx_pfc", "PVN", -0.12),               # cortical restraint of the stress axis
]

#: dopamine release sites and the cell group that supplies them
#: dopamine release sites and the cell group that supplies them
DA_SITES = {
    "dorsal_striatum": "DA_SNc",
    "nucleus_accumbens": "DA_VTA",
    "prefrontal_cortex": "DA_VTA",
}

#: plastic corticostriatal connections, with the sign of their dopamine gating
PLASTIC = [("ctx_motor", "D1_MSN", +1.0), ("ctx_motor", "D2_MSN", -1.0),
           ("ctx_pfc", "D1_MSN_acc", +1.0), ("ctx_pfc", "D2_MSN_acc", -1.0)]


def _autoreceptor_response(C: float, c: tuple, slope: float) -> float:
    """Operational response of one autoreceptor population at tone C (uM).

    Takes a plain tuple rather than a mapping: this runs inside the innermost
    loop of the derivative, several hundred times per evaluation, and attribute
    lookup there is a measurable fraction of total runtime.
    """
    (av, od, oe, b, kd_e, has_endo, qss_d, qss_e, tau_e, tau_d, const) = c
    a = (C * 1e-6) / kd_e if has_endo else 0.0
    if qss_d and qss_e:
        den = 1.0 + a + b
        od = av * b / den
        oe = av * a / den
    elif qss_e:
        oe = (av - od if av > od else 0.0) * a / (1.0 + a)
    elif qss_d:
        od = (av - oe if av > oe else 0.0) * b / (1.0 + b)
    stim = const + tau_e * oe + tau_d * od
    if stim <= 0.0:
        return 0.0
    if slope != 1.0:
        stim = stim**slope
    return stim / (stim + 1.0)


def _solve_transmitter(supply_fn, vmax: float, km: float, kdiff: float,
                       *, guess: float = 0.01, iters: int = 8,
                       rtol: float = 1e-9, ceiling: float = 100.0) -> float:
    """Root of supply(C) - clearance(C) = 0, by bracketed Newton iteration.

    Supply falls with concentration because the terminal autoreceptor engages;
    clearance rises with it.  The residual is therefore strictly decreasing and
    has exactly one root.  Plain fixed-point iteration on the same equation
    oscillates once autoreceptor feedback is strong, which makes the derivative
    non-smooth and forces the outer solver into very small steps; bisection is
    stable but spends about thirty residual evaluations per pool per derivative
    evaluation, and with eleven pools that dominated runtime.

    Newton from the previous solution converges in two or three steps, because
    the slow state barely moves between derivative evaluations.  A maintained
    bracket catches the cases where it would step outside the root's
    neighbourhood, so stability is not traded for the speed.
    """
    def resid(C: float) -> float:
        return supply_fn(C) - (vmax * C / (km + C) + kdiff * C)

    r0 = resid(0.0)
    if r0 <= 0.0:
        return 0.0
    lo, r_lo = 0.0, r0
    hi = max(4.0 * guess, 1e-4)
    r_hi = resid(hi)
    while r_hi > 0.0:
        lo, r_lo = hi, r_hi
        hi *= 8.0
        if hi > ceiling:
            # Supply exceeds every clearance route at a concentration no
            # synapse reaches.  Returning an unbounded value would propagate a
            # meaningless number through every receptor in the region, so the
            # pool is held at the ceiling and the caller is told.
            return ceiling
        r_hi = resid(hi)

    c = min(max(guess, lo + 1e-12), hi)
    rc = resid(c)
    for _ in range(iters):
        if rc > 0.0:
            lo, r_lo = c, rc
        else:
            hi, r_hi = c, rc
        if hi - lo <= rtol * max(hi, 1e-12):
            break
        h = max(1e-6 * max(c, 1e-9), 1e-15)
        d = (resid(c + h) - rc) / h
        step = -rc / d if d < -1e-30 else None
        nc = c + step if step is not None else None
        if nc is None or not (lo < nc < hi):
            nc = 0.5 * (lo + hi)
        if abs(nc - c) <= rtol * max(abs(c), 1e-12):
            c = nc
            break
        c = nc
        rc = resid(c)
    return c


def _mm_balance(supply: float, vmax: float, km: float, kdiff: float) -> float:
    """Concentration at which saturable uptake plus linear loss equals supply.

    Solves  vmax*C/(km+C) + kdiff*C = supply  for C >= 0.  The linear term is
    what keeps the solution finite when supply exceeds transporter Vmax, which
    is exactly the regime a substrate releaser drives the terminal into.
    """
    if supply <= 0.0:
        return 0.0
    if kdiff <= 0.0:
        return km * supply / max(vmax - supply, 1e-9) if supply < vmax else 1e3
    b = vmax + kdiff * km - supply
    disc = b * b + 4.0 * kdiff * supply * km
    return float((-b + np.sqrt(max(disc, 0.0))) / (2.0 * kdiff))


def _release_from_store(s: float, reserve: float, overfill_gain: float) -> float:
    """Release per impulse as a function of store level, normalised to 1 at rest.

    Three regimes, because the measurements are in three regimes and a single
    proportionality gets two of them wrong.

    *Above resting content* a fuller terminal releases more, sub-linearly:
    quantal size is limited by vesicle volume and by the transporter filling
    it.  This is the arm that makes an inhibitor of monoamine oxidase raise an
    extracellular pool -- it removes intraneuronal metabolism, the store
    rises, and release rises with it.

    *Between the reserve level and rest* output is flat.  The
    readily-releasable pool is replenished preferentially, so a terminal holds
    its output through a moderate loss of content: partial depletion is
    behaviourally silent, which is why reserpine's effect is sudden rather than
    graded.

    *Below the reserve level* the pool is running out and release falls with
    it.

    Both of the outer regimes were learnt by getting them wrong.  Proportional
    coupling, `mult = s`, creates a feedback that cancels the drug it should be
    neutral to: a reuptake blocker loses transmitter through the non-carrier
    route, the store dips a little, release falls with it, and cocaine comes
    out *below* vehicle in accumbens dopamine.  Clamping it instead,
    `mult = min(s/reserve, 1)`, fixes that and silently removes the enzyme
    inhibitor's only mechanism, because it throws away everything above rest:
    clorgyline then moves serotonin by half a per cent.
    """
    if s > 1.0:
        return 1.0 + overfill_gain * (s - 1.0)
    return min(s / max(reserve, 1e-6), 1.0)


def _f(x: np.ndarray, r_max: np.ndarray) -> np.ndarray:
    """Saturating threshold-linear transfer function, linear near baseline."""
    xp = np.maximum(x, 0.0)
    return r_max * np.tanh(xp / r_max)


def _f_inv(r: np.ndarray, r_max: np.ndarray) -> np.ndarray:
    q = np.clip(r / r_max, 0.0, 0.999999)
    return r_max * np.arctanh(q)


def _f_prime(x: np.ndarray, r_max: np.ndarray) -> np.ndarray:
    """Derivative of the transfer function, for Newton solution of the network."""
    th = np.tanh(np.maximum(x, 0.0) / r_max)
    return np.where(x > 0.0, 1.0 - th**2, 0.0)


class NeuralEngine(BaseEngine):
    name = "neural"
    order = 50
    #: This tick publishes readouts and advances corticostriatal plasticity,
    #: whose own time constant is an hour.  It mutates the plastic weights, so
    #: it is an integration boundary, and its rate is set by what it has to
    #: accomplish rather than by the fastest process the engine models.
    tick_hz = 0.2

    def __init__(self, *, cellular=None, receptor=None,
                 plasticity: bool = True,
                 mode: str = "quasistatic"):
        if mode not in ("quasistatic", "dynamic"):
            raise ValueError("mode must be 'quasistatic' or 'dynamic'")
        self.mode = mode
        self.cellular = cellular
        self.receptor = receptor
        self.pools: list[Pool] = _pool_spec()
        self.nodes = NODES
        self.node_index = {n.name: i for i, n in enumerate(self.nodes)}
        self.plasticity = plasticity
        self.W = np.zeros((len(self.nodes), len(self.nodes)))
        for src, dst, w in CONNECTIONS:
            self.W[self.node_index[dst], self.node_index[src]] = w
        self.plastic_idx = [
            (self.node_index[s], self.node_index[d], sign) for s, d, sign in PLASTIC
        ]
        self.bias = np.zeros(len(self.nodes))
        self.params = ParamSet(
            "neural.v1",
            {
                "clearance_scale": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "global multiplier on every transmitter pool's saturable "
                    "clearance capacity", cv=0.35, lower=0.1, upper=10.0),
                "release_scale": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "global multiplier on impulse-dependent release", cv=0.35,
                    lower=0.1, upper=10.0),
                "km_scale": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "global multiplier on transporter Michaelis constants",
                    cv=0.3, lower=0.1, upper=10.0),
                "autoreceptor_scale": Param(
                    1.0, "x", Evidence.ASSUMED,
                    "global multiplier on autoreceptor release suppression",
                    cv=0.3, lower=0.0, upper=3.0),
                "releaser_turnover_gain": Param(
                    3.7, "x baseline release flux", Evidence.FITTED,
                    "how many times its own resting output a terminal is "
                    "driven to release at full occupancy of its carrier by a "
                    "substrate releaser",
                    cv=0.4, lower=0.5, upper=40.0,
                    note="Reverse transport is scaled by the terminal's "
                         "resting turnover, not by its carrier's maximal "
                         "capacity.  An absolute rate was the first thing "
                         "tried and is clearly wrong: it makes the same "
                         "releaser deliver the same micromolar flux into a "
                         "dense striatal terminal field and into the sparse "
                         "cortical one.  Scaling by carrier capacity fixed "
                         "that and was still wrong, because the resulting "
                         "fold change goes as Km/basal, which is 20 in dorsal "
                         "striatum and 250 in cortex.  Scaling by resting "
                         "turnover removes the regional term entirely.\n\n"
                         "THIS VALUE IS FITTED, to four microdialysis fold "
                         "changes, and the dialysis magnitude domain is "
                         "therefore calibration for it and not a test of it.  "
                         "What is a test, and what this value rests on, is "
                         "that one scalar can fit those four at all.  Driving "
                         "reverse transport from each pool's measured release "
                         "EC50 rather than from binding occupancy, the gains "
                         "the four pools separately imply are 4.87 in dorsal "
                         "striatum, 5.92 in accumbens, 2.72 for cortical "
                         "dopamine and 2.43 for cortical noradrenaline -- a "
                         "2.4-fold spread across pools whose resting "
                         "concentrations differ 25-fold and whose clearance "
                         "capacities differ 33-fold, and 3.7 is their "
                         "geometric mean.  Driven from binding occupancy, as "
                         "this model did until the release potencies were "
                         "entered, the same four imply 13.4, 16.3, 4.2 and "
                         "3.7: a 4.4-fold spread, ordered the wrong way "
                         "round, which no single number fits.  The collapse "
                         "from one to the other came entirely from measured "
                         "release assays and no dialysis row was used to "
                         "obtain it.\n\n"
                         "It sits below the in vitro superfusion range of ten "
                         "to forty times basal efflux that the previous value "
                         "was taken from, and that tension is real rather "
                         "than resolved: a superfusion chamber has neither an "
                         "intact clearance capacity nor an autoreceptor "
                         "brake, so its fold efflux and this gain are not the "
                         "same quantity, and the earlier reading of them as "
                         "interchangeable is what let a gain of 20 stand."),
                "extracellular_volume_fraction": Param(
                    0.20, "L extracellular / L tissue", Evidence.MEASURED,
                    "fraction of brain tissue volume that is extracellular "
                    "space, which converts a flux per unit extracellular "
                    "volume into one per gram of tissue",
                    cv=0.1, lower=0.05, upper=0.4,
                    note="The conversion is what makes a transmitter store "
                         "comparable with an extracellular concentration at "
                         "all.  Without it the two live in different units "
                         "and a mass budget cannot be written."),
                "release_overfill_gain": Param(
                    0.6, "per unit store", Evidence.ASSUMED,
                    "rise in release per impulse per unit store above resting "
                    "content",
                    cv=0.5, lower=0.0, upper=2.0,
                    note="Sub-unity, because a vesicle that is fuller than "
                         "usual releases more transmitter but not in "
                         "proportion: quantal size is limited by vesicle "
                         "volume and by the transporter filling it.  This is "
                         "the arm of the store coupling that makes an "
                         "inhibitor of monoamine oxidase work.  Removing "
                         "intraneuronal metabolism raises the store above "
                         "rest, a fuller terminal releases more per impulse, "
                         "and the extracellular pool rises -- which is the "
                         "real mechanism, where the single lumped Vmax used "
                         "to produce the same effect by shrinking the "
                         "capacity of a transporter the drug does not "
                         "touch."),
                "release_reserve_fraction": Param(
                    0.35, "fraction of resting content", Evidence.NOMINAL,
                    "store level below which impulse release starts to fall, "
                    "as a fraction of resting content; above it release is "
                    "maintained",
                    cv=0.4, lower=0.05, upper=1.0,
                    note="The readily-releasable pool is replenished "
                         "preferentially, so a terminal holds its output "
                         "steady through a moderate loss of content and only "
                         "fails when the loss is large.  That is what makes "
                         "reserpine's effect sudden rather than graded, and "
                         "it is why a reuptake blocker -- which costs a "
                         "terminal field a little transmitter through the "
                         "non-carrier route -- does not thereby reduce its own "
                         "effect."),
                "synthesis_relief_gain": Param(
                    2.0, "x", Evidence.ASSUMED,
                    "how far synthesis rises when the store is fully "
                    "depleted, as a multiple of its resting rate, from relief "
                    "of end-product inhibition",
                    cv=0.5, lower=0.0, upper=5.0,
                    note="Tyrosine hydroxylase is inhibited competitively by "
                         "its own product at the pterin site, so a terminal "
                         "that has exported its dopamine synthesises faster.  "
                         "It is why amphetamine measurably raises striatal "
                         "catecholamine synthesis, and why tissue content is "
                         "not depleted at doses that empty a good deal of the "
                         "releasable pool.  The magnitude is assumed; what it "
                         "must not be is zero, which would make every "
                         "releaser deplete its terminal field."),
                "enzyme_clearance_share": Param(
                    0.45, "fraction", Evidence.ASSUMED,
                    "share of a pool's clearance that its enzymes carry, and "
                    "therefore the most that inhibiting them can remove",
                    cv=0.35, lower=0.0, upper=0.95),
                "pool_tau_dynamic": Param(
                    0.25, "s", Evidence.ASSUMED,
                    "relaxation time of a transmitter pool towards its "
                    "algebraic solution, used in dynamic mode only", cv=0.5,
                    lower=0.01, upper=10.0),
                "adenosine_activity_gain": Param(
                    1.4, "per fold firing", Evidence.ASSUMED,
                    "rise in adenosine appearance per fold increase in mean "
                    "forebrain firing", cv=0.6, lower=0.0, upper=8.0),
                "plasticity_rate": Param(3.0e-5, "1/s", Evidence.ASSUMED,
                                         "corticostriatal three-factor learning rate",
                                         cv=0.8, lower=0.0, upper=1e-1),
                "plasticity_decay": Param(1.0 / 3600.0, "1/s", Evidence.ASSUMED,
                                          "homeostatic decay of plastic weights",
                                          cv=0.6, lower=0.0, upper=1e-1),
                "weight_bound": Param(0.5, "fraction", Evidence.ASSUMED,
                                      "maximum fractional change in a plastic weight",
                                      cv=0.3, lower=0.0, upper=3.0),
            },
        )
        self._w0 = np.array([self.W[d, s] for s, d, _ in self.plastic_idx])
        self._gain_map = np.full(len(self.nodes), -1, dtype=int)
        self._warm_r = np.array([n.baseline_hz for n in self.nodes])
        self._warm_pool = np.array([p.basal_uM for p in _pool_spec()])
        self._eye = None
        #: times the circuit fixed point failed to converge; reported, not hidden
        self.fixed_point_failures = 0
        #: times a transmitter pool was held at its ceiling, likewise reported
        self.pool_ceiling_hits = 0
        #: pools that declare a measured tissue content, and so carry a store
        self._store_idx = np.array(
            [k for k, q in enumerate(self.pools)
             if q.tissue_nmol_per_g > 0.0 and q.turnover_per_h > 0.0],
            dtype=int)
        #: times a store was driven to the floor; reported, never hidden
        self.store_floor_hits = 0
        #: Last extracellular non-carrier clearance flux per pool, uM/s,
        #: which is the only clearance route that is a net loss to the store,
        #: and the enzyme occupancy that was acting on each pool.
        #:
        #: Both are filled by `solve_fast` and read by `store_derivative`.
        #: They are initialised here because in dynamic mode `pre_rhs` does not
        #: call `solve_fast`, so the first derivative evaluation reaches the
        #: store before either has been computed.
        self._last_loss = np.zeros(len(self.pools))
        self._last_enz = np.zeros(len(self.pools))
        self._tau = np.array([n.tau_s for n in self.nodes])
        self._rmax_arr = np.array([n.r_max for n in self.nodes])

    # ---- state ----------------------------------------------------------
    def declare(self, layout: StateLayout) -> None:
        layout.add("neural.rate", [n.name for n in self.nodes], units="Hz",
                   scale=20.0, lower=0.0)
        layout.add("neural.transmitter", [p.name for p in self.pools],
                   units="uM", scale=0.01, lower=0.0)
        layout.add("neural.wplastic", [f"{a}->{b}" for a, b, _ in PLASTIC],
                   units="weight", scale=1.0)
        if self._store_idx.size:
            layout.add("neural.store",
                       [self.pools[k].name for k in self._store_idx],
                       units="fraction of resting content", scale=1.0,
                       lower=0.0)

    def wire(self, layout: StateLayout) -> None:
        self._sl_rate = layout.block("neural.rate").slice
        self._sl_pool = layout.block("neural.transmitter").slice
        self._sl_store = (layout.block("neural.store").slice
                          if self._store_idx.size else None)
        if self.cellular is not None:
            for i, n in enumerate(self.nodes):
                if n.gain_pop and n.gain_pop in self.cellular.index:
                    self._gain_map[i] = self.cellular.index[n.gain_pop]
        if self.receptor is None:
            self._pool_ctrl = []
            self._sub_idx = np.zeros(0, dtype=int)
            return
        idx = self.receptor.index
        # For each pool: the receptor populations that control it.  The
        # autoreceptor, the transporter and the clearing enzymes are all read
        # at the pool's own control site, so a compound only changes a pool if
        # it reaches that site.
        ctrl: list[dict] = []
        needed: set[int] = set()
        for p in self.pools:
            site = p.primary_site
            d = {"auto": idx.get(f"{p.autoreceptor}@{site}", -1)
                 if p.autoreceptor else -1,
                 "transporter": idx.get(f"{p.transporter}@{site}", -1)
                 if p.transporter else -1,
                 "enzymes": [idx[f"{e}@{site}"] for e in p.enzymes
                             if f"{e}@{site}" in idx],
                 "source": (self.node_index[p.source_node]
                            if p.source_node in self.node_index else -1)}
            ctrl.append(d)
            for k in ("auto", "transporter"):
                if d[k] >= 0:
                    needed.add(d[k])
            needed.update(d["enzymes"])
        self._pool_ctrl = ctrl
        self._sub_idx = np.array(sorted(needed), dtype=int)
        pos = {v: k for k, v in enumerate(self._sub_idx)}
        for d in ctrl:
            d["auto_s"] = pos.get(d["auto"], -1)
            d["transporter_s"] = pos.get(d["transporter"], -1)
            d["enzymes_s"] = [pos[e] for e in d["enzymes"]]
        self._sub_pool_map = self.receptor.pool_idx[self._sub_idx]
        self._sub_tone_const = self.receptor.tone_const[self._sub_idx]
        self._adeno_idx = np.array(
            [self.node_index[n] for n in ADENOSINE_SOURCE_NODES
             if n in self.node_index], dtype=int)

    def initialise(self, state: OrganismState, ctx: Context) -> None:
        th = self.theta(ctx)
        r0 = np.array([n.baseline_hz for n in self.nodes])
        rmax = np.array([n.r_max for n in self.nodes])
        # solve for the bias that makes the measured resting rates a fixed point
        self.bias = _f_inv(r0, rmax) - self.W @ r0
        state.set("neural.rate", r0)
        state.set("neural.transmitter", [p.basal_uM for p in self.pools])
        state.set("neural.wplastic", self._w0)
        if self._store_idx.size:
            state.set("neural.store", np.ones(self._store_idx.size))
        self._r0 = r0
        self._rmax = rmax
        resid = _f(self.W @ r0 + self.bias, rmax) - r0
        self.explain(
            ctx,
            "basal ganglia rate network initialised at measured resting rates",
            quantities={
                "nodes": len(self.nodes),
                "connections": len(CONNECTIONS),
                "max_fixed_point_residual_Hz": float(np.max(np.abs(resid))),
                "SNr_baseline_Hz": float(r0[self.node_index["SNr"]]),
                "transmitter_pools": len(self.pools),
                "dopamine_striatum_basal_uM": self.pools[0].basal_uM,
            },
            evidence=Evidence.MEASURED,
            confidence=Confidence.MODERATE,
        )

    # ---- dynamics -------------------------------------------------------
    def _network_fixed_point(self, gain: np.ndarray) -> tuple[np.ndarray, bool]:
        """Solve r = f(gain * (W r + b)) robustly.

        Damped Newton with a backtracking line search on the residual norm,
        falling back to forward relaxation of the rate equation if Newton does
        not make progress.  Robustness is not optional here: this solve runs
        *inside* the derivative, so a non-converged result is not an
        approximation, it is noise, and the outer integrator responds to noise
        by shrinking its step without bound.  A strongly driven network can
        have a fixed point that Newton from the previous solution does not
        reach, and forward relaxation always reaches a stable one.

        Returns the solution and whether it converged.  Failures are counted
        and surfaced in the run report rather than absorbed.
        """
        rmax = self._rmax_arr
        if self._eye is None or len(self._eye) != len(rmax):
            self._eye = np.eye(len(rmax))

        def residual(rv):
            return _f(gain * (self.W @ rv + self.bias), rmax) - rv

        r = self._warm_r.copy()
        g = residual(r)
        norm = float(np.max(np.abs(g)))
        for _ in range(30):
            if norm < 1e-10:
                return r, True
            x = gain * (self.W @ r + self.bias)
            J = (_f_prime(x, rmax) * gain)[:, None] * self.W - self._eye
            try:
                step = np.linalg.solve(J, -g)
            except np.linalg.LinAlgError:
                break
            np.clip(step, -20.0, 20.0, out=step)
            # backtracking: accept only a step that reduces the residual
            accepted = False
            lam = 1.0
            for _ in range(8):
                trial = np.maximum(r + lam * step, 0.0)
                gt = residual(trial)
                nt = float(np.max(np.abs(gt)))
                if nt < norm:
                    r, g, norm = trial, gt, nt
                    accepted = True
                    break
                lam *= 0.5
            if not accepted:
                break

        if norm < 1e-10:
            return r, True
        # forward relaxation: always converges to a stable fixed point
        dt = float(np.min(self._tau)) * 0.4
        for _ in range(4000):
            g = residual(r)
            norm = float(np.max(np.abs(g)))
            if norm < 1e-10:
                return r, True
            r = np.maximum(r + dt * g / self._tau * np.min(self._tau), 0.0)
        return r, False

    # ---- quasi-steady-state solution of the fast subsystem --------------
    def solve_fast(self, y: np.ndarray, ctx: Context) -> dict:
        """Solve circuit rates and transmitter levels at their fixed point.

        The circuit settles in roughly 100 ms and extracellular dopamine in
        under a second, while exposure changes over minutes to hours.  Carrying
        them as stiff ODEs costs several thousand derivative evaluations per
        simulated second and buys nothing for a behavioural endpoint, so they
        are solved algebraically against the slow state instead.  Firing-rate
        transients are preserved exactly by constructing the engine with
        ``mode="dynamic"``.
        """
        th = self.theta(ctx)
        gains = (self.cellular.gains(y, ctx) if self.cellular is not None
                 else None)
        gain = np.ones(len(self.nodes))
        if gains is not None:
            m = self._gain_map >= 0
            gain[m] = gains[self._gain_map[m]]

        # --- network fixed point by damped Newton ------------------------
        r, converged = self._network_fixed_point(gain)
        if not converged:
            self.fixed_point_failures += 1
        self._warm_r = r

        # --- transmitter pools, each solved against its own autoreceptor ---
        pool = self._warm_pool.copy()
        slope = ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0)
        if self.receptor is None:
            self._warm_pool = pool
            return {"rates": r, "pools": pool, "responses": None,
                    "occ": (None, None), "gains": gains}

        # Everything about the controlling receptor populations that does not
        # depend on transmitter tone, computed once.
        sub = self.receptor.subset_state(y, self._sub_idx)
        base_full = self.receptor.baseline_responses(ctx)
        tone0 = self._sub_tone_const.copy()
        m0 = self._sub_pool_map >= 0
        if m0.any():
            tone0[m0] = pool[self._sub_pool_map[m0]]
        _, od0 = self.receptor.subset_response(sub, tone0, slope)
        blk0 = np.where(self.receptor.is_transporter[self._sub_idx], od0, 0.0)
        # Blockade is an occupancy; the releasing drive is not, and comes
        # precomputed from the release concentration-response wherever that
        # has been measured.  Only where it has not does it fall back on
        # occupancy times efficacy, which is the quantity this used to use for
        # every releaser and which is about seventyfold too weak a potency.
        rel0 = np.where(sub["rel_drive"] > 0.0, sub["rel_drive"],
                        blk0 * sub["rel_d"])
        enz0 = np.where(
            np.isin(self.receptor.chan_polarity[self._sub_idx] * 0 + 1, [1]),
            od0, 0.0)

        # mean forebrain firing, which is what adenosine accumulation tracks
        act = 1.0
        if len(self._adeno_idx):
            act = float(np.mean(r[self._adeno_idx]
                                / np.maximum(self._r0[self._adeno_idx], 1e-9)))

        # Store level per pool, 1.0 where no store is modelled.  Reverse
        # transport draws on it, so it is read before the pool loop and the
        # loop records what each pool's non-carrier clearance is costing it.
        store = np.ones(len(self.pools))
        if self._sl_store is not None:
            store[self._store_idx] = np.clip(y[self._sl_store], 0.0, None)
        self._last_loss = np.zeros(len(self.pools))
        self._last_enz = np.zeros(len(self.pools))

        cl_scale = th["clearance_scale"]
        rel_scale = th["release_scale"]
        km_scale = th["km_scale"]
        auto_scale = th["autoreceptor_scale"]
        enz_share = th["enzyme_clearance_share"]
        out = np.empty(len(self.pools))
        for k, p in enumerate(self.pools):
            c = self._pool_ctrl[k]
            vmax = p.vmax * cl_scale
            km = p.km * km_scale
            kdiff = p.diffusion

            # enzyme inhibition removes part of the clearance capacity
            enz_occ = 0.0
            if c["enzymes_s"]:
                enz_occ = float(np.max([od0[j] for j in c["enzymes_s"]]))
            self._last_enz[k] = enz_occ

            # transporter blockade raises the apparent Michaelis constant
            block = rel_drive = 0.0
            if c["transporter_s"] >= 0:
                block = float(blk0[c["transporter_s"]])
                rel_drive = float(rel0[c["transporter_s"]])
            km_app = km / max(1.0 - min(block, 0.995), 5e-3)

            # The release coefficient is calibrated against the *resting*
            # clearance capacity, with no inhibition applied.  Using the
            # inhibited capacity here would scale release down by exactly the
            # factor that clearance was scaled down by, and the pool would sit
            # at its basal level no matter how completely the enzyme was
            # inhibited: the effect would cancel itself.
            uptake_basal = (vmax * p.basal_uM / (km + p.basal_uM)
                            + kdiff * p.basal_uM)
            leak = p.leak_fraction * uptake_basal

            # Split the resting clearance between the carrier, which saturates
            # and which a transporter ligand can take away, and everything
            # that is neither -- enzymatic removal by COMT and MAO, and loss
            # into the capillary bed -- which is first-order here because
            # those enzymes' Michaelis constants for a monoamine are of order
            # a hundred micromolar, two to three orders above anything this
            # model reaches.  The split is made *at the resting point*, so the
            # two routes sum to exactly the clearance that held the pool at
            # its measured basal concentration and the resting state stays a
            # fixed point whatever the share is.
            vmax_eff, k_nc = vmax, kdiff
            if p.noncarrier_share > 0.0:
                k_nc = max(kdiff, p.noncarrier_share * uptake_basal / p.basal_uM)
                carrier_rest = uptake_basal - k_nc * p.basal_uM
                if carrier_rest <= 0.0:
                    # the declared share leaves the carrier nothing to do; the
                    # pool is entirely non-carrier and the transporter cannot
                    # move it, which is a statement about the data and is not
                    # silently rounded into a tiny positive capacity
                    vmax_eff, carrier_rest = 0.0, 0.0
                else:
                    vmax_eff = carrier_rest * (km + p.basal_uM) / p.basal_uM
                # The enzymes act on the route they actually are.  Full
                # inhibition removes the enzymatic share and leaves the
                # capillary loss, rather than reducing the *carrier's*
                # capacity, which is what the single lumped Vmax used to make
                # a monoamine-oxidase inhibitor do.
                k_nc = kdiff + (k_nc - kdiff) * (1.0 - enz_occ)
            else:
                # No declared split: the saturable route is whatever this pool
                # has -- the carrier for a monoamine, the esterase for
                # acetylcholine, nothing at all for adenosine -- and the
                # enzymes act on it as before, unchanged.
                vmax_eff = vmax * (1.0 - enz_share * enz_occ)
            # Scaled by resting turnover (`uptake_basal`, which at steady
            # state *is* the resting release flux), not by carrier capacity.
            # `uptake_basal` is built from the uninhibited vmax and km, so a
            # releaser that also blocks its carrier -- which amphetamine does
            # -- does not have its own efflux scaled down by that blockade.
            # Scaled by the store, because reverse transport exports what
            # the terminal is holding.  This is the term that bounds a
            # releaser: at full drive the demand is far above what synthesis
            # can replace, the store falls, and the efflux falls with it until
            # the two balance.  The gain no longer sets the magnitude on its
            # own, which is the point -- it was absorbing every other error in
            # the chain.
            efflux = (th["releaser_turnover_gain"] * rel_drive
                      * uptake_basal * store[k])

            # inflammation suppresses monoamine release without touching
            # clearance, which is a different signature from any drug action
            immune_scale = 1.0
            if p.ligand == "dopamine":
                immune_scale = float(ctx.read("immune.dopamine_release_scale", 1.0))
            elif p.ligand == "serotonin":
                immune_scale = float(ctx.read("immune.serotonin_release_scale", 1.0))

            if c["source"] >= 0:
                rate = r[c["source"]]
                alpha = ((uptake_basal - leak) * rel_scale * immune_scale
                         / max(self._r0[c["source"]], 1e-9))
                # Release per impulse follows how much the terminal is
                # holding, but not proportionally, and the difference matters
                # more than it looks.
                #
                # Quantal release draws on a readily-releasable pool that is
                # replenished preferentially from the rest, so a terminal
                # buffers a moderate loss of total content with no fall in
                # output at all: reserpine has to deplete the best part of a
                # store before release fails, which is why partial depletion
                # is behaviourally silent and near-total depletion is not.
                #
                # Making this proportional instead -- which is what it was
                # first written as -- creates a negative feedback that cancels
                # the drug it is supposed to be neutral to.  A reuptake
                # blocker raises extracellular transmitter, the extra is lost
                # to the non-carrier route, the store falls a little, release
                # falls with it, and the rise it was meant to produce
                # disappears: cocaine came out *below* vehicle in accumbens
                # dopamine, 0.64-fold where the measurement is a threefold
                # rise. A reuptake blocker does not deplete a terminal field,
                # and the model must not make it do so.
                impulse = alpha * rate * _release_from_store(
                    store[k], th["release_reserve_fraction"],
                    th["release_overfill_gain"])
            else:
                # adenosine: appearance follows metabolic activity
                impulse = (uptake_basal - leak) * (
                    1.0 + th["adenosine_activity_gain"] * (act - 1.0))

            ai = c["auto_s"]
            if ai >= 0 and p.autoreceptor_gain > 0:
                const = (
                    float(sub["av"][ai]), float(sub["od_state"][ai]),
                    float(sub["oe_state"][ai]), float(sub["b"][ai]),
                    max(float(sub["kd_e"][ai]), 1e-30),
                    bool(sub["has_endo"][ai]), bool(sub["qss_d"][ai]),
                    bool(sub["qss_e"][ai]), float(sub["tau_e"][ai]),
                    float(sub["tau_d"][ai]), float(sub["const"][ai]),
                )
                base_a = float(base_full[self._sub_idx[ai]])
                gain_a = p.autoreceptor_gain * auto_scale

                def supply(C, const=const, base_a=base_a, gain_a=gain_a,
                           impulse=impulse, leak=leak, efflux=efflux):
                    auto = _autoreceptor_response(C, const, slope) - base_a
                    brake = max(1.0 - gain_a * min(max(auto, -1.0), 1.0), 0.0)
                    return impulse * brake + leak + efflux

                ceil_k = 200.0 * p.basal_uM + 1.0
                out[k] = _solve_transmitter(supply, vmax_eff, km_app, k_nc,
                                            guess=float(pool[k]),
                                            ceiling=ceil_k)
                if out[k] >= ceil_k - 1e-12:
                    self.pool_ceiling_hits += 1
                self._last_loss[k] = k_nc * out[k]
            else:
                ceil_k = 200.0 * p.basal_uM + 1.0
                out[k] = min(_mm_balance(impulse + leak + efflux, vmax_eff,
                                         km_app, k_nc), ceil_k)
                if out[k] >= ceil_k - 1e-12:
                    self.pool_ceiling_hits += 1
                self._last_loss[k] = k_nc * out[k]
        pool = out

        self._warm_pool = pool
        # one full occupancy and response evaluation, at the converged tone
        od, oe = self.receptor.occupancies(y, None, pool)
        resp = self.receptor.responses(y, slope, None, (od, oe))
        return {"rates": r, "pools": pool, "responses": resp,
                "occ": (od, oe), "gains": gains}

    def store_derivative(self, y: np.ndarray, ctx) -> np.ndarray:
        """ds/dt for each transmitter store, in fraction of resting content.

        A mass budget on the terminal field, in the units the measurements
        come in.  Three fluxes, per gram of tissue:

        * **synthesis**, the measured turnover times the measured content,
          raised as the store falls because the rate-limiting enzyme is
          inhibited by its own product;
        * **intraneuronal metabolism**, which carries the rest of the resting
          turnover -- monoamine oxidase working on what the carrier has
          already recaptured -- and is first-order in the store;
        * **extracellular loss**, the non-carrier clearance at the
          concentration the pool actually reached, converted from a flux per
          litre of extracellular space to one per gram of tissue.  The
          carrier's share is not a loss, because what it recaptures comes
          back.

        At rest the three balance exactly by construction, whatever the
        measured numbers are, because the intraneuronal term is defined as the
        remainder.  Away from rest they do not, and that is the whole value of
        writing it: a releaser's demand on a sparse cortical terminal field is
        a far larger fraction of its content than the same drug's demand on
        the striatum, which is what makes the cortical response saturate
        first.
        """
        th = self.theta(ctx)
        f_ec = th["extracellular_volume_fraction"]
        g_syn = th["synthesis_relief_gain"]
        s_arr = np.clip(y[self._sl_store], 0.0, None)
        out = np.empty(self._store_idx.size)
        for n, k in enumerate(self._store_idx):
            p = self.pools[k]
            q0 = p.tissue_nmol_per_g                      # uM, tissue basis
            j_syn0 = p.turnover_per_h * q0 / 3600.0        # uM/s, tissue basis
            # The resting extracellular loss has to be computed exactly as
            # the pool loop computes it, diffusion floor included, or the
            # intraneuronal remainder is wrong by the difference and the store
            # drifts in an untreated animal -- which then moves impulse
            # release, and looks precisely like a drug effect.
            u_rest = (p.vmax * p.basal_uM / (p.km + p.basal_uM)
                      + p.diffusion * p.basal_uM)
            k_nc_rest = max(p.diffusion,
                            p.noncarrier_share * u_rest / p.basal_uM)
            loss0 = min(f_ec * k_nc_rest * p.basal_uM, j_syn0)
            j_intra0 = j_syn0 - loss0
            sk = float(s_arr[n])
            # End-product inhibition works in both directions: a depleted
            # terminal synthesises faster, and one holding more than usual
            # synthesises slower.  Clamping the relief at zero for a store
            # above rest would let an enzyme inhibitor raise content without
            # limit.
            j_syn = j_syn0 * max(1.0 + g_syn * (1.0 - sk), 0.0)
            # Most of a monoamine's turnover is monoamine oxidase working on
            # what the carrier recaptured, inside the terminal, and that is
            # the route an inhibitor of it mainly removes.  Taking it away
            # raises the store, and a fuller terminal releases more per
            # impulse -- which is how a monoamine-oxidase inhibitor raises an
            # extracellular pool here, rather than by shrinking the capacity
            # of a transporter it does not touch.
            j_intra = j_intra0 * sk * (1.0 - float(self._last_enz[k]))
            loss = f_ec * float(self._last_loss[k])
            out[n] = (j_syn - j_intra - loss) / q0
            if sk <= 0.0 and out[n] < 0.0:
                out[n] = 0.0
                self.store_floor_hits += 1
        return out

    def pre_rhs(self, t, y, ctx) -> None:
        if self.mode != "quasistatic":
            return
        ctx.fast = self.solve_fast(y, ctx)

    def rhs(self, t, y, dy, state, ctx) -> None:
        """Continuous dynamics; the store is integrated in either mode.

        In quasistatic mode the rates and the transmitter pools are algebraic
        functions of the slow state, solved in ``pre_rhs``, so there is nothing
        to integrate here.  In dynamic mode the firing rates are integrated
        with their measured time constants and the pools are relaxed towards
        the same algebraic solution with a short time constant, which preserves
        sub-second transients without reintroducing the stiffness of a full
        Michaelis-Menten pool equation at every site.
        """
        if self._sl_store is not None:
            # The store is genuinely slow -- tens of minutes -- so it is
            # integrated even where the firing rates and the transmitter pools
            # are solved algebraically.  `pre_rhs` has already run
            # `solve_fast` at this state in quasistatic mode, so the
            # extracellular loss it needs is the one at this y.
            if self.mode == "quasistatic" and getattr(ctx, "fast", None) is None:
                ctx.fast = self.solve_fast(y, ctx)
            dy[self._sl_store] += self.store_derivative(y, ctx)

        if self.mode == "quasistatic":
            return
        th = self.theta(ctx)
        r = y[self._sl_rate]
        gains = (self.cellular.gains(y, ctx) if self.cellular is not None
                 else None)
        gain = np.ones(len(self.nodes))
        if gains is not None:
            m = self._gain_map >= 0
            gain[m] = gains[self._gain_map[m]]
        target = _f(gain * (self.W @ r + self.bias), self._rmax_arr)
        dy[self._sl_rate] += (target - r) / self._tau

        fast = self.solve_fast(y, ctx)
        pool = y[self._sl_pool]
        dy[self._sl_pool] += (fast["pools"] - pool) / th["pool_tau_dynamic"]

    # ---- plasticity (event-driven, slow) --------------------------------
    def tick(self, t, dt, state, ctx) -> None:
        th = self.theta(ctx)
        if self.mode == "quasistatic":
            fast = self.solve_fast(state.y, ctx)
            state.y[self._sl_rate] = fast["rates"]
            state.y[self._sl_pool] = fast["pools"]
            ctx.fast = fast
        r = state.y[self._sl_rate]
        ctx.emit("motor.drive_hz", float(r[self.node_index["MLR"]]))
        ctx.emit("motor.snr_hz", float(r[self.node_index["SNr"]]))
        ctx.emit("motor.thal_hz", float(r[self.node_index["thal_motor"]]))
        ctx.emit("motor.ctx_hz", float(r[self.node_index["ctx_motor"]]))
        ctx.emit("motor.pathway_balance", self.pathway_balance(state))
        ctx.emit("da.striatum_uM", float(state.y[self._sl_pool][0]))
        for i, n in enumerate(self.nodes):
            ctx.emit(f"neural.rate.{n.name}", float(r[i]))
        for k, p in enumerate(self.pools):
            ctx.emit(f"transmitter.{p.name}", float(state.y[self._sl_pool][k]))
        if self._sl_store is not None:
            sv = state.y[self._sl_store]
            for n, k in enumerate(self._store_idx):
                ctx.emit(f"store.{self.pools[k].name}", float(sv[n]))

        if not self.plasticity or th["plasticity_rate"] <= 0:
            return
        r = state.get("neural.rate")
        w = state.get("neural.wplastic")
        # Plasticity is gated by the *receptor response*, not by the dopamine
        # concentration.  Under D2 blockade extracellular dopamine rises, but it
        # cannot act on an occupied receptor; gating on concentration would make
        # an antagonist mimic an agonist at the synapse.  Direct-pathway
        # potentiation follows D1 activation; indirect-pathway potentiation
        # follows the *loss* of D2 activation, since D2 signalling is what
        # permits depression there.
        resp = ctx.fast.get("responses") if ctx.fast else None
        if resp is None and self.receptor is not None:
            resp = self.receptor.responses(
                state.y, ctx.theta.get("receptor.v1", {}).get("transducer_slope", 1.0),
                ctx)
        gate = {}
        if resp is not None and self.receptor is not None:
            base = self.receptor.baseline_responses(ctx)
            for key, site in (("d1", "D1@dorsal_striatum"),
                              ("d2", "D2@dorsal_striatum"),
                              ("d1a", "D1@nucleus_accumbens"),
                              ("d2a", "D2@nucleus_accumbens")):
                j = self.receptor.index.get(site)
                gate[key] = float(resp[j] - base[j]) if j is not None else 0.0
        bound = th["weight_bound"]
        gate_for = {0: gate.get("d1", 0.0), 1: -gate.get("d2", 0.0),
                    2: gate.get("d1a", 0.0), 3: -gate.get("d2a", 0.0)}
        for n, (si, di, sign) in enumerate(self.plastic_idx):
            pre = r[si] / max(self._r0[si], 1e-6)
            post = r[di] / max(self._r0[di], 1e-6)
            w0 = self._w0[n]
            g = gate_for.get(n, 0.0)
            dw = (
                th["plasticity_rate"] * pre * post * np.tanh(4.0 * g)
                - th["plasticity_decay"] * (w[n] - w0) / max(abs(w0), 1e-9)
            ) * dt
            new = w[n] + dw * w0
            lo, hi = sorted((w0 * (1 - bound), w0 * (1 + bound)))
            w[n] = float(np.clip(new, lo, hi))
            self.W[di, si] = w[n]
        state.set("neural.wplastic", w)

    # ---- readouts -------------------------------------------------------
    def pathway_balance(self, state: OrganismState) -> float:
        """Direct-minus-indirect striatal drive, normalised to baseline.

        Positive values favour movement initiation; negative values favour
        suppression.  This is the quantity that maps most directly onto
        drug-induced motor phenotypes.
        """
        r = state.get("neural.rate")
        d1 = r[self.node_index["D1_MSN"]] / max(self._r0[self.node_index["D1_MSN"]], 1e-9)
        d2 = r[self.node_index["D2_MSN"]] / max(self._r0[self.node_index["D2_MSN"]], 1e-9)
        return float(d1 - d2)

    def table(self, state: OrganismState) -> list[dict]:
        r = state.get("neural.rate")
        rows = []
        for i, n in enumerate(self.nodes):
            rows.append({
                "node": n.name,
                "site": n.site,
                "rate_hz": round(float(r[i]), 3),
                "baseline_hz": n.baseline_hz,
                "fold_baseline": round(float(r[i]) / max(n.baseline_hz, 1e-9), 3),
            })
        return rows

    def transmitter_table(self, state: OrganismState, ctx: Context) -> list[dict]:
        vals = state.y[self._sl_pool]
        rows = []
        for k, p in enumerate(self.pools):
            rows.append({
                "transmitter": p.ligand,
                "pool": p.name,
                "site": p.primary_site,
                "concentration_uM": round(float(vals[k]), 6),
                "basal_uM": round(p.basal_uM, 6),
                "fold_basal": round(float(vals[k] / max(p.basal_uM, 1e-12)), 4),
            })
            if self._sl_store is not None and k in set(self._store_idx.tolist()):
                n = int(np.where(self._store_idx == k)[0][0])
                rows[-1]["tissue_nmol_per_g"] = p.tissue_nmol_per_g
                rows[-1]["store_fraction"] = round(
                    float(state.y[self._sl_store][n]), 4)
        return rows

    def pool_report(self) -> dict:
        return {
            "nodes": len(self.nodes),
            "connections": len(CONNECTIONS),
            "transmitter_pools": len(self.pools),
            "pools": [
                {"name": p.name, "ligand": p.ligand,
                 "source_node": p.source_node,
                 "transporter": p.transporter,
                 "enzymes": list(p.enzymes),
                 "autoreceptor": p.autoreceptor,
                 "control_site": p.primary_site}
                for p in self.pools
            ],
        }
