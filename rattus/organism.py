"""The assembled organism, and the experiment that runs on it.

One object owns the whole stack: identity, the fourteen-subsystem engine set,
the shared state, the clock, the causal trace and the parameter audit.  A
researcher registers an intervention and runs it; nothing below this level
needs to be coordinated by hand.

The critical ordering property is that *nothing* downstream of the molecular
engine is given the compound's identity.  The behaviour engine cannot see which
drug was administered; it sees striatal pathway balance, dopamine tone,
cortical Gq drive, co-contraction and fatigue.  That is what makes a prediction
for a never-tested molecule a consequence of simulated biology rather than a
lookup, and it is enforced structurally rather than by convention.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .chem import stable_hash32, Compound
from .core.engine import table_over_history
from .core.orchestrator import Invariant, Orchestrator, RunReport
from .core.provenance import CausalTrace, Confidence, Evidence
from .core.state import OrganismState
from .data import reference as ref
from .engines.behaviour import BehaviourEngine, CognitiveEngine
from .engines.biomechanics import BiomechanicsEngine, LimbGeometry
from .engines.cellular import CellularEngine, default_populations
from .engines.environment import Arena, EnvironmentEngine, SensoryEngine
from .engines.endocrine import EndocrineEngine
from .engines.genome import GenomeEngine
from .engines.immune import ImmuneEngine
from .engines.molecular import Interaction, MolecularEngine
from .engines.neural import NeuralEngine
from .engines.nociception import NociceptionEngine
from .engines.pharmacokinetics import (
    Dose,
    PharmacokineticsEngine,
    derive_disposition,
)
from .engines.receptor import ReceptorEngine
from .engines.systemic import SystemicEngine

Resolution = Literal["molecular", "cellular", "organ", "integrated"]


# ---------------------------------------------------------------------------
# specification objects
# ---------------------------------------------------------------------------


@dataclass
class Individual:
    """The biological identity of one virtual animal.

    Two animals with the same genome are not the same organism: receptor
    density, transmitter tone, clearance capacity and prior experience all
    differ.  Those differences enter as sampled parameter values, which is why
    a population study is a distribution of individuals rather than one
    average animal with error bars bolted on.
    """

    individual_id: str = "RATTUS-RN-0001"
    sex: Literal["male", "female"] = "male"
    age_days: int = 70
    body_weight_kg: float = 0.25
    strain: str = "Sprague-Dawley"
    genotype: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "individual_id": self.individual_id,
            "species": "Rattus norvegicus",
            "strain": self.strain,
            "sex": self.sex,
            "age_days": self.age_days,
            "body_weight_kg": self.body_weight_kg,
            "genotype": self.genotype or "reference",
            "seed": self.seed,
        }


@dataclass
class DoseSpec:
    mg_per_kg: float
    route: str = "ip"
    at_hours: float = 0.0
    infusion_hours: float = 0.0
    label: str = ""


@dataclass
class ImmuneChallenge:
    """A non-pharmacological intervention: an inflammatory challenge.

    Included so that the platform can be asked what a stimulus that is not a
    receptor ligand does.  The organism answers through the same chain: a
    cytokine response, a temperature set-point shift, a change in monoamine
    release, and a behavioural consequence.
    """

    agent: str = "LPS"
    dose_ug_per_kg: float = 100.0
    at_hours: float = 0.0


@dataclass
class CompoundSpec:
    """A compound as a researcher supplies it: structure plus whatever is known."""

    name: str
    smiles: str
    doses: list[DoseSpec] = field(default_factory=list)
    #: optional measured values that override the structure-derived priors
    measured_fu_plasma: float | None = None
    measured_clint_ml_min: float | None = None
    #: Measured first-order hydrolysis half-life in rat blood, minutes.  Left
    #: unset, the reference table is consulted and the route stays off if the
    #: compound is not in it: a rate on an elimination route is never guessed.
    measured_blood_hydrolysis_t_half_min: float | None = None
    measured_kp_uu_brain: float | None = None
    #: measured affinities, {target: pKi}; these override the QSAR entirely
    measured_pki: dict[str, float] = field(default_factory=dict)
    #: measured Black-Leff efficacies, {target: tau}
    measured_tau: dict[str, float] = field(default_factory=dict)
    #: inflammatory challenges delivered alongside, or instead of, a compound
    immune_challenges: list[ImmuneChallenge] = field(default_factory=list)
    #: Nociceptive preparation: "naive", "inflamed" or "nerve_injury".
    #:
    #: It belongs to the experiment rather than to the drug, and it is not a
    #: cosmetic label.  A gabapentinoid reverses nerve-injury allodynia and
    #: does nothing to a naive tail flick; a cyclooxygenase inhibitor raises
    #: an inflamed threshold and leaves a naive one alone.  Those
    #: dissociations are the content of the analgesia literature, so a model
    #: that ran one preparation would be scoring a different experiment from
    #: the one each paper did.
    nociceptive_preparation: str = "naive"
    note: str = ""

    @property
    def is_vehicle(self) -> bool:
        return not self.smiles or not self.doses

    @property
    def is_null(self) -> bool:
        """True when nothing at all is administered."""
        return self.is_vehicle and not self.immune_challenges


VEHICLE = CompoundSpec(name="vehicle", smiles="", doses=[],
                       note="no compound administered")


@dataclass
class ExperimentConfig:
    duration_hours: float = 2.0
    resolution: Resolution = "integrated"
    #: "quasistatic" reduces circuit and transmitter dynamics to their fixed
    #: point, which is correct for exposures that change over minutes; use
    #: "dynamic" when sub-second firing transients are the question
    neural_mode: Literal["quasistatic", "dynamic"] = "quasistatic"
    record_hz: float = 0.05
    max_macro_dt: float = 5.0
    rtol: float = 3e-5
    plasticity: bool = True
    genome_feedback: bool = True
    #: hard ceiling on real time for one run; a run that exhausts it stops and
    #: says so rather than continuing indefinitely
    wall_budget_s: float | None = 900.0
    #: sample every parameter from its prior instead of using nominal values
    perturb_parameters: bool = False
    #: draw affinity and efficacy from the molecular model's posterior rather
    #: than taking its mean; this is the structural-prediction uncertainty term
    sample_affinity: bool = False
    arena: Arena | None = None
    behaviour: bool = True
    calibrate_biomechanics: bool = True
    observation_window_hours: tuple[float, float] | None = None
    check_invariants: bool = True
    #: Reuse one LSODA integrator across macro intervals rather than
    #: constructing one per interval.  On by default because the per-interval
    #: construction retains about 2 MB it never returns, which is what stopped
    #: whole-corpus passes completing; exposed so a test can compare the two
    #: trajectories and so a run can opt out if the reused path ever declines
    #: intervals.
    reuse_integrator: bool = True

    @property
    def duration_s(self) -> float:
        return self.duration_hours * 3600.0


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    individual: dict
    compound: dict | None
    interactions: list[dict]
    disposition: dict | None
    exposure: dict
    occupancy: list[dict]
    cellular: list[dict]
    genes: list[dict]
    neural: list[dict]
    transmitters: list[dict]
    systemic: dict
    endocrine: dict
    immune: dict
    nociception: dict
    ethogram: list[dict]
    behaviour: dict
    environment: dict
    cognition: dict
    gait: dict
    trace: list[dict]
    confidence: str
    limiting_steps: list[dict]
    run: dict
    audit_summary: dict
    timeseries: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "timeseries"}
        d["timeseries_available"] = sorted(self.timeseries)
        return d

    def endpoint(self, name: str) -> float | None:
        for bucket in (self.behaviour, self.systemic, self.endocrine,
                       self.immune, self.nociception, self.exposure,
                       self.cognition, self.environment):
            if isinstance(bucket, dict) and name in bucket:
                v = bucket[name]
                return float(v) if isinstance(v, (int, float)) else None
        return None


# ---------------------------------------------------------------------------
# the organism
# ---------------------------------------------------------------------------


class VirtualRat:
    """A coordinated computational organism that an intervention can be run on."""

    #: engines included at each resolution, in the order they are assembled
    RESOLUTION_ENGINES = {
        "molecular": ("pk", "receptor"),
        "cellular": ("pk", "receptor", "cellular", "genome"),
        "organ": ("pk", "receptor", "cellular", "genome", "neural", "systemic",
                  "endocrine", "immune", "nociception"),
        "integrated": ("pk", "receptor", "cellular", "genome", "neural", "systemic",
                       "endocrine", "immune", "nociception", "biomechanics",
                       "environment", "sensory", "cognitive", "behaviour"),
    }

    def __init__(self, individual: Individual | None = None,
                 molecular: MolecularEngine | None = None,
                 affinity_csv: str | None = None):
        self.individual = individual or Individual()
        rows = ref.load_affinity_csv(affinity_csv) if affinity_csv else None
        self.molecular = molecular or MolecularEngine(affinity_rows=rows)
        self._last: dict[str, Any] = {}

    # ---- intervention registration --------------------------------------
    def register(self, spec: CompoundSpec, *, sample: bool = False,
                 rng: np.random.Generator | None = None
                 ) -> tuple[Compound | None, list[Interaction]]:
        """Step 1 and 2 of an experiment: identity, then molecular characterisation.

        The researcher supplies a structure.  No behavioural outcome is
        required, and none is accepted.
        """
        if spec.is_vehicle:
            return None, []
        cmp = self.molecular.register(spec.name, spec.smiles)
        # A stable hash, for the same reason the fingerprint uses one: a
        # compound identifier that changes between processes is not an
        # identifier.  This one appeared in run reports and in the cache keys
        # that are meant to tell two runs apart.
        cmp.compound_id = (
            f"RATTUS-CMP-{stable_hash32(spec.smiles) % 10**8:08d}")
        inter = self.molecular.profile(cmp, rng=rng, sample=sample)
        if sample and rng is not None:
            # efficacy is drawn from its own, much wider, distribution
            for i in inter:
                i.tau = float(rng.normal(i.tau, i.tau_sd))
                i.mechanism = self.molecular._mechanism(
                    i.target, i.tau, i.releaser_efficacy)
        # measured values replace predictions outright, and are relabelled so
        # the trace shows which links rest on measurement
        if spec.measured_pki:
            by_target = {i.target: i for i in inter}
            for tgt, pki in spec.measured_pki.items():
                if tgt not in ref.TARGETS:
                    continue
                if tgt in by_target:
                    i = by_target[tgt]
                    i.pKi = float(pki)
                    i.pKi_sd = 0.1
                    i.KD_nM = 10 ** (-pki) * 1e9
                    i.koff = i.kon * 10 ** (-pki)
                    i.confidence = Confidence.HIGH
                    i.evidence = Evidence.MEASURED
                    i.notes.append("affinity supplied as a measurement")
                else:
                    th = self.molecular.params.nominal()
                    kon = th["kon_diffusion_limit"] * th["kon_efficiency"]
                    inter.append(Interaction(
                        target=tgt, pKi=float(pki), pKi_sd=0.1,
                        KD_nM=10 ** (-pki) * 1e9, kon=kon,
                        koff=kon * 10 ** (-pki), tau=0.0, tau_sd=1.0,
                        mechanism="binding_only_unknown_efficacy",
                        releaser_efficacy=0.0, release_ec50_nM=0.0,
                        similarity=1.0,
                        confidence=Confidence.MODERATE,
                        evidence=Evidence.MEASURED,
                        notes=["affinity supplied as a measurement"]))
        for tgt, tau in spec.measured_tau.items():
            for i in inter:
                if i.target == tgt:
                    i.tau = float(tau)
                    i.tau_sd = 0.1
                    i.mechanism = self.molecular._mechanism(tgt, float(tau),
                                                            i.releaser_efficacy)
                    i.confidence = Confidence.HIGH
                    i.notes.append("efficacy supplied as a measurement")
        inter.sort(key=lambda i: -i.pKi)
        return cmp, inter

    # ---- assembly --------------------------------------------------------
    def build(self, spec: CompoundSpec, config: ExperimentConfig
              ) -> tuple[Orchestrator, dict]:
        rng = np.random.default_rng(self.individual.seed)
        cmp, inter = self.register(spec, sample=config.sample_affinity, rng=rng)
        bw = self.individual.body_weight_kg
        disp = None
        doses: list[Dose] = []
        if cmp is not None:
            disp = derive_disposition(
                cmp, bw_kg=bw,
                measured_fu=spec.measured_fu_plasma
                or ref.FU_PLASMA_REFERENCE.get(spec.name.lower()),
                measured_clint_ml_min=spec.measured_clint_ml_min,
                measured_kp_uu=spec.measured_kp_uu_brain,
                # the blood hydrolysis route turns on only where a rate was
                # measured; see ref.BLOOD_HYDROLYSIS_HALF_LIFE_MIN
                measured_blood_hydrolysis_half_life_min=(
                    spec.measured_blood_hydrolysis_t_half_min
                    or ref.BLOOD_HYDROLYSIS_HALF_LIFE_MIN.get(
                        spec.name.lower())),
            )
            for d in spec.doses:
                doses.append(Dose.mg_per_kg(
                    d.mg_per_kg, cmp.mw, bw_kg=bw, route=d.route,
                    t_start=d.at_hours * 3600.0,
                    duration=d.infusion_hours * 3600.0,
                    label=d.label or f"{d.mg_per_kg} mg/kg {d.route}"))

        want = set(self.RESOLUTION_ENGINES[config.resolution])
        pk = PharmacokineticsEngine(cmp, disp, doses, bw_kg=bw)
        rec = ReceptorEngine(inter, pk=pk)
        engines: list[Any] = [pk, rec]
        cell = gen = neu = sysm = bio = env = sen = cog = beh = None
        endo = imm = None
        if "cellular" in want:
            cell = CellularEngine(receptor=rec)
            engines.append(cell)
        if "genome" in want and cell is not None:
            gen = GenomeEngine(cellular=cell, receptor=rec,
                               genotype=self.individual.genotype,
                               receptor_feedback=config.genome_feedback)
            engines.append(gen)
        if "neural" in want:
            neu = NeuralEngine(cellular=cell, receptor=rec,
                               plasticity=config.plasticity,
                               mode=config.neural_mode)
            engines.append(neu)
        if "systemic" in want:
            sysm = SystemicEngine(receptor=rec, bw_kg=bw)
            engines.append(sysm)
        if "endocrine" in want:
            endo = EndocrineEngine(receptor=rec, bw_kg=bw)
            engines.append(endo)
        if "immune" in want:
            imm = ImmuneEngine(receptor=rec, challenges=[
                {"agent": c.agent, "dose_ug_per_kg": c.dose_ug_per_kg,
                 "at_hours": c.at_hours} for c in spec.immune_challenges])
            engines.append(imm)
        noci = None
        if "nociception" in want:
            noci = NociceptionEngine(
                receptor=rec, preparation=spec.nociceptive_preparation)
            engines.append(noci)
        if "biomechanics" in want:
            bio = BiomechanicsEngine(body_mass_kg=bw,
                                     calibrate=config.calibrate_biomechanics)
            engines.append(bio)
        if "environment" in want:
            env = EnvironmentEngine(arena=config.arena or Arena())
            sen = SensoryEngine()
            engines += [env, sen]
        if "cognitive" in want:
            arena = config.arena or Arena()
            cog = CognitiveEngine(arena_cm=arena.width_cm)
            engines.append(cog)
        if "behaviour" in want and config.behaviour:
            beh = BehaviourEngine()
            engines.append(beh)

        orc = Orchestrator(
            engines,
            rng=np.random.default_rng(self.individual.seed),
            config={"identity": self.individual.as_dict(),
                    "baseline_motor_drive_hz": 10.0},
            max_macro_dt=config.max_macro_dt,
            record_hz=config.record_hz,
            rtol=config.rtol,
            reuse_integrator=config.reuse_integrator,
        )
        orc.sample_parameters(perturb=config.perturb_parameters)
        orc.initialise()
        if config.check_invariants and cmp is not None:
            orc.add_invariant(Invariant(
                "parent_drug_mass_balance",
                lambda s, c, pk=pk: pk.mass_balance_error(s),
                tol=1e-6,
                description="administered parent drug must equal the sum over "
                            "compartments plus what has been cleared",
            ))
        handles = {"pk": pk, "receptor": rec, "cellular": cell, "genome": gen,
                   "neural": neu, "systemic": sysm, "endocrine": endo,
                   "immune": imm, "nociception": noci, "biomechanics": bio,
                   "environment": env, "sensory": sen, "cognitive": cog,
                   "behaviour": beh, "compound": cmp, "interactions": inter,
                   "disposition": disp, "doses": doses, "spec": spec}
        return orc, handles

    # ---- the experiment --------------------------------------------------
    def run(self, spec: CompoundSpec | None = None,
            config: ExperimentConfig | None = None,
            *, progress: bool = False) -> SimulationResult:
        spec = spec or VEHICLE
        config = config or ExperimentConfig()
        orc, h = self.build(spec, config)
        t0 = time.perf_counter()
        cb = (lambda f: print(f"  {f*100:3.0f}%", flush=True)) if progress else None
        report = orc.run(config.duration_s, progress=cb,
                         wall_budget_s=config.wall_budget_s)
        wall = time.perf_counter() - t0
        res = self._collect(orc, h, config, report, wall)
        self._last = {"orchestrator": orc, "handles": h, "result": res}
        return res

    # ---- reporting -------------------------------------------------------
    def _collect(self, orc: Orchestrator, h: dict, config: ExperimentConfig,
                 report: RunReport, wall: float) -> SimulationResult:
        st = orc.state
        ctx = orc.ctx
        pk = h["pk"]
        cmp: Compound | None = h["compound"]
        warnings: list[str] = []

        exposure: dict[str, Any] = {}
        ts: dict[str, Any] = {}
        if cmp is not None:
            conc = pk.concentrations(st)
            exposure = {
                "dose_mg_per_kg": sum(d.mg_per_kg for d in h["spec"].doses),
                "routes": sorted({d.route for d in h["spec"].doses}),
                "plasma_total_uM_final": round(conc["plasma"], 5),
                "plasma_unbound_uM_final": round(pk.unbound_plasma_uM(st), 6),
                "brain_total_uM_final": round(conc["brain"], 5),
                "brain_unbound_uM_final": round(pk.unbound_brain_uM(st), 6),
                "liver_total_uM_final": round(conc["liver"], 5),
                "fraction_dose_cleared": round(
                    (st.at("pk.amount", "cleared_hepatic")
                     + st.at("pk.amount", "cleared_renal"))
                    / max(st.scalar("pk.administered"), 1e-12), 4),
                "mass_balance_error": float(f"{pk.mass_balance_error(st):.2e}"),
            }
            times, amts = st.trajectory("pk.amount")
            from .engines.pharmacokinetics import COMPARTMENTS
            ip = list(COMPARTMENTS).index("plasma")
            ib = list(COMPARTMENTS).index("brain")
            cp = amts[:, ip] / pk.V["plasma"]
            cb = amts[:, ib] / pk.V["brain"]
            ts["time_h"] = (times / 3600.0).round(5).tolist()
            ts["plasma_uM"] = cp.round(6).tolist()
            ts["brain_uM"] = cb.round(6).tolist()
            k = int(np.argmax(cp))
            exposure["plasma_cmax_uM"] = round(float(cp.max()), 5)
            exposure["plasma_tmax_h"] = round(float(times[k] / 3600.0), 4)
            exposure["plasma_auc_uM_h"] = round(
                float(np.trapezoid(cp, times / 3600.0)), 5)
            exposure["brain_auc_uM_h"] = round(
                float(np.trapezoid(cb, times / 3600.0)), 5)
            if cp.max() > 0 and cp[-1] > 0.6 * cp.max():
                warnings.append(
                    "plasma concentration is still near its maximum at the end of "
                    "the simulation; the elimination phase is not covered, so AUC "
                    "and any cumulative endpoint are truncated")

        occ = h["receptor"].occupancy_table(st, ctx) if h["receptor"] else []
        if h["receptor"] is not None and cmp is not None:
            # Occupancy over time, so that an observation made at a stated
            # interval after dosing is read over that interval rather than at
            # whatever time the run happens to end at.
            to, oo = h["receptor"].drug_occupancy_trajectory(st)
            # A compound's panel runs to hundreds of populations and it is
            # negligibly bound at most of them; a series that never leaves the
            # fourth decimal place is not a prediction anyone reads, and
            # keeping them all put thirty megabytes of zeros into a
            # ninety-seven-run scorecard cache.  A site left out is read as
            # zero occupancy by the reader, which is what it is.
            keep = {k: v for k, v in oo.items() if float(v.max()) >= 1e-3}
            if keep:
                # Thinned in time as well.  The reader takes a statistic over
                # a window tens of minutes wide and these curves are smooth,
                # so every twentieth of a second of solver output is storage,
                # not information: a hundred and twenty points spans the run
                # at worst a minute apart and moves a window mean by less than
                # a part in a thousand, while clozapine's hundred and
                # seventy-three occupied sites at the full rate are half a
                # megabyte in every cached run.
                sel = (np.linspace(0, len(to) - 1, 120).round().astype(int)
                       if len(to) > 120 else np.arange(len(to)))
                sel = np.unique(sel)
                ts["occupancy_time_h"] = (to[sel] / 3600.0).round(5).tolist()
                for key, series in keep.items():
                    ts[f"occupancy_{key}"] = series[sel].round(4).tolist()
        cells = h["cellular"].table(st, ctx) if h["cellular"] else []
        genes = h["genome"].table(st) if h["genome"] else []
        neural = h["neural"].table(st) if h["neural"] else []
        trans = h["neural"].transmitter_table(st, ctx) if h["neural"] else []
        systemic = h["systemic"].table(st, ctx) if h["systemic"] else {}
        endocrine = h["endocrine"].table(st, ctx) if h["endocrine"] else {}
        immune = h["immune"].table(st, ctx) if h["immune"] else {}
        noci = h["nociception"].table(st, ctx) if h["nociception"] else {}
        behaviour = h["behaviour"].endpoints(st, ctx) if h["behaviour"] else {}
        ethogram = h["behaviour"].ethogram_summary(st) if h["behaviour"] else []
        environment = h["environment"].summary(st) if h["environment"] else {}
        cognition = h["cognitive"].summary(st) if h["cognitive"] else {}
        gait = h["biomechanics"].gait_report(ctx) if h["biomechanics"] else {}

        if h["neural"]:
            tt, rr = st.trajectory("neural.rate")
            ts["neural_time_h"] = (tt / 3600.0).round(5).tolist()
            for i, n in enumerate(h["neural"].nodes):
                ts[f"rate_{n.name}_hz"] = rr[:, i].round(4).tolist()
            td, dd = st.trajectory("neural.transmitter")
            for k, pl in enumerate(h["neural"].pools):
                ts[f"transmitter_{pl.name}_uM"] = dd[:, k].round(7).tolist()

        # The cardiorespiratory, thermal and endocrine tables over the run,
        # for the same reason the transmitter pools and the occupancies are
        # recorded: every corpus row states the window it was measured over,
        # and these engines' readers used to take the final state.
        for handle, prefix in (("systemic", "sys"), ("endocrine", "endo")):
            eng = h[handle]
            if eng is None:
                continue
            te, tab = table_over_history(eng, st, ctx)
            if not tab:
                continue
            ts[f"{prefix}_time_h"] = (te / 3600.0).round(5).tolist()
            for k, series in tab.items():
                ts[f"{prefix}_{k}"] = series.round(5).tolist()

        if h["behaviour"] is not None and h["behaviour"].record_bouts:
            # The ethogram's transition sequence, so a behaviour row can be
            # scored over the interval it states rather than over the whole
            # run.  Thousands of transitions are a hundred kilobytes of JSON,
            # which is less than one of the occupancy tables.
            bt, bs, bend = h["behaviour"].bout_series(
                report.aborted_at if report.aborted_at is not None
                else config.duration_s)
            ts["bout_time_s"] = [round(x, 3) for x in bt]
            ts["bout_state"] = bs
            ts["bout_end_s"] = bend

        if h["biomechanics"] is not None:
            # Cumulative distance over the run.  An open-field row states the
            # interval it was scored over -- (0, 60) minutes for 184 of this
            # corpus's 191 locomotion rows -- while the run goes twenty
            # minutes further, so a reader taking the final total compares an
            # eighty-minute distance with a sixty-minute measurement.  Both
            # animals are diluted the same way, which pulls the *ratio*
            # towards one and so understates every transient stimulant.
            td, dist = st.trajectory("body.distance")
            ts["body_time_h"] = (td / 3600.0).round(5).tolist()
            ts["body_distance_cm"] = dist[:, 0].round(2).tolist()

        if h["nociception"] is not None:
            tn, dn = st.trajectory("noci.drive")
            ts["noci_time_h"] = (tn / 3600.0).round(5).tolist()
            for k, nm in enumerate(h["nociception"].DRIVES):
                ts[f"noci_{nm}_drive"] = dn[:, k].round(6).tolist()
            tsx, dsx = st.trajectory("noci.sensitisation")
            ts["noci_sensitisation"] = dsx[:, 0].round(6).tolist()

        limiting = self._limiting_steps(ctx.trace, h)
        conf = ctx.trace.overall_confidence()

        if report.invariant_violations:
            warnings.append(
                f"{len(report.invariant_violations)} conservation-law violations; "
                "the first was "
                f"{report.invariant_violations[0]['name']} at t="
                f"{report.invariant_violations[0]['t']:.1f} s")
        if report.solver_failures:
            warnings.append(f"{report.solver_failures} solver failures")
        if report.aborted_at is not None:
            warnings.append(report.abort_reason)
        if h["neural"] is not None and getattr(h["neural"],
                                               "fixed_point_failures", 0):
            warnings.append(
                f"{h['neural'].fixed_point_failures} circuit fixed-point solves "
                "did not converge; the network was driven outside the regime "
                "where it has a single stable resting state, and rates in that "
                "window are not reliable")
        if h["neural"] is not None and getattr(h["neural"],
                                               "pool_ceiling_hits", 0):
            warnings.append(
                f"a transmitter pool was held at its concentration ceiling on "
                f"{h['neural'].pool_ceiling_hits} occasions; release exceeded "
                "every clearance route, which means either the dose is outside "
                "the model's range or the releaser parameters are wrong. "
                "Concentrations in that window are a bound, not a prediction")

        audit = orc.audit()
        by_ev: dict[str, int] = {}
        for row in audit:
            by_ev[row["evidence"]] = by_ev.get(row["evidence"], 0) + 1

        return SimulationResult(
            individual=self.individual.as_dict(),
            compound=cmp.summary() if cmp else None,
            interactions=[i.as_dict() for i in h["interactions"]],
            disposition=h["disposition"].as_dict() if h["disposition"] else None,
            exposure=exposure,
            occupancy=occ,
            cellular=cells,
            genes=genes,
            neural=neural,
            transmitters=trans,
            systemic=systemic,
            endocrine=endocrine,
            immune=immune,
            nociception=noci,
            ethogram=ethogram,
            behaviour=behaviour,
            environment=environment,
            cognition=cognition,
            gait=gait,
            trace=ctx.trace.as_dict(),
            confidence=conf.value,
            limiting_steps=limiting,
            run={
                "duration_hours": config.duration_hours,
                "resolution": config.resolution,
                "neural_mode": config.neural_mode,
                "state_variables": orc.layout.size,
                "engines": [e.name for e in orc.engines],
                "macro_steps": report.n_macro_steps,
                "rhs_evaluations": report.n_rhs_evals,
                "rhs_per_simulated_second": round(
                    report.n_rhs_evals / max(config.duration_s, 1e-9), 2),
                "solver_failures": report.solver_failures,
                "stiff_fallbacks": report.stiff_fallbacks,
                "invariant_violations": len(report.invariant_violations),
                "wall_seconds": round(wall, 2),
                "simulated_seconds_completed": round(
                    report.aborted_at if report.aborted_at is not None
                    else config.duration_s, 1),
                "aborted": report.aborted_at is not None,
                "record_hz": round(report.effective_record_hz, 6),
                "record_hz_thinned": report.record_hz_reduced,
                "parameters_perturbed": config.perturb_parameters,
            },
            audit_summary={
                "parameters_total": len(audit),
                "by_evidence": dict(sorted(by_ev.items())),
                "models": sorted({r["model"] for r in audit}),
            },
            timeseries=ts,
            warnings=warnings,
        )

    @staticmethod
    def _limiting_steps(trace: CausalTrace, h: dict) -> list[dict]:
        """The weakest links in the chain, which is what should be reported."""
        out: list[dict] = []
        for i in h["interactions"]:
            if i.confidence.rank >= Confidence.LOW.rank:
                out.append({
                    "step": f"functional efficacy at {i.target}",
                    "reason": "; ".join(i.notes) or "efficacy not inferable from structure",
                    "confidence": i.confidence.value,
                    "nearest_training_similarity": round(i.similarity, 3),
                })
            if i.pKi_sd > 1.0:
                out.append({
                    "step": f"affinity at {i.target}",
                    "reason": f"predictive sd {i.pKi_sd:.2f} log units; "
                              "the query is far from the training chemistry",
                    "confidence": "low",
                    "nearest_training_similarity": round(i.similarity, 3),
                })
        if h["disposition"] is not None:
            prov = h["disposition"].provenance
            if prov.get("CLint_hepatic", "").startswith("assumed"):
                out.append({
                    "step": "hepatic intrinsic clearance",
                    "reason": "predicted from lipophilicity with a three-fold "
                              "spread; this sets the whole exposure scale",
                    "confidence": "low",
                })
            if prov.get("Kp_uu_brain", "").startswith("derived"):
                disp = h["disposition"]
                er = getattr(disp, "efflux_ratio_brain", 1.0)
                if er >= 1.05:
                    reason = (
                        f"predicted from physicochemistry, then divided by a "
                        f"{er:.1f}-fold efflux ratio attributed to "
                        "P-glycoprotein from a structural liability score. "
                        "The score is a published rule rather than a fitted "
                        "one, but whether this molecule is a substrate at all "
                        "is a prediction; a measured Kp,uu replaces it")
                else:
                    reason = ("predicted from physicochemistry by the passive "
                              "model; no efflux liability was attributed, and "
                              "an unrecognised transporter substrate would be "
                              "over-predicted")
                out.append({
                    "step": "unbound brain-to-plasma ratio",
                    "reason": reason,
                    "confidence": "low",
                })
        for s in trace.steps:
            if s["confidence"] in ("low", "speculative"):
                out.append({"step": f"{s['engine']}: {s['statement'][:90]}",
                            "reason": "engine reported reduced confidence",
                            "confidence": s["confidence"]})
        return out


# ---------------------------------------------------------------------------
# contrast against vehicle
# ---------------------------------------------------------------------------


@dataclass
class Contrast:
    """A drug result compared against a vehicle control in the same individual."""

    treated: SimulationResult
    vehicle: SimulationResult
    deltas: dict[str, dict[str, float]]

    def table(self, min_relative: float = 0.02) -> list[dict]:
        rows = []
        for group, items in self.deltas.items():
            for k, v in items.items():
                if abs(v.get("relative", 0.0)) < min_relative and \
                        abs(v.get("absolute", 0.0)) < 1e-9:
                    continue
                rows.append({"group": group, "endpoint": k,
                             "vehicle": v["vehicle"], "treated": v["treated"],
                             "absolute_change": v["absolute"],
                             "relative_change": v["relative"]})
        rows.sort(key=lambda r: -abs(r["relative_change"]))
        return rows


def contrast(treated: SimulationResult, vehicle: SimulationResult) -> Contrast:
    groups = ("behaviour", "systemic", "endocrine", "immune", "cognition",
              "environment")
    deltas: dict[str, dict[str, float]] = {}
    for g in groups:
        a = getattr(vehicle, g) or {}
        b = getattr(treated, g) or {}
        got: dict[str, Any] = {}
        for k in sorted(set(a) & set(b)):
            if not isinstance(a[k], (int, float)) or isinstance(a[k], bool):
                continue
            va, vb = float(a[k]), float(b[k])
            got[k] = {
                "vehicle": round(va, 5),
                "treated": round(vb, 5),
                "absolute": round(vb - va, 5),
                "relative": round((vb - va) / abs(va), 4) if abs(va) > 1e-12
                else (float("inf") if abs(vb - va) > 1e-12 else 0.0),
            }
        deltas[g] = got
    # neural rates, as fold change
    nv = {r["node"]: r["rate_hz"] for r in vehicle.neural}
    nt = {r["node"]: r["rate_hz"] for r in treated.neural}
    deltas["neural_rates_hz"] = {
        k: {"vehicle": nv[k], "treated": nt[k],
            "absolute": round(nt[k] - nv[k], 4),
            "relative": round((nt[k] - nv[k]) / abs(nv[k]), 4) if nv[k] else 0.0}
        for k in sorted(set(nv) & set(nt))
    }
    tv = {f"{r['transmitter']}@{r['site']}": r["concentration_uM"]
          for r in vehicle.transmitters}
    tt = {f"{r['transmitter']}@{r['site']}": r["concentration_uM"]
          for r in treated.transmitters}
    deltas["transmitters_uM"] = {
        k: {"vehicle": tv[k], "treated": tt[k],
            "absolute": round(tt[k] - tv[k], 6),
            "relative": round((tt[k] - tv[k]) / abs(tv[k]), 4) if tv[k] else 0.0}
        for k in sorted(set(tv) & set(tt))
    }
    return Contrast(treated=treated, vehicle=vehicle, deltas=deltas)
