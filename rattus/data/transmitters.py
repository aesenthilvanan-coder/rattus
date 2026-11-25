"""Extracellular transmitter pools.

Every modelled neurotransmitter is a state variable, not a constant.  A pool is
defined by where it is released, which cell group releases it, how it is
cleared, and which autoreceptor controls its own release.  That is enough for
several whole drug classes to work mechanistically rather than by assertion:

* a **reuptake inhibitor** raises the pool by increasing the apparent Michaelis
  constant of its transporter, which saturates and is opposed by the
  autoreceptor,
* a **substrate releaser** raises it by reversing the transporter, which is far
  less self-limiting, so the two produce different dose-response shapes from
  the same affinity,
* a **monoamine oxidase inhibitor** raises it by removing a clearance term
  rather than by touching release at all, and therefore acts on every pool
  that enzyme serves,
* an **acetylcholinesterase inhibitor** does the same for acetylcholine,
* an **autoreceptor antagonist** raises it by removing the brake, with no
  effect on clearance.

Adenosine is the exception: it has no neuronal source in this model.  It
accumulates as a function of neural activity, which is what makes the
adenosine system a readout of prior wakefulness and gives caffeine an effect
that depends on how active the animal has been.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Pool:
    """One extracellular transmitter pool."""

    name: str
    ligand: str
    #: anatomical sites this pool supplies; empty means "every remaining site
    #: whose endogenous ligand is this one"
    regions: tuple[str, ...] = ()
    #: firing-rate node whose activity drives release; None for adenosine,
    #: whose source is metabolic rather than synaptic
    source_node: str | None = None
    #: resting extracellular concentration, uM
    basal_uM: float = 0.001
    #: saturable clearance capacity, uM/s, and its Michaelis constant, uM
    vmax: float = 1.0
    km: float = 0.2
    #: non-saturable loss, 1/s; keeps the pool finite when transport saturates
    diffusion: float = 0.05
    #: transporter target whose blockade raises the pool
    transporter: str | None = None
    #: enzyme targets whose inhibition raises the pool
    enzymes: tuple[str, ...] = ()
    #: autoreceptor target that suppresses this pool's own release
    autoreceptor: str | None = None
    #: fraction of release suppressed at a full autoreceptor response
    autoreceptor_gain: float = 0.6
    #: fraction of basal appearance that is independent of impulse flow
    leak_fraction: float = 0.10
    #: the site at which transporter, enzyme and autoreceptor occupancy are read
    control_site: str = ""
    note: str = ""

    @property
    def primary_site(self) -> str:
        return self.control_site or (self.regions[0] if self.regions else "")


def pools() -> list[Pool]:
    return [
        # ---- dopamine ---------------------------------------------------
        Pool("DA_dorsal_striatum", "dopamine", ("dorsal_striatum",),
             "DA_SNc", basal_uM=0.0100, vmax=4.0, km=0.20,
             transporter="DAT", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.75, control_site="dorsal_striatum",
             note="the densest dopamine terminal field in the brain"),
        Pool("DA_accumbens", "dopamine", ("nucleus_accumbens",),
             "DA_VTA", basal_uM=0.0080, vmax=2.8, km=0.20,
             transporter="DAT", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.70, control_site="nucleus_accumbens"),
        Pool("DA_cortex", "dopamine",
             ("prefrontal_cortex", "cingulate_cortex", "insular_cortex",
              "somatosensory_cortex", "motor_cortex"),
             "DA_VTA", basal_uM=0.0008, vmax=0.12, km=0.20,
             transporter="NET", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.50, control_site="prefrontal_cortex",
             note="cortical dopamine is cleared largely by the noradrenaline "
                  "transporter, which is why a selective NET inhibitor raises "
                  "cortical dopamine without touching the striatum"),
        Pool("DA_midbrain", "dopamine", ("substantia_nigra", "vta"),
             "DA_SNc", basal_uM=0.0060, vmax=1.2, km=0.20,
             transporter="DAT", enzymes=("MAO_A",), autoreceptor="D2",
             autoreceptor_gain=0.70, control_site="substantia_nigra",
             note="somatodendritic release, where the autoreceptor brake acts "
                  "on firing rather than on terminal release"),
        Pool("DA_extrastriatal", "dopamine", (),
             "DA_VTA", basal_uM=0.0020, vmax=0.30, km=0.20,
             transporter="DAT", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.40, control_site="amygdala",
             note="catch-all for every remaining dopaminergic site, including "
                  "the pituitary, where the tuberoinfundibular projection "
                  "sets prolactin"),
        # ---- serotonin ---------------------------------------------------
        Pool("5HT_forebrain", "serotonin", (),
             "raphe", basal_uM=0.0015, vmax=0.35, km=0.17,
             transporter="SERT", enzymes=("MAO_A",), autoreceptor="5HT1A",
             autoreceptor_gain=0.65, control_site="raphe"),
        # ---- noradrenaline -----------------------------------------------
        Pool("NE_forebrain", "norepinephrine", (),
             "LC", basal_uM=0.0020, vmax=0.30, km=0.20,
             transporter="NET", enzymes=("MAO_A", "COMT"),
             autoreceptor="A2A_adr", autoreceptor_gain=0.70,
             control_site="prefrontal_cortex",
             note="the alpha-2A autoreceptor is why clonidine lowers "
                  "noradrenergic tone and yohimbine raises it"),
        # ---- acetylcholine -----------------------------------------------
        Pool("ACh_striatum", "acetylcholine",
             ("dorsal_striatum", "nucleus_accumbens"),
             "chol_int", basal_uM=0.030, vmax=60.0, km=2.0, diffusion=0.5,
             enzymes=("ACHE",), autoreceptor="M2", autoreceptor_gain=0.55,
             control_site="dorsal_striatum",
             note="hydrolysis is fast enough that cholinesterase inhibition is "
                  "the dominant way to raise this pool"),
        Pool("ACh_cortex", "acetylcholine", (),
             "PPN", basal_uM=0.030, vmax=20.0, km=2.0, diffusion=0.5,
             enzymes=("ACHE",), autoreceptor="M2", autoreceptor_gain=0.50,
             control_site="prefrontal_cortex"),
        # ---- histamine ---------------------------------------------------
        Pool("HA_forebrain", "histamine", (),
             "TMN", basal_uM=0.0010, vmax=0.20, km=0.20,
             enzymes=("MAO_B",), autoreceptor="H3", autoreceptor_gain=0.60,
             control_site="prefrontal_cortex",
             note="the H3 autoreceptor is the target of the wake-promoting "
                  "inverse agonists"),
        # ---- adenosine ---------------------------------------------------
        Pool("ADO_forebrain", "adenosine", (),
             None, basal_uM=0.200, vmax=1.5, km=1.0, diffusion=0.02,
             control_site="prefrontal_cortex", leak_fraction=0.35,
             note="no synaptic source: it accumulates with neural metabolic "
                  "activity, which is what makes it a record of prior "
                  "wakefulness and gives caffeine an activity-dependent effect"),
    ]


#: nodes whose firing stands for forebrain metabolic demand, used as the
#: adenosine source
ADENOSINE_SOURCE_NODES = ("ctx_motor", "ctx_pfc", "ctx_sensory", "CA1",
                          "D1_MSN", "D2_MSN")


def assign(site_ligand: list[tuple[str, str]]) -> list[int]:
    """Map each receptor population to the pool that supplies its agonist.

    ``site_ligand`` is a list of (site, ligand) in receptor-population order.
    A pool that names regions claims those; one that names none is the
    catch-all for its ligand.  A population whose ligand has no pool at all
    gets -1 and keeps a static tone.
    """
    ps = pools()
    by_region: dict[tuple[str, str], int] = {}
    catch_all: dict[str, int] = {}
    for k, p in enumerate(ps):
        if p.regions:
            for r in p.regions:
                by_region[(p.ligand, r)] = k
        else:
            catch_all.setdefault(p.ligand, k)
    out = []
    for site, ligand in site_ligand:
        if not ligand:
            out.append(-1)
            continue
        k = by_region.get((ligand, site))
        if k is None:
            k = catch_all.get(ligand, -1)
        out.append(k)
    return out
