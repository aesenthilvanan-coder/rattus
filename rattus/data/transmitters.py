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
    #: Share of this pool's *resting extracellular* clearance that does not go
    #: through its transporter: enzymatic removal by catechol-O-methyltransferase
    #: acting outside the cell, and loss into the capillary bed.
    #:
    #: It matters because the two routes behave completely differently when a
    #: drug acts on the carrier.  Carrier clearance saturates, with a Michaelis
    #: constant of about 0.2 uM, and a blocker or a substrate releaser takes it
    #: away.  Enzymatic clearance does not: COMT's Michaelis constant for
    #: dopamine is of order a hundred micromolar, two to three orders above
    #: anything this model reaches, so that route is first-order in
    #: concentration and nothing a transporter ligand does can touch it.  A
    #: pool with a large non-carrier share is therefore *buffered* against
    #: transporter pharmacology, and one without is not.
    #:
    #: **Extracellular** is the load-bearing word, and getting it wrong once
    #: cost a scorecard run.  The widely quoted figures -- COMT carrying about
    #: 60% of dopamine turnover in the frontal cortex against about 15% in the
    #: striatum -- are shares of *total* turnover, and in the striatum most of
    #: that is monoamine oxidase working on cytosolic dopamine the carrier has
    #: already recaptured, inside the terminal, which is not a competing
    #: extracellular route and must not be entered here.  The measurement that
    #: does constrain this number is what a COMT inhibitor does to
    #: *extracellular* dopamine: almost nothing in the striatum, a clear rise
    #: in the cortex.  There is also an arithmetic check, which the striatal
    #: value fails if the total-turnover figure is used: a first-order route is
    #: the only one that keeps scaling once the carrier saturates, so at an
    #: elevenfold rise it would destroy more dopamine per hour than the whole
    #: striatal tissue content, against a synthesis flux of 16 to 23 nmol/g/h.
    #:
    #: Zero -- the default -- reproduces the single-route behaviour exactly,
    #: including for the pools that have no transporter at all, where the
    #: saturable route is the enzyme and the enzymes act on it directly.
    noncarrier_share: float = 0.0
    #: Tissue content of this transmitter in the terminal field, nmol/g, from
    #: regional HPLC.  Zero means no store is modelled for this pool, which is
    #: an exact no-op.
    #:
    #: This is what reverse transport draws on, and it is the reason a
    #: releaser's effect is bounded at all.  A terminal cannot export what it
    #: does not contain, and it cannot replace what it exports faster than it
    #: synthesises: those are two measured numbers, and together they cap the
    #: extracellular rise a releaser can produce without any reference to how
    #: hard its carrier is being driven.  The cap is tight -- for dorsal
    #: striatal dopamine it is of order tenfold, which is the order the
    #: measurement sits at -- so leaving it out means a releasing gain is the
    #: only thing setting the magnitude, and that gain then absorbs every
    #: other error in the chain.
    tissue_nmol_per_g: float = 0.0
    #: Fractional turnover of that content per hour, from the decline in
    #: tissue content after synthesis is blocked with alpha-methyl-p-tyrosine.
    #: For striatal dopamine the measured disappearance is 16 to 23 nmol/g per
    #: hour against a content near 65, which is where 0.30 comes from.
    turnover_per_h: float = 0.0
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
             noncarrier_share=0.02,
             tissue_nmol_per_g=65.3, turnover_per_h=0.3,
             transporter="DAT", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.75, control_site="dorsal_striatum",
             note="the densest dopamine terminal field in the brain; uptake "
                  "dominates its extracellular clearance, and a COMT "
                  "inhibitor accordingly does almost nothing to striatal "
                  "extracellular dopamine, which is the measurement this "
                  "share is qualitatively taken from.  Its *value* is not "
                  "that measurement: 0.020 is the largest share this pool's "
                  "own measured content and turnover can pay for at the "
                  "elevenfold rise a releaser produces, which is a tighter "
                  "bound than the dialysis result and is what sets it.  See "
                  "test_noncarrier_share_is_affordable_on_the_mass_budget"),
        Pool("DA_accumbens", "dopamine", ("nucleus_accumbens",),
             "DA_VTA", basal_uM=0.0080, vmax=2.8, km=0.20,
             noncarrier_share=0.018,
             tissue_nmol_per_g=32.6, turnover_per_h=0.3,
             transporter="DAT", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.70, control_site="nucleus_accumbens",
             note="a dense terminal field like the dorsal striatum, and "
                  "given the same non-carrier share for the same reason"),
        Pool("DA_cortex", "dopamine",
             ("prefrontal_cortex", "cingulate_cortex", "insular_cortex",
              "somatosensory_cortex", "motor_cortex"),
             "DA_VTA", basal_uM=0.0008, vmax=0.12, km=0.20,
             noncarrier_share=0.113,
             tissue_nmol_per_g=0.98, turnover_per_h=0.3,
             transporter="NET", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.50, control_site="prefrontal_cortex",
             note="cortical dopamine is cleared largely by the noradrenaline "
                  "transporter, which is why a selective NET inhibitor raises "
                  "cortical dopamine without touching the striatum.  It is "
                  "also the one dopamine pool where the carrier is not the "
                  "main route at all: the cortex has few dopamine "
                  "transporters, COMT is estimated to carry about 60% of "
                  "frontal-cortical dopamine turnover against about 15% in "
                  "the striatum, and about half of basal prefrontal dopamine "
                  "*clearance* is attributed to COMT directly.  Neither of "
                  "those is the number in this field.  Both are shares of "
                  "turnover at rest, and a first-order route is the only one "
                  "that keeps scaling once the carrier saturates, so either "
                  "of them would destroy more dopamine per hour at a "
                  "releaser-driven rise than this sparse terminal field "
                  "contains.  0.113 is the largest share the measured "
                  "cortical content of 0.98 nmol/g and its turnover can pay "
                  "for -- a published figure overruled by a mass balance -- "
                  "and it is still the largest of any pool here, which is the "
                  "qualitative statement the COMT measurements support"),
        Pool("DA_midbrain", "dopamine", ("substantia_nigra", "vta"),
             "DA_SNc", basal_uM=0.0060, vmax=1.2, km=0.20,
             noncarrier_share=0.006,
             tissue_nmol_per_g=3.3, turnover_per_h=0.3,
             transporter="DAT", enzymes=("MAO_A",), autoreceptor="D2",
             autoreceptor_gain=0.70, control_site="substantia_nigra",
             note="somatodendritic release, where the autoreceptor brake acts "
                  "on firing rather than on terminal release"),
        Pool("DA_extrastriatal", "dopamine", (),
             "DA_VTA", basal_uM=0.0020, vmax=0.30, km=0.20,
             noncarrier_share=0.039,
             tissue_nmol_per_g=2.0, turnover_per_h=0.3,
             transporter="DAT", enzymes=("MAO_A", "COMT"), autoreceptor="D2",
             autoreceptor_gain=0.40, control_site="amygdala",
             note="catch-all for every remaining dopaminergic site, including "
                  "the pituitary, where the tuberoinfundibular projection "
                  "sets prolactin"),
        # ---- serotonin ---------------------------------------------------
        Pool("5HT_forebrain", "serotonin", (),
             "raphe", basal_uM=0.0015, vmax=0.35, km=0.17,
             noncarrier_share=0.03,
             tissue_nmol_per_g=2.27, turnover_per_h=0.25,
             transporter="SERT", enzymes=("MAO_A",), autoreceptor="5HT1A",
             autoreceptor_gain=0.65, control_site="raphe",
             note="serotonin is not a catechol, so COMT does not touch it at "
                  "all and the extracellular non-carrier share is as small as "
                  "any pool's here: monoamine oxidase works on what the "
                  "carrier has already recaptured, inside the terminal, "
                  "rather than competing with it outside"),
        # ---- noradrenaline -----------------------------------------------
        Pool("NE_forebrain", "norepinephrine", (),
             "LC", basal_uM=0.0020, vmax=0.30, km=0.20,
             noncarrier_share=0.017,
             tissue_nmol_per_g=1.77, turnover_per_h=0.15,
             transporter="NET", enzymes=("MAO_A", "COMT"),
             autoreceptor="A2A_adr", autoreceptor_gain=0.70,
             control_site="prefrontal_cortex",
             note="the alpha-2A autoreceptor is why clonidine lowers "
                  "noradrenergic tone and yohimbine raises it.  Its "
                  "non-carrier share is low although it shares both its "
                  "carrier and its enzymes with cortical dopamine, because "
                  "COMT inhibition raises cortical dopamine and leaves "
                  "cortical noradrenaline where it was -- the one regional "
                  "measurement that separates the two"),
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
