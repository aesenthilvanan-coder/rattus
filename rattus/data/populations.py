"""Cell population catalogue.

Each population is declared by the *targets it expresses*, not by hand-written
Gs/Gi/Gq lists.  The coupling of each receptor is already stated once, in the
target table, so sorting a population's receptors into cyclase-raising,
cyclase-lowering and calcium-raising arms is derived rather than retyped.  That
removes an entire class of wiring error: a receptor cannot be wired to the
wrong G protein here, and a receptor the population's region does not express
is reported as unavailable instead of silently ignored.

Whether a receptor is present at a population's site is decided by the regional
density map.  Two populations in the same region therefore differ only in the
receptors they are declared to express and in how strongly their excitability
answers to PKA and to calcium, which is where real cell-type specificity lives.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CellSpec:
    name: str
    site: str
    #: target names this population expresses; coupling is looked up
    targets: tuple[str, ...] = ()
    #: tonic cyclase drive relative to a reference cell
    basal_ac: float = 1.0
    #: how strongly PKA raises intrinsic excitability in this cell type
    pka_to_gain: float = 0.6
    #: how strongly the Gq/calcium arm raises excitability
    gq_to_gain: float = 0.5
    #: DARPP-32 feedback strength; non-zero only in striatal projection neurons
    darpp: float = 0.0
    #: ionotropic targets whose blockade reduces excitatory or inhibitory drive
    note: str = ""


AMINERGIC_CORTEX = ("D1", "D2", "5HT1A", "5HT2A", "5HT2C", "5HT6", "5HT7",
                    "A1A", "A1B", "A2A_adr", "B1", "M1", "M2", "M4", "H1",
                    "H2", "A1R", "MOR", "DOR", "KOR", "CB1", "mGluR5",
                    "SIGMA1", "D4")


def catalogue() -> list[CellSpec]:
    """Every modelled cell population, central and peripheral."""
    return [
        # ------------------------------------------------------------------
        # cortical
        # ------------------------------------------------------------------
        CellSpec("pyramidal_motor", "motor_cortex",
                 ("D1", "D2", "5HT2A", "5HT1A", "A1A", "A1R", "M1", "H1",
                  "CB1", "mGluR5", "A2A_adr", "B1", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.45, gq_to_gain=0.60,
                 note="layer V corticospinal output neuron"),
        CellSpec("pyramidal_pfc", "prefrontal_cortex",
                 ("D1", "D2", "D4", "5HT1A", "5HT2A", "5HT7", "A1A", "A1B",
                  "A2A_adr", "M1", "H1", "H3", "A1R", "CB1", "mGluR5",
                  "KOR", "OX1", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.55, gq_to_gain=0.70,
                 note="prefrontal pyramidal neuron; the densest receptor "
                      "complement in the model, which is why so many "
                      "psychoactive compounds reach cognition"),
        CellSpec("pyramidal_sensory", "somatosensory_cortex",
                 ("D1", "5HT2A", "5HT1A", "A1A", "A1B", "A2A_adr", "M1",
                  "M2", "H1", "A1R", "CB1", "mGluR5", "DOR", "NMDA",
                  "GABAA_BZ", "nAChR_a7"),
                 pka_to_gain=0.45, gq_to_gain=0.65),
        CellSpec("pyramidal_cingulate", "cingulate_cortex",
                 ("D1", "D2", "D4", "5HT1A", "5HT2A", "5HT2C", "5HT6",
                  "5HT7", "A1A", "A1B", "A2A_adr", "M1", "M4", "H1", "H2",
                  "H3", "A1R", "CB1", "mGluR5", "MOR", "KOR", "DOR",
                  "SIGMA1", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.50, gq_to_gain=0.65),
        CellSpec("pyramidal_insular", "insular_cortex",
                 ("D1", "5HT1A", "5HT2A", "A2A_adr", "M1", "H1", "A1R",
                  "CB1", "mGluR5", "MOR", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.45, gq_to_gain=0.60),
        CellSpec("pv_interneuron", "prefrontal_cortex",
                 ("5HT2A", "D1", "D2", "M1", "A1A", "NMDA", "GABAA_BZ",
                  "CB1", "A1R"),
                 pka_to_gain=0.35, gq_to_gain=0.80,
                 note="parvalbumin fast-spiking interneuron; its 5-HT2A "
                      "density is why serotonergic agents change cortical "
                      "gain rather than only mean rate"),
        CellSpec("sst_interneuron", "prefrontal_cortex",
                 ("5HT2A", "5HT1A", "M1", "NMDA", "GABAA_BZ", "CB1"),
                 pka_to_gain=0.35, gq_to_gain=0.70),
        CellSpec("pv_interneuron_motor", "motor_cortex",
                 ("5HT2A", "D2", "M1", "NMDA", "GABAA_BZ", "CB1", "A1R"),
                 pka_to_gain=0.35, gq_to_gain=0.80),
        # ------------------------------------------------------------------
        # striatal
        # ------------------------------------------------------------------
        CellSpec("D1_MSN_dorsal", "dorsal_striatum",
                 ("D1", "D5", "M1", "M4", "A1R", "CB1", "mGluR5", "5HT2C",
                  "5HT6", "H2", "H3", "NMDA", "GABAA_BZ", "DOR", "SIGMA1",
                  "Cav1.2"),
                 basal_ac=1.0, pka_to_gain=1.10, darpp=1.0,
                 note="direct-pathway projection neuron"),
        CellSpec("D2_MSN_dorsal", "dorsal_striatum",
                 ("D2", "A2A", "M1", "M4", "A1R", "CB1", "mGluR5", "5HT6",
                  "H2", "H3", "NMDA", "GABAA_BZ", "SIGMA1", "Cav1.2"),
                 basal_ac=1.6, pka_to_gain=1.10, darpp=1.0,
                 note="indirect-pathway projection neuron; tonic adenosine "
                      "A2A drive is the cyclase input that D2 signalling "
                      "opposes"),
        CellSpec("D1_MSN_accumbens", "nucleus_accumbens",
                 ("D1", "D5", "M1", "A1R", "CB1", "mGluR5", "5HT1B",
                  "5HT2C", "5HT3", "MOR", "DOR", "KOR", "NMDA",
                  "GABAA_BZ", "nAChR_a4b2"),
                 basal_ac=1.0, pka_to_gain=1.00, darpp=1.0),
        CellSpec("D2_MSN_accumbens", "nucleus_accumbens",
                 ("D2", "D3", "A2A", "M1", "A1R", "CB1", "mGluR5", "5HT1B",
                  "MOR", "KOR", "NMDA", "GABAA_BZ", "nAChR_a4b2"),
                 basal_ac=1.6, pka_to_gain=1.00, darpp=1.0),
        CellSpec("cholinergic_interneuron", "dorsal_striatum",
                 ("D2", "D5", "A1R", "M2", "M4", "5HT6", "CB1", "NMDA",
                  "GABAA_BZ", "nAChR_a4b2", "H3"),
                 basal_ac=1.2, pka_to_gain=0.70,
                 note="tonically active interneuron; D2 inhibition of it is "
                      "what links dopaminergic and cholinergic tone"),
        CellSpec("fs_interneuron", "dorsal_striatum",
                 ("D5", "M1", "A1R", "CB1", "NMDA", "GABAA_BZ",
                  "nAChR_a4b2"),
                 basal_ac=1.0, pka_to_gain=0.40, gq_to_gain=0.70),
        CellSpec("lts_interneuron", "dorsal_striatum",
                 ("D5", "M1", "A1R", "NMDA", "GABAA_BZ", "nAChR_a4b2"),
                 basal_ac=1.0, pka_to_gain=0.40),
        # ------------------------------------------------------------------
        # pallidum, subthalamus, output nuclei
        # ------------------------------------------------------------------
        # The pallidal cells' cyclase-to-excitability coupling is 0.20, not
        # the 0.60 that striatal projection neurons carry, and the difference
        # is the whole indirect pathway.
        #
        # At 0.60 the direct action of D2 blockade ON THE PALLIDAL NEURON --
        # D2 is Gi, so blocking it raises PKA and raises excitability --
        # cancelled and then slightly outweighed the striatopallidal
        # inhibition that is the textbook mechanism of a D2 antagonist.
        # Measured: haloperidol 2 mg/kg iv gave GPe 1.002x baseline, which is
        # the WRONG SIGN, while the indirect-pathway striatal neurons rose
        # 41%, and the subthalamic nucleus fell when it should rise.  The
        # arithmetic says the striatopallidal edge can deliver at most -2.6%
        # to a 50 Hz nucleus for that input change, so a direct effect of a
        # few per cent is enough to reverse the sign of the whole pathway.
        #
        # 0.20 is what the measured direct dopaminergic modulation of
        # pallidal neurons supports.  Iontophoretic dopamine in rat globus
        # pallidus has "modest effects on the activity of pallidal neurons":
        # 32% of cells increased by 23 +/- 2% and 18% DECREASED, so the
        # population-average direct effect is small and bidirectional, which
        # is not what a coupling copied from a striatal MSN produces.
        #
        # WHAT THIS IS NOT EVIDENCE FOR, and a claim made here first and then
        # withdrawn when the recordings were read: that the rate changes come
        # out right.  The rat literature does not report the large pallidal
        # rate fall the textbook indirect-pathway story predicts.  In awake
        # rats, high-dose haloperidol produces a 6-8 Hz oscillation "not
        # accompanied by consistent changes in the firing RATE of either CPu
        # or GPe neurons" (Burkhardt et al. 2007), and an older study found
        # only "a moderate reduction... after fairly high doses" (Bergstrom,
        # Bromley & Walters 1982).  In the subthalamic nucleus of INTACT rats
        # haloperidol gives 97.5 +/- 34.9% of baseline (Hollerman & Grace
        # 1992); the frequently quoted increase belongs to their 6-OHDA
        # LESIONED group.  Both 0.60 and 0.20 land inside those bands -- 1.002
        # and 0.986 for GPe, 0.997 and 1.016 for the subthalamic nucleus -- so
        # the rate measurements DO NOT DISCRIMINATE between them, and the
        # iontophoretic data is the whole of the case for 0.20.  Those rows
        # are now in the corpus (`electro.firing_rate_*`) so the next person
        # does not have to take this on trust.
        #
        # What this still is not: the dominant D2 locus in the globus pallidus
        # is PRESYNAPTIC, on striatopallidal terminals, where blockade
        # increases GABA release and so REINFORCES the inhibition rather than
        # opposing it.  This model has no presynaptic machinery -- no receptor
        # modulates a projection weight anywhere -- so that mechanism is
        # unrepresented, and representing it as a somatodendritic receptor
        # with a large gain was worse than representing it small.  The
        # direction of the GPe response is asserted by a test, so this number
        # is not independently validated by it.
        CellSpec("pallidal_prototypic", "globus_pallidus",
                 ("D2", "D1", "A2A", "5HT1B", "5HT1D", "5HT2A", "A1R",
                  "CB1", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.20),
        CellSpec("pallidal_arkypallidal", "globus_pallidus",
                 ("D2", "5HT1B", "A1R", "CB1", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.20),
        CellSpec("stn_neuron", "subthalamic_nucleus",
                 ("NMDA", "GABAA_BZ"),
                 pka_to_gain=0.50,
                 note="glutamatergic driver of the output nuclei"),
        CellSpec("snr_neuron", "substantia_nigra",
                 ("D1", "D2", "5HT1D", "5HT2A", "A1R", "CB1", "H3", "MOR",
                  "NMDA", "GABAA_BZ", "nAChR_a4b2"),
                 pka_to_gain=0.55),
        CellSpec("gpi_neuron", "entopeduncular_nucleus",
                 ("D1", "D2", "A2A", "5HT1B", "A1R", "CB1", "NMDA",
                  "GABAA_BZ"),
                 pka_to_gain=0.55),
        CellSpec("ventral_pallidal", "ventral_pallidum",
                 ("D1", "D2", "D3", "A2A", "5HT1B", "5HT2C", "MOR", "KOR",
                  "DOR", "CB1", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.55),
        # ------------------------------------------------------------------
        # thalamus
        # ------------------------------------------------------------------
        CellSpec("thalamocortical_motor", "thalamus",
                 ("D1", "D2", "5HT2A", "5HT7", "A1A", "A1B", "B1", "M2",
                  "H1", "A1R", "A3", "NMDA", "GABAA_BZ", "MOR", "Cav1.2",
                  "nAChR_a4b2"),
                 pka_to_gain=0.50, gq_to_gain=0.60),
        CellSpec("thalamocortical_md", "thalamus",
                 ("D1", "D2", "D4", "5HT2A", "A1A", "M2", "H1", "A1R",
                  "NMDA", "GABAA_BZ", "Cav1.2"),
                 pka_to_gain=0.50, gq_to_gain=0.60),
        CellSpec("thalamic_reticular", "thalamus",
                 ("5HT2A", "A1A", "M2", "H1", "A1R", "NMDA", "GABAA_BZ",
                  "Cav1.2"),
                 pka_to_gain=0.45, gq_to_gain=0.65,
                 note="GABAergic gate on thalamocortical transmission; its "
                      "T-type calcium dependence is why it sets sleep "
                      "spindling"),
        # ------------------------------------------------------------------
        # monoaminergic and cholinergic nuclei
        # ------------------------------------------------------------------
        CellSpec("DA_neuron_SNc", "substantia_nigra",
                 ("D2", "D3", "5HT1D", "5HT2A", "A1R", "CB1", "GABAA_BZ",
                  "NMDA", "nAChR_a4b2", "H3", "MOR"),
                 basal_ac=1.2, pka_to_gain=0.80,
                 note="somatodendritic D2 autoreceptor; Gi lowers firing"),
        CellSpec("DA_neuron_VTA", "vta",
                 ("D2", "D3", "5HT2C", "5HT3", "A1R", "CB1", "GABAA_BZ",
                  "NMDA", "nAChR_a4b2", "MOR", "KOR", "OX1", "OX2"),
                 basal_ac=1.2, pka_to_gain=0.80,
                 note="mesolimbic dopamine neuron; opioid disinhibition acts "
                      "here through local interneurons"),
        CellSpec("serotonergic_raphe", "raphe",
                 ("5HT1A", "5HT7", "A1A", "A1R", "GABAA_BZ", "NMDA",
                  "nAChR_a4b2", "OX1", "OX2", "MAO_A", "MAO_B"),
                 basal_ac=1.1, pka_to_gain=0.60,
                 note="5-HT1A somatodendritic autoreceptor"),
        CellSpec("noradrenergic_lc", "locus_coeruleus",
                 ("A2A_adr", "A1A", "D2", "MOR", "A1R", "GABAA_BZ",
                  "nAChR_a4b2", "OX2", "MAO_A"),
                 basal_ac=1.1, pka_to_gain=0.60,
                 note="alpha-2 somatodendritic autoreceptor and a dense mu "
                      "opioid input; the substrate of opioid withdrawal"),
        CellSpec("histaminergic_tmn", "hypothalamus",
                 ("H3", "A2A_adr", "GABAA_BZ", "NMDA", "MAO_B", "OX2",
                  "A1R", "M3"),
                 basal_ac=1.1, pka_to_gain=0.60,
                 note="H3 autoreceptor; the wake-promoting histamine source"),
        CellSpec("cholinergic_ppn", "brainstem",
                 ("M2", "M3", "5HT1A", "5HT2A", "A1A", "A1R", "GABAA_BZ",
                  "NMDA", "MOR", "D2", "CB1"),
                 basal_ac=1.1, pka_to_gain=0.60),
        # ------------------------------------------------------------------
        # brainstem and spinal cord
        # ------------------------------------------------------------------
        CellSpec("mlr_neuron", "brainstem",
                 ("5HT1A", "5HT2A", "A1A", "A1R", "GABAA_BZ", "NMDA",
                  "MOR", "CB1", "D2"),
                 pka_to_gain=0.50),
        CellSpec("pag_neuron", "brainstem",
                 ("MOR", "KOR", "5HT1A", "5HT2A", "A1A", "A1R", "CB1",
                  "GABAA_BZ", "NMDA", "M3"),
                 pka_to_gain=0.50,
                 note="descending antinociceptive output; the principal site "
                      "of opioid analgesia in this model"),
        CellSpec("nts_neuron", "brainstem",
                 ("5HT3", "5HT1A", "A2A_adr", "MOR", "GABAA_BZ", "NMDA",
                  "A1R", "H1", "A2B"),
                 pka_to_gain=0.50),
        CellSpec("dmv_neuron", "brainstem",
                 ("M2", "5HT1A", "GABAA_BZ", "NMDA", "MOR", "A1R"),
                 pka_to_gain=0.50,
                 note="vagal preganglionic output to the heart and gut"),
        CellSpec("rvlm_neuron", "brainstem",
                 ("A2A_adr", "A1A", "5HT1A", "GABAA_BZ", "NMDA", "MOR",
                  "A1R"),
                 pka_to_gain=0.50,
                 note="sympathetic premotor neuron; where alpha-2 agonists "
                      "lower blood pressure"),
        CellSpec("spinal_interneuron", "spinal_cord",
                 ("5HT1A", "5HT2A", "5HT7", "A1A", "A2A_adr", "M2",
                  "GABAA_BZ", "NMDA", "MOR", "KOR", "DOR", "CB1", "A1R"),
                 pka_to_gain=0.50),
        CellSpec("alpha_motor_neuron", "spinal_cord",
                 ("5HT1A", "5HT2A", "A1A", "GABAA_BZ", "NMDA", "ACHE",
                  "A1R", "M2"),
                 pka_to_gain=0.45,
                 note="final common path; its 5-HT2A drive is why "
                      "serotonergic agents change muscle tone"),
        # ------------------------------------------------------------------
        # limbic
        # ------------------------------------------------------------------
        CellSpec("pyramidal_ca1", "hippocampus",
                 ("5HT1A", "5HT2A", "5HT3", "D1", "D4", "A1A", "A1B", "B1",
                  "B2", "M1", "M2", "M4", "H1", "H2", "A1R", "A3", "CB1",
                  "mGluR5", "DOR", "NMDA", "GABAA_BZ", "nAChR_a4b2",
                  "nAChR_a7", "SIGMA1", "Cav1.2", "ACHE"),
                 pka_to_gain=0.55, gq_to_gain=0.65,
                 note="the model's memory readout neuron"),
        CellSpec("pyramidal_ca3", "hippocampus",
                 ("5HT1A", "5HT2A", "D1", "A1A", "M1", "M2", "H1", "A1R",
                  "CB1", "mGluR5", "NMDA", "GABAA_BZ", "nAChR_a7",
                  "Cav1.2"),
                 pka_to_gain=0.55, gq_to_gain=0.65),
        CellSpec("granule_cell", "hippocampus",
                 ("5HT1A", "D1", "M1", "A1R", "CB1", "mGluR5", "NMDA",
                  "GABAA_BZ", "B1"),
                 pka_to_gain=0.50, gq_to_gain=0.60),
        CellSpec("bla_pyramidal", "amygdala",
                 ("5HT1A", "5HT2A", "5HT2C", "5HT3", "D1", "D2", "A1A",
                  "A1B", "A2A_adr", "M1", "H1", "H3", "A1R", "CB1",
                  "mGluR5", "MOR", "KOR", "DOR", "NMDA", "GABAA_BZ",
                  "nAChR_a4b2", "nAChR_a7", "SIGMA1", "OX1", "OX2"),
                 pka_to_gain=0.55, gq_to_gain=0.70,
                 note="basolateral amygdala; the model's threat-learning node"),
        CellSpec("cea_neuron", "amygdala",
                 ("5HT1A", "5HT2A", "D1", "D2", "A2A_adr", "M1", "A1R",
                  "CB1", "mGluR5", "MOR", "KOR", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.50),
        CellSpec("bnst_neuron", "bnst",
                 ("A2A_adr", "KOR", "MOR", "CB1", "NMDA", "GABAA_BZ",
                  "mGluR5", "OX1"),
                 pka_to_gain=0.50,
                 note="sustained-threat output; kappa opioid signalling here "
                      "is the model's dysphoria pathway"),
        CellSpec("habenula_neuron", "lateral_habenula",
                 ("D2", "D3", "5HT2C", "5HT7", "KOR", "A1R", "NMDA",
                  "GABAA_BZ", "mGluR5", "A2A"),
                 pka_to_gain=0.50,
                 note="negative-reward signal; it inhibits the dopamine "
                      "neurons rather than exciting them"),
        CellSpec("septal_neuron", "septum",
                 ("5HT1A", "5HT2C", "5HT7", "M1", "M2", "A2A_adr", "A1R",
                  "CB1", "mGluR5", "MOR", "NMDA", "GABAA_BZ"),
                 pka_to_gain=0.50),
        # ------------------------------------------------------------------
        # hypothalamus
        # ------------------------------------------------------------------
        CellSpec("pvn_neuron", "hypothalamus",
                 ("5HT1A", "5HT2A", "5HT2C", "A1A", "A2A_adr", "M3",
                  "GABAA_BZ", "NMDA", "CB1", "A1R", "MOR", "KOR",
                  "nAChR_a7"),
                 pka_to_gain=0.55, gq_to_gain=0.60,
                 note="the stress axis output; drives corticotropin release"),
        CellSpec("orexin_neuron", "hypothalamus",
                 ("5HT1A", "A2A_adr", "M3", "GABAA_BZ", "NMDA", "CB1",
                  "A1R", "H3", "KOR"),
                 pka_to_gain=0.55,
                 note="wake and feeding drive; silenced by orexin antagonists"),
        CellSpec("arc_neuron", "hypothalamus",
                 ("5HT1A", "5HT2C", "MOR", "KOR", "GABAA_BZ", "NMDA",
                  "CB1", "A1R", "H3", "M3"),
                 pka_to_gain=0.55,
                 note="arcuate feeding neuron; the 5-HT2C link to appetite"),
        CellSpec("vlpo_neuron", "hypothalamus",
                 ("A2A", "A1R", "GABAA_BZ", "NMDA", "5HT1A", "A2A_adr",
                  "H3"),
                 pka_to_gain=0.55,
                 note="sleep-promoting neuron; its adenosine A2A input is the "
                      "mechanism caffeine acts against"),
        # ------------------------------------------------------------------
        # cerebellum
        # ------------------------------------------------------------------
        CellSpec("purkinje_cell", "cerebellum",
                 ("B1", "B2", "H1", "A1R", "CB1", "GABAA_BZ", "NMDA", "M2"),
                 pka_to_gain=0.50),
        CellSpec("dcn_neuron", "cerebellum",
                 ("B1", "H1", "A1R", "GABAA_BZ", "NMDA", "CB1"),
                 pka_to_gain=0.50),
        # ------------------------------------------------------------------
        # peripheral: these populations carry the dose-limiting effects
        # ------------------------------------------------------------------
        CellSpec("cardiomyocyte", "heart",
                 ("B1", "B2", "M2", "A1A", "H2", "hERG", "Nav1.5",
                  "Cav1.2"),
                 pka_to_gain=0.40, gq_to_gain=0.40,
                 note="beta-1 and M2 set rate and contractility; hERG, "
                      "Nav1.5 and Cav1.2 carry the arrhythmia liabilities"),
        CellSpec("vascular_smooth_muscle", "vasculature",
                 ("A1A", "A1B", "A2A_adr", "B2", "M3", "Cav1.2", "A2B"),
                 pka_to_gain=-0.40, gq_to_gain=0.70,
                 note="cyclic AMP relaxes smooth muscle, so the PKA "
                      "coefficient is negative here; Gq constricts"),
        CellSpec("bronchial_smooth_muscle", "lung",
                 ("B2", "M3", "A3", "A2B"),
                 pka_to_gain=-0.45, gq_to_gain=0.70),
        CellSpec("gut_smooth_muscle", "gut",
                 ("M3", "5HT3", "MOR", "DOR", "A2B", "D2"),
                 pka_to_gain=-0.35, gq_to_gain=0.65,
                 note="mu opioid receptors here are why constipation is the "
                      "least avoidable opioid effect"),
        CellSpec("enterochromaffin_cell", "gut",
                 ("5HT3", "M3", "A2B"),
                 pka_to_gain=0.40, gq_to_gain=0.55),
        CellSpec("hepatocyte", "liver",
                 ("A1B", "MAO_A", "SIGMA1", "COMT"),
                 pka_to_gain=0.35,
                 note="the organ that sets exposure; its clearance capacity "
                      "is carried by the pharmacokinetic engine"),
        CellSpec("renal_tubular_cell", "kidney",
                 ("B1", "COMT", "MAO_A"),
                 pka_to_gain=0.35),
        CellSpec("parietal_cell", "stomach",
                 ("H2", "M3"),
                 pka_to_gain=0.60, gq_to_gain=0.55,
                 note="acid secretion; the H2 target that made cimetidine"),
        CellSpec("skeletal_muscle_fiber", "skeletal_muscle",
                 ("B2", "ACHE"),
                 pka_to_gain=0.35),
        CellSpec("spleen_lymphocyte", "spleen",
                 ("B2", "A3", "MAO_A"),
                 pka_to_gain=-0.30,
                 note="cyclic AMP suppresses lymphocyte activation"),
        CellSpec("retinal_neuron", "retina",
                 ("D4", "D1"),
                 pka_to_gain=0.45),
        CellSpec("choroid_plexus_cell", "choroid_plexus",
                 ("5HT2C",),
                 pka_to_gain=0.40, gq_to_gain=0.55,
                 note="the densest 5-HT2C population in the brain"),
        CellSpec("salivary_acinar_cell", "salivary_gland",
                 ("M3",),
                 gq_to_gain=0.70,
                 note="M3 blockade here produces the dry mouth that limits "
                      "anticholinergic dosing"),
    ]
