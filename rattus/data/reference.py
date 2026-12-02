"""Reference measurement tables.

IMPORTANT, and enforced throughout the platform: every value in this file is
tagged ``Evidence.NOMINAL`` -- a literature-consensus order-of-magnitude figure
entered to give the engines a calibration prior, with a stated spread (0.5 log
units for affinities, 0.3 for logP).  They are *not* a curated primary-source
dataset and no prediction derived from them should be reported without the
uncertainty the uncertainty engine attaches.

Replace them with your own curated data by pointing the molecular engine at a
CSV (``rattus.data.reference.load_affinity_csv``) with columns:

    name,smiles,target,pKi,source

Any user-supplied row overrides the built-in prior for the same (name,target)
pair and is tagged ``Evidence.MEASURED``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """A molecular target the organism can express."""

    key: str
    gene: str
    family: str
    transduction: str        # Gs | Gi | Gq | transporter | channel
    #: receptor density in nM of binding sites, by tissue block
    density_nM: dict[str, float] = field(default_factory=dict)
    #: fraction of the receptor pool that is in the high-affinity (G-coupled) state
    g_coupled_fraction: float = 0.5
    note: str = ""


TARGETS: dict[str, Target] = {
    "D1": Target("D1", "Drd1", "aminergic GPCR", "Gs",
                 {"dorsal_striatum": 40.0, "nucleus_accumbens": 35.0,
                  "prefrontal_cortex": 6.0, "motor_cortex": 5.0},
                 g_coupled_fraction=0.45,
                 note="dense on direct-pathway MSNs"),
    "D2": Target("D2", "Drd2", "aminergic GPCR", "Gi",
                 {"dorsal_striatum": 30.0, "nucleus_accumbens": 25.0,
                  "substantia_nigra": 12.0, "vta": 10.0,
                  "prefrontal_cortex": 2.0, "pituitary": 50.0},
                 g_coupled_fraction=0.40,
                 note="postsynaptic on indirect-pathway MSNs; somatodendritic autoreceptor in SNc/VTA"),
    "D3": Target("D3", "Drd3", "aminergic GPCR", "Gi",
                 {"nucleus_accumbens": 8.0, "dorsal_striatum": 2.0},
                 g_coupled_fraction=0.40),
    "5HT1A": Target("5HT1A", "Htr1a", "aminergic GPCR", "Gi",
                    {"hippocampus": 20.0, "prefrontal_cortex": 14.0,
                     "raphe": 25.0}),
    "5HT2A": Target("5HT2A", "Htr2a", "aminergic GPCR", "Gq",
                    {"prefrontal_cortex": 18.0, "motor_cortex": 12.0,
                     "dorsal_striatum": 5.0}),
    "SERT": Target("SERT", "Slc6a4", "monoamine transporter", "transporter",
                   {"raphe": 30.0, "prefrontal_cortex": 8.0,
                    "dorsal_striatum": 10.0, "hippocampus": 8.0}),
    "DAT": Target("DAT", "Slc6a3", "monoamine transporter", "transporter",
                  {"dorsal_striatum": 60.0, "nucleus_accumbens": 45.0,
                   "prefrontal_cortex": 1.5}),
    "NET": Target("NET", "Slc6a2", "monoamine transporter", "transporter",
                  {"prefrontal_cortex": 10.0, "hippocampus": 6.0,
                   "dorsal_striatum": 1.0}),
    "H1": Target("H1", "Hrh1", "aminergic GPCR", "Gq",
                 {"prefrontal_cortex": 10.0, "hypothalamus": 14.0}),
    "M1": Target("M1", "Chrm1", "aminergic GPCR", "Gq",
                 {"dorsal_striatum": 25.0, "prefrontal_cortex": 20.0,
                  "hippocampus": 22.0}),
    "A1A": Target("A1A", "Adra1a", "aminergic GPCR", "Gq",
                  {"prefrontal_cortex": 8.0, "heart": 12.0, "vasculature": 20.0}),
    "A2A": Target("A2A", "Adora2a", "adenosine GPCR", "Gs",
                  {"dorsal_striatum": 35.0, "nucleus_accumbens": 30.0},
                  g_coupled_fraction=0.45,
                  note="dense on indirect-pathway MSNs, where it supplies the "
                       "tonic cyclase drive that D2 signalling opposes"),
    "A1R": Target("A1R", "Adora1", "adenosine GPCR", "Gi",
                  {"hippocampus": 25.0, "prefrontal_cortex": 18.0,
                   "motor_cortex": 15.0, "dorsal_striatum": 10.0},
                  g_coupled_fraction=0.45,
                  note="widely expressed inhibitory brake on excitability"),
    "COX1": Target("COX1", "Ptgs1", "cyclooxygenase", "enzyme",
                   {"stomach": 45.0, "kidney": 30.0, "vasculature": 25.0,
                    "spleen": 20.0, "spinal_cord": 12.0, "gut": 35.0,
                    "skeletal_muscle": 8.0, "brainstem": 8.0,
                    "hypothalamus": 10.0, "prefrontal_cortex": 6.0},
                   note="constitutive isoform; gastric and renal prostaglandin "
                        "synthesis, which is why inhibiting it is what makes a "
                        "non-selective anti-inflammatory ulcerogenic rather "
                        "than what makes it analgesic"),
    "COX2": Target("COX2", "Ptgs2", "cyclooxygenase", "enzyme",
                   {"spinal_cord": 30.0, "hypothalamus": 26.0,
                    "vasculature": 10.0, "kidney": 12.0, "spleen": 18.0,
                    "gut": 10.0, "prefrontal_cortex": 10.0,
                    "hippocampus": 12.0, "brainstem": 10.0,
                    "skeletal_muscle": 6.0},
                   note="inducible isoform, constitutively present in spinal "
                        "cord and hypothalamus; the spinal pool is the one "
                        "that sets nociceptive gain and the hypothalamic pool "
                        "the one that sets the fever set point.  Density here "
                        "is the resting level; an inflammatory challenge "
                        "raises it, which is what the immune engine does"),
    "CACNA2D1": Target("CACNA2D1", "Cacna2d1", "calcium channel subunit",
                       "channel",
                       {"spinal_cord": 28.0, "somatosensory_cortex": 14.0,
                        "thalamus": 16.0, "hippocampus": 14.0,
                        "prefrontal_cortex": 10.0, "brainstem": 10.0,
                        "amygdala": 10.0, "cingulate_cortex": 10.0},
                       note="the alpha-2-delta auxiliary subunit, and the "
                            "gabapentinoid site.  It is not a channel pore: "
                            "binding it reduces the trafficking of "
                            "calcium channels to the terminal, so the effect "
                            "is a fall in evoked transmitter release rather "
                            "than a block of current, and it is "
                            "use-dependent, appearing in a sensitised dorsal "
                            "horn and not in a naive one"),
    "GABAA_BARB": Target("GABAA_BARB", "Gabrb2",
                         "ligand-gated chloride channel", "channel",
                         {"prefrontal_cortex": 30.0, "motor_cortex": 28.0,
                          "hippocampus": 26.0, "thalamus": 26.0,
                          "brainstem": 22.0, "cerebellum": 30.0,
                          "amygdala": 24.0, "spinal_cord": 18.0,
                          "somatosensory_cortex": 26.0,
                          "cingulate_cortex": 26.0},
                         note="the barbiturate site, which is not the "
                              "benzodiazepine site and does not behave like "
                              "it.  A benzodiazepine raises the frequency of "
                              "channel opening and cannot act without GABA, "
                              "so its effect saturates; a barbiturate "
                              "prolongs the open state and at high occupancy "
                              "gates the channel directly, which is why one "
                              "is survivable in overdose and the other is "
                              "not.  Modelled as a separate population on the "
                              "same receptor for exactly that reason"),
    "hERG": Target("hERG", "Kcnh2", "voltage-gated K channel", "channel",
                   {"heart": 30.0},
                   note="cardiac safety liability target"),
}

#: which tissue block of the organism each anatomical site belongs to
SITE_TO_TISSUE = {
    "gut": "gut", "liver": "liver", "kidney": "kidney",
    "somatosensory_cortex": "brain", "cingulate_cortex": "brain",
    "insular_cortex": "brain", "globus_pallidus": "brain",
    "entopeduncular_nucleus": "brain", "ventral_pallidum": "brain",
    "subthalamic_nucleus": "brain", "thalamus": "brain", "septum": "brain",
    "bnst": "brain", "lateral_habenula": "brain", "brainstem": "brain",
    "dorsal_striatum": "brain", "nucleus_accumbens": "brain",
    "substantia_nigra": "brain", "vta": "brain", "prefrontal_cortex": "brain",
    "motor_cortex": "brain", "hippocampus": "brain", "raphe": "brain",
    "hypothalamus": "brain", "pituitary": "brain",
    "heart": "heart", "vasculature": "plasma",
}



# ---------------------------------------------------------------------------
# affinity prior
# ---------------------------------------------------------------------------

#: pKi = -log10(Ki / M).  Entries are literature-consensus approximations with
#: an assumed spread of 0.5 log units.  Missing entries are genuinely missing,
#: not zero, and the QSAR treats them as such.
AFFINITY_PRIOR: dict[str, dict] = {
    "caffeine": {
        "smiles": "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
        "pKi": {"A1R": 4.7, "A2A": 4.9},
    },
    "theophylline": {
        "smiles": "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
        "pKi": {"A1R": 4.9, "A2A": 4.6},
    },
    "istradefylline": {
        "smiles": "CCn1c(=O)n(CC)c2nc(/C=C/c3ccc(OC)c(OC)c3)[nH]c2c1=O",
        "pKi": {"A2A": 8.9, "A1R": 6.2},
    },
    "SCH-58261": {
        "smiles": "CCOc1ccc(cc1)-c1nc2c(n1CC)nc(N)n2-c1ccccc1",
        "pKi": {"A2A": 9.0, "A1R": 7.0},
    },
    "DPCPX": {
        "smiles": "CCCn1c(=O)c2[nH]c(nc2n(CCC)c1=O)C1CCCCC1",
        "pKi": {"A1R": 8.6, "A2A": 6.2},
    },
    "CGS-21680": {
        "smiles": "CCNC(=O)C1OC(n2cnc3c(NCCc4ccc(CCC(=O)O)cc4)nc(nc32)N)C(O)C1O",
        "pKi": {"A2A": 7.5, "A1R": 5.8},
    },
    "NECA": {
        "smiles": "CCNC(=O)C1OC(n2cnc3c(N)ncnc32)C(O)C1O",
        "pKi": {"A1R": 7.3, "A2A": 7.5},
    },
    "adenosine": {
        "smiles": "NC1=NC=NC2=C1N=CN2C1OC(CO)C(O)C1O",
        "pKi": {"A1R": 7.0, "A2A": 6.3},
    },
    "haloperidol": {
        "smiles": "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1",
        "pKi": {"D2": 9.3, "D1": 7.0, "D3": 8.7, "5HT2A": 7.6, "A1A": 8.1,
                "H1": 6.2, "M1": 5.0, "hERG": 7.4},
    },
    "chlorpromazine": {
        "smiles": "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21",
        "pKi": {"D2": 8.3, "D1": 7.3, "5HT2A": 8.3, "A1A": 8.6, "H1": 9.0,
                "M1": 7.0, "hERG": 6.5},
    },
    "clozapine": {
        "smiles": "CN1CCN(CC1)C1=Nc2cc(Cl)ccc2Nc2ccccc21",
        "pKi": {"D2": 6.9, "D1": 6.9, "D3": 6.9, "5HT2A": 8.1, "5HT1A": 6.8,
                "A1A": 8.0, "H1": 9.1, "M1": 7.9, "hERG": 6.6},
    },
    "olanzapine": {
        "smiles": "CN1CCN(CC1)C1=Nc2cc(C)sc2Nc2ccccc21",
        "pKi": {"D2": 7.9, "D1": 7.4, "5HT2A": 8.7, "A1A": 7.4, "H1": 8.7,
                "M1": 8.0},
    },
    "risperidone": {
        "smiles": "CC1=C(CCN2CCC(CC2)c2noc3cc(F)ccc23)C(=O)N2CCCCC2=N1",
        "pKi": {"D2": 8.6, "5HT2A": 9.8, "A1A": 8.2, "H1": 7.8, "M1": 4.7},
    },
    "sulpiride": {
        "smiles": "CCN1CCCC1CNC(=O)c1cc(S(N)(=O)=O)ccc1OC",
        "pKi": {"D2": 7.4, "D3": 7.3},
    },
    "raclopride": {
        "smiles": "CCN1CCCC1CNC(=O)c1cc(Cl)c(O)c(Cl)c1OC",
        "pKi": {"D2": 8.6, "D3": 8.0},
    },
    "aripiprazole": {
        "smiles": "Clc1cccc(Cl)c1N1CCN(CCCCOc2ccc3c(c2)CCC(=O)N3)CC1",
        "pKi": {"D2": 9.5, "D3": 9.0, "5HT1A": 8.7, "5HT2A": 8.5, "A1A": 7.6,
                "H1": 7.4},
    },
    "quetiapine": {
        "smiles": "OCCOCCN1CCN(CC1)C1=Nc2ccccc2Sc2ccccc21",
        "pKi": {"D2": 6.5, "5HT2A": 7.5, "A1A": 7.4, "H1": 8.5, "M1": 5.4},
    },
    "SCH-23390": {
        "smiles": "CN1CCc2cc(Cl)c(O)cc2C(c2ccccc2)C1",
        "pKi": {"D1": 9.3, "D2": 6.5, "5HT2A": 7.6},
    },
    "SKF-81297": {
        "smiles": "Oc1cc2c(cc1O)C(c1ccc(Cl)cc1)CNCC2",
        "pKi": {"D1": 8.3, "D2": 6.0},
    },
    "quinpirole": {
        "smiles": "CCCN1CCC2=C(C1)c1cn[nH]c1CC2",
        "pKi": {"D2": 7.7, "D3": 8.6, "D1": 5.0},
    },
    "ropinirole": {
        "smiles": "CCCN(CCC)CCc1cccc2c1CC(=O)N2",
        "pKi": {"D2": 7.4, "D3": 8.4},
    },
    "pramipexole": {
        "smiles": "CCCNC1CCc2nc(N)sc2C1",
        "pKi": {"D2": 7.3, "D3": 8.7},
    },
    "apomorphine": {
        "smiles": "CN1CCc2cccc3c2C1Cc1ccc(O)c(O)c1-3",
        "pKi": {"D1": 7.2, "D2": 8.0, "D3": 8.5},
    },
    "dopamine": {
        "smiles": "NCCc1ccc(O)c(O)c1",
        "pKi": {"D1": 5.3, "D2": 6.3, "D3": 7.1},
    },
    "serotonin": {
        "smiles": "NCCc1c[nH]c2ccc(O)cc12",
        "pKi": {"5HT1A": 8.5, "5HT2A": 7.0, "SERT": 5.5},
    },
    "cocaine": {
        "smiles": "COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C",
        "pKi": {"DAT": 6.8, "SERT": 7.0, "NET": 6.5, "M1": 5.3},
    },
    "methylphenidate": {
        "smiles": "COC(=O)C(c1ccccc1)C1CCCCN1",
        "pKi": {"DAT": 7.4, "NET": 7.0, "SERT": 4.0},
    },
    "GBR-12909": {
        "smiles": "Fc1ccc(cc1)C(OCCN1CCN(CCCc2ccccc2)CC1)c1ccc(F)cc1",
        "pKi": {"DAT": 8.8, "SERT": 7.0, "NET": 6.8},
    },
    "amphetamine": {
        "smiles": "CC(N)Cc1ccccc1",
        "pKi": {"DAT": 5.8, "NET": 6.2, "SERT": 4.3},
    },
    "bupropion": {
        "smiles": "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1",
        "pKi": {"DAT": 5.8, "NET": 6.0},
    },
    "fluoxetine": {
        "smiles": "CNCCC(Oc1ccc(cc1)C(F)(F)F)c1ccccc1",
        "pKi": {"SERT": 8.9, "NET": 6.3, "DAT": 5.0, "5HT2A": 6.8},
    },
    "citalopram": {
        "smiles": "CN(C)CCCC1(c2ccc(F)cc2)OCc2cc(ccc21)C#N",
        "pKi": {"SERT": 9.3, "NET": 6.0, "H1": 7.3},
    },
    "paroxetine": {
        "smiles": "Fc1ccc(cc1)C1CCNCC1COc1ccc2OCOc2c1",
        "pKi": {"SERT": 9.9, "NET": 7.2, "M1": 6.4},
    },
    "imipramine": {
        "smiles": "CN(C)CCCN1c2ccccc2CCc2ccccc21",
        "pKi": {"SERT": 8.1, "NET": 7.7, "H1": 8.0, "M1": 7.1, "A1A": 7.7},
    },
    "desipramine": {
        "smiles": "CNCCCN1c2ccccc2CCc2ccccc21",
        "pKi": {"NET": 8.6, "SERT": 6.8, "H1": 7.6, "M1": 6.6},
    },
    "atomoxetine": {
        "smiles": "CNCCC(Oc1ccccc1C)c1ccccc1",
        "pKi": {"NET": 8.7, "SERT": 7.0, "DAT": 5.5},
    },
    "reboxetine": {
        "smiles": "CCOc1ccccc1OC1CNCCO1",
        "pKi": {"NET": 8.5, "SERT": 6.4},
    },
    "ketanserin": {
        "smiles": "O=C1N(CCN2CCC(CC2)C(=O)c2ccc(F)cc2)c2ccccc2NC1=O",
        "pKi": {"5HT2A": 9.0, "A1A": 7.9, "H1": 7.5, "D2": 5.8},
    },
    "8-OH-DPAT": {
        "smiles": "CCCN(CCC)C1CCc2cccc(O)c2C1",
        "pKi": {"5HT1A": 8.8, "5HT2A": 5.5, "D2": 6.0},
    },
    "buspirone": {
        "smiles": "O=C1CC2(CCCC2)CC(=O)N1CCCCN1CCN(CC1)c1ncccn1",
        "pKi": {"5HT1A": 8.6, "D2": 6.7, "A1A": 6.8},
    },
    "prazosin": {
        "smiles": "COc1cc2nc(nc(N)c2cc1OC)N1CCN(CC1)C(=O)c1ccco1",
        "pKi": {"A1A": 9.5, "5HT2A": 6.6, "D2": 5.0},
    },
    "diphenhydramine": {
        "smiles": "CN(C)CCOC(c1ccccc1)c1ccccc1",
        "pKi": {"H1": 8.0, "M1": 6.4, "SERT": 6.2},
    },
    "scopolamine": {
        "smiles": "CN1C2CC(CC1C1OC21)OC(=O)C(CO)c1ccccc1",
        "pKi": {"M1": 9.4},
    },
    "terfenadine": {
        "smiles": "CC(C)(C)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",
        "pKi": {"H1": 8.8, "hERG": 7.7},
    },
    "cisapride": {
        "smiles": "COc1cc(C(=O)NC2CCN(CCCOc3ccc(F)cc3)CC2OC)c(N)cc1Cl",
        "pKi": {"hERG": 7.6},
    },
    "ziprasidone": {
        "smiles": "O=C1Nc2ccccc2CC1CCN1CCN(CC1)c1nsc2ccccc12",
        "pKi": {"D2": 8.8, "5HT2A": 9.4, "5HT1A": 8.4, "A1A": 7.8, "H1": 6.8},
    },
    # -- compounds the applicability gate could not place -----------------
    #
    # Each of these appears in the in vivo corpus with measured effects while
    # the affinity model refused every target for it, so the organism was
    # pharmacologically inert to it and 101 corpus rows were being scored
    # against that stillness.  The targets were all present already -- NMDA,
    # CB1, 5-HT2A and the rest -- so what was missing was evidence, not
    # mechanism, and supplying a measured affinity is the remedy the
    # applicability gate is designed to accept.
    #
    # These are literature-consensus values hand-entered at the same evidence
    # class as the rest of this table, which is to say approximations good to
    # perhaps half a log unit, against a model whose own compound-wise
    # cross-validated error is about 1.3 pKi.  Every structure here was
    # checked against its published molecular weight before its affinity was
    # attached; U-50488 is absent because its structure in this repository
    # disagrees with the published weight by 50 daltons and needs resolving
    # from a primary source before anything is keyed to it.
    # --- cyclooxygenase, the alpha-2-delta subunit and the barbiturate site.
    # Eight corpus compounds engaged nothing at all in this model until these
    # targets existed, and the reason was not an applicability gate: there was
    # nowhere for an anti-inflammatory, a gabapentinoid or a barbiturate to
    # bind.  Affinities are consensus inhibitory potencies against the rat or
    # recombinant protein expressed as pKi.  The selectivity ratios are what
    # carry the pharmacology; the absolute values are consensus figures and
    # are tagged as such.
    #
    # Each structure here is the one `STRUCTURES` holds for the same compound,
    # so the reference ligand and the corpus compound are the same molecule.
    # They diverged once, and a reference ligand that is a different molecule
    # from the compound being predicted trains the affinity model on one thing
    # and tests it on another.
    "ibuprofen": {"smiles": 'CC(C)Cc1ccc(C(C)C(=O)O)cc1',
                  "pKi": {"COX1": 5.5, "COX2": 5.2}},
    "indomethacin": {"smiles": 'COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1',
                     "pKi": {"COX1": 7.3, "COX2": 6.7}},
    # Paracetamol is deliberately weak at both isoforms.  It is a poor
    # inhibitor of the peripheral enzyme in the oxidising environment of
    # inflamed tissue, which is why it is an antipyretic and a weak analgesic
    # and not an anti-inflammatory.  Entering it as a potent cyclooxygenase
    # inhibitor would make this model predict an anti-inflammatory drug that
    # does not exist, and would do it by flattering the formalin rows.
    "paracetamol": {"smiles": 'CC(=O)Nc1ccc(O)cc1',
                    "pKi": {"COX1": 4.2, "COX2": 4.5}},
    # Three more carboxylic-acid anti-inflammatories and one coxib, as
    # reference ligands rather than corpus compounds: without them the
    # affinity model has two acids and a phenol to generalise from, and the
    # applicability gate would refuse every anti-inflammatory it was then
    # asked about.
    "aspirin": {"smiles": 'CC(=O)Oc1ccccc1C(=O)O',
                "pKi": {"COX1": 5.2, "COX2": 4.6}},
    "naproxen": {"smiles": 'COc1ccc2cc(ccc2c1)C(C)C(=O)O',
                 "pKi": {"COX1": 6.0, "COX2": 5.8}},
    "diclofenac": {"smiles": 'OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl',
                   "pKi": {"COX1": 7.0, "COX2": 7.4}},
    "celecoxib": {"smiles": 'Cc1ccc(cc1)-c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F',
                  "pKi": {"COX2": 7.4, "COX1": 5.4}},
    "gabapentin": {"smiles": 'NCC1(CC(=O)O)CCCCC1',
                   "pKi": {"CACNA2D1": 7.2}},
    "pregabalin": {"smiles": 'CC(C)CC(CN)CC(=O)O',
                   "pKi": {"CACNA2D1": 7.5}},
    "pentobarbital": {"smiles": 'CCCC(C)C1(CC)C(=O)NC(=O)NC1=O',
                      "pKi": {"GABAA_BARB": 4.6}},
    "U-50488": {"smiles": 'CN(C)C1CCCCC1N(Cc1ccccc1)C(=O)Cc1ccc(Cl)cc1Cl',
                "pKi": {"KOR": 8.8, "MOR": 5.6, "DOR": 5.0}},
    # A target needs three annotated ligands before the affinity model will
    # build a process for it, which is a floor worth having: two points cannot
    # distinguish a trend from a coincidence.  Both of the new sites arrived
    # below it, so each gets its congeners and, more usefully, its explicit
    # inactives -- the molecules that are structurally adjacent and do not
    # bind are what teach the kernel where the pharmacophore stops.
    #
    # At the alpha-2-delta subunit the line is sharp and well established: a
    # 3-alkyl substitution on the gamma-amino acid backbone confers binding,
    # and the unsubstituted backbone has none.  GABA and vigabatrin are
    # therefore entered as inactives rather than omitted, and they are what
    # stops the model predicting that every small amino acid is a
    # gabapentinoid.
    "GABA": {"smiles": 'NCCCC(=O)O', "pKi": {"CACNA2D1": 4.0}},
    "vigabatrin": {"smiles": 'C=CC(N)CCC(=O)O', "pKi": {"CACNA2D1": 4.0}},
    # At the barbiturate site the equivalent line is 5,5-dialkyl
    # substitution.  Barbituric acid itself is inactive, which is the classic
    # structure-activity observation for the class, and without it the model
    # has no way to know that the ring is not the pharmacophore.
    "phenobarbital": {"smiles": 'CCC1(c2ccccc2)C(=O)NC(=O)NC1=O',
                      "pKi": {"GABAA_BARB": 4.3}},
    "thiopental": {"smiles": 'CCCC(C)C1(CC)C(=O)NC(=S)NC1=O',
                   "pKi": {"GABAA_BARB": 5.2}},
    "amobarbital": {"smiles": 'CCC1(CCC(C)C)C(=O)NC(=O)NC1=O',
                    "pKi": {"GABAA_BARB": 4.6}},
    "barbituric acid": {"smiles": 'O=C1CC(=O)NC(=O)N1',
                        "pKi": {"GABAA_BARB": 3.0}},
    "MK-801": {"smiles": 'CC12c3ccccc3CC(c3ccccc31)N2', "pKi": {"NMDA": 8.3}},
    "DOI": {"smiles": 'CC(N)Cc1cc(OC)c(I)cc1OC', "pKi": {"5HT2A": 8.8, "5HT2C": 8.4}},
    "THC": {"smiles": 'CCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)=CC21', "pKi": {"CB1": 7.4}},
    "MDMA": {"smiles": 'CC(NC)Cc1ccc2OCOc2c1',
             "pKi": {"SERT": 5.7, "NET": 6.0, "DAT": 5.2}},
    # Venlafaxine carries an explicit *inactive* at the mu-opioid receptor.
    # Adding tramadol's opioid affinity above gave venlafaxine a predicted
    # pKi of 6.7 there, inherited by similarity: the two really are close --
    # both are phenyl-cyclohexanol amines -- and the kernel had no reason to
    # separate them.  Venlafaxine does not bind the receptor at any relevant
    # concentration, so the remedy is to supply that fact rather than to widen
    # the applicability gate.  An explicit inactive is evidence in exactly the
    # way an affinity is.
    "venlafaxine": {"smiles": 'COc1ccc(C(CN(C)C)C2(O)CCCCC2)cc1',
                    "pKi": {"SERT": 7.0, "NET": 5.7, "MOR": 4.3}},
    "modafinil": {"smiles": 'NC(=O)CS(=O)C(c1ccccc1)c1ccccc1', "pKi": {"DAT": 5.4}},
    "WAY-100635": {"smiles": 'COc1ccccc1N1CCN(CCN(C(=O)C2CCCCC2)c2ccccn2)CC1', "pKi": {"5HT1A": 9.4}},
    "dofetilide": {"smiles": 'CN(CCOc1ccc(NS(C)(=O)=O)cc1)CCc1ccc(NS(C)(=O)=O)cc1', "pKi": {"hERG": 7.7}},
    "harmaline": {"smiles": 'CC1=NCCc2c1[nH]c1cc(OC)ccc21', "pKi": {"MAO_A": 7.3}},
    "fenfluramine": {"smiles": 'CCNC(C)Cc1cccc(C(F)(F)F)c1', "pKi": {"SERT": 6.3}},
    "tramadol": {"smiles": 'COc1cccc(C2(O)CCCCC2CN(C)C)c1',
                 "pKi": {"MOR": 5.7, "NET": 5.5, "SERT": 5.3}},

}

#: experimental octanol/water logP, for calibrating the atom-contribution model
LOGP_REFERENCE: dict[str, tuple[str, float]] = {
    "benzene": ("c1ccccc1", 2.13),
    "toluene": ("Cc1ccccc1", 2.73),
    "phenol": ("Oc1ccccc1", 1.46),
    "aniline": ("Nc1ccccc1", 0.90),
    "nitrobenzene": ("O=[N+]([O-])c1ccccc1", 1.85),
    "chlorobenzene": ("Clc1ccccc1", 2.84),
    "naphthalene": ("c1ccc2ccccc2c1", 3.30),
    "biphenyl": ("c1ccc(cc1)-c1ccccc1", 4.01),
    "pyridine": ("c1ccncc1", 0.65),
    "ethanol": ("CCO", -0.31),
    "butanol": ("CCCCO", 0.88),
    "acetone": ("CC(C)=O", -0.24),
    "diethyl_ether": ("CCOCC", 0.89),
    "acetic_acid": ("CC(=O)O", -0.17),
    "benzoic_acid": ("OC(=O)c1ccccc1", 1.87),
    "aspirin": ("CC(=O)Oc1ccccc1C(=O)O", 1.19),
    "caffeine": ("Cn1cnc2n(C)c(=O)n(C)c(=O)c12", -0.07),
    "theophylline": ("Cn1c(=O)c2[nH]cnc2n(C)c1=O", -0.02),
    "paracetamol": ("CC(=O)Nc1ccc(O)cc1", 0.46),
    "ibuprofen": ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", 3.97),
    "diazepam": ("CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1", 2.82),
    "chlorpromazine": ("CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21", 5.35),
    "haloperidol": ("O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", 4.30),
    "clozapine": ("CN1CCN(CC1)C1=Nc2cc(Cl)ccc2Nc2ccccc21", 3.23),
    "olanzapine": ("CN1CCN(CC1)C1=Nc2cc(C)sc2Nc2ccccc21", 2.90),
    "risperidone": ("CC1=C(CCN2CCC(CC2)c2noc3cc(F)ccc23)C(=O)N2CCCCC2=N1", 3.04),
    "amphetamine": ("CC(N)Cc1ccccc1", 1.76),
    "methamphetamine": ("CNC(C)Cc1ccccc1", 2.07),
    "dopamine": ("NCCc1ccc(O)c(O)c1", -0.98),
    "serotonin": ("NCCc1c[nH]c2ccc(O)cc12", 0.21),
    "nicotine": ("CN1CCCC1c1cccnc1", 1.17),
    "cocaine": ("COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C", 2.30),
    "morphine": ("CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5", 0.89),
    "fluoxetine": ("CNCCC(Oc1ccc(cc1)C(F)(F)F)c1ccccc1", 4.05),
    "imipramine": ("CN(C)CCCN1c2ccccc2CCc2ccccc21", 4.80),
    "amitriptyline": ("CN(C)CCC=C1c2ccccc2CCc2ccccc21", 4.92),
    "propranolol": ("CC(C)NCC(O)COc1cccc2ccccc12", 3.48),
    "atenolol": ("CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", 0.16),
    "diphenhydramine": ("CN(C)CCOC(c1ccccc1)c1ccccc1", 3.27),
    "sulpiride": ("CCN1CCCC1CNC(=O)c1cc(S(N)(=O)=O)ccc1OC", 0.57),
    "verapamil": ("COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC", 3.79),
    "lidocaine": ("CCN(CC)CC(=O)Nc1c(C)cccc1C", 2.44),
    "warfarin": ("CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", 2.70),
    "indomethacin": ("COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", 4.27),
    "phenytoin": ("O=C1NC(=O)NC1(c1ccccc1)c1ccccc1", 2.47),
    "carbamazepine": ("NC(=O)N1c2ccccc2C=Cc2ccccc21", 2.45),
    "valproic_acid": ("CCCC(CCC)C(=O)O", 2.75),
    "ketamine": ("CNC1(c2ccccc2Cl)CCCCC1=O", 2.18),
    "amantadine": ("NC12CC3CC(CC(C3)C1)C2", 2.44),
    "levodopa": ("NC(Cc1ccc(O)c(O)c1)C(=O)O", -2.39),
    "histamine": ("NCCc1c[nH]cn1", -0.70),
    "glucose": ("OCC1OC(O)C(O)C(O)C1O", -3.24),
    "urea": ("NC(N)=O", -2.11),
    "procaine": ("CCN(CC)CCOC(=O)c1ccc(N)cc1", 1.95),
    "quinidine": ("C=CC1CN2CCC1CC2C(O)c1ccnc2ccc(OC)cc12", 2.90),
}

#: Fraction unbound in rat plasma, measured values where available.  This is
#: the override the simulation uses, so an entry here silences the derived
#: relationship entirely -- which makes a wrong entry worse than no entry, and
#: three of them were wrong in the same way: they were HUMAN values.  A drug's
#: binding is not a property of the drug alone but of the drug and the
#: species' albumin and alpha-1-acid glycoprotein, and for olanzapine the two
#: differ ninefold.  Every value corrected below is now cited in
#: `data/literature/pkinetics.py` beside the corpus row it matches.
#:
#: The unbound fraction sets tissue partitioning as well as free
#: concentration, so an error here moves distribution volume by the same
#: factor and exposure with it.
FU_PLASMA_REFERENCE: dict[str, float] = {
    "haloperidol": 0.08, "clozapine": 0.05,
    "olanzapine": 0.598,      # Huang et al. 2023; was 0.07, the human value
    "risperidone": 0.10, "sulpiride": 0.60, "raclopride": 0.30,
    "amphetamine": 0.80, "cocaine": 0.10, "fluoxetine": 0.05,
    "imipramine": 0.09, "citalopram": 0.20,
    "caffeine": 0.96,         # Callegari et al. 2005; was 0.70, near the
                              # human 0.64 rather than the rat 0.96-0.98
    "diclofenac": 0.0056,     # Lombardo et al. 2013 supplementary, rat row
    "gabapentin": 0.98,       # Radulovic et al. 1995, binding under 3%
    "quinpirole": 0.70, "SCH-23390": 0.25,
    "diazepam": 0.196,        # Friedman et al. 1986; was 0.04
    "ketamine": 0.435,        # Wang et al. 2025
    "valproate": 0.366,       # Loscher 1978; was absent, the row said 0.02
    "ibuprofen": 0.055,       # Shah & Jung 1987
}

#: Measured first-order hydrolysis half-life in RAT BLOOD or PLASMA, minutes.
#:
#: The rate for the blood hydrolysis route, which exists only where it was
#: measured.  Rat blood is a genuine eliminating organ for a carboxylesterase
#: substrate -- its plasma carboxylesterase activity is about eighty times the
#: human level (Rudakova et al. 2011, Bull Exp Biol Med 152:73) -- but which
#: esters it hydrolyses fast is not predictable from the structure, and the
#: measured values below span four orders of magnitude.
#:
#: Cocaine is the instructive entry and the reason this table is annotated
#: rather than bare. Its blood hydrolysis is SLOW, so this route explains
#: essentially none of its clearance: the measurement contributes about 0.06
#: mL/min/kg against a measured systemic clearance of 201. Rat plasma
#: butyrylcholinesterase, the enzyme that cleaves cocaine's benzoyl ester, is
#: about thirty times LOWER than human even while plasma carboxylesterase is
#: eighty times higher; adding horse-serum cholinesterase to rat plasma cuts
#: cocaine's half-life from over five hours to under five minutes, which is
#: how little of the enzyme is natively there. So cocaine's rapid clearance is
#: hepatic and tissue esterase, not blood esterase, and no retrieved source
#: measures that tissue rate in the rat. Entering the blood number here is
#: what makes the remaining gap explicit instead of letting a plausible
#: mechanism absorb it.
BLOOD_HYDROLYSIS_HALF_LIFE_MIN: dict[str, float] = {
    # Sukbuntherng J, Martin C, Pak CC, Mayersohn M. J Pharm Sci
    # 1996;85(6):567-571, DOI 10.1021/js960026h: whole blood, male
    # Sprague-Dawley, 37 C, 500-4000 ng/mL, first-order and
    # concentration-independent.  The paper reports a blood degradation
    # clearance of 0.056 +/- 0.003 mL/min/kg "assuming blood volume to be 64
    # mL/kg", which is a rate constant of 8.75e-4 per min, so a half-life of
    # 792 min.  The authors' own comment: "a value considerably smaller than
    # estimates of systemic clearance."
    "cocaine": 792.0,
    # Bakar SK, Niazi S. J Pharm Sci 1983;72(9):1024-1026, DOI
    # 10.1002/jps.2600720914: freshly drawn rat whole blood, half-life about
    # 13 min, thirteen times faster than in plasma.  Bahar & Imai (Drug Metab
    # Dispos 2013;41:1450) show carboxylesterase accounts for about 85% of rat
    # plasma aspirin hydrolysis, which is the species difference above acting
    # on a compound that is actually a substrate for it.
    "aspirin": 13.0,
}


def _merge_panel() -> None:
    """Fold the extended target panel into the primary tables.

    Kept in a separate module for readability, merged here so that every
    consumer sees one set of targets, one affinity prior and one efficacy
    table.  Entries already present in the primary tables win, so the panel can
    never silently override a value entered here.
    """
    from . import panel

    for k, v in panel.EXTRA_TARGETS.items():
        TARGETS.setdefault(k, v)
    for tgt, dens in list(panel.REGIONAL_DENSITIES.items()) + \
            list(panel.COMPLETION_DENSITIES.items()):
        t = TARGETS.get(tgt)
        if t is None:
            continue
        for site, nM in dens.items():
            t.density_nM.setdefault(site, nM)
    SITE_TO_TISSUE.update(panel.EXTRA_SITE_TO_TISSUE)
    for name, rec in panel.EXTRA_AFFINITY.items():
        if name in AFFINITY_PRIOR:
            AFFINITY_PRIOR[name]["pKi"].update(
                {t: v for t, v in rec["pKi"].items()
                 if t not in AFFINITY_PRIOR[name]["pKi"]})
        else:
            AFFINITY_PRIOR[name] = {"smiles": rec["smiles"],
                                    "pKi": dict(rec["pKi"])}
    for name, rec in panel.COVERAGE_LIGANDS.items():
        if name in AFFINITY_PRIOR:
            AFFINITY_PRIOR[name]["pKi"].update(
                {t: v for t, v in rec["pKi"].items()
                 if t not in AFFINITY_PRIOR[name]["pKi"]})
        else:
            AFFINITY_PRIOR[name] = {"smiles": rec["smiles"],
                                    "pKi": dict(rec["pKi"])}
    for name, extra in panel.PANEL_ADDITIONS.items():
        rec = AFFINITY_PRIOR.get(name)
        if rec is None:
            continue
        for t, v in extra.items():
            rec["pKi"].setdefault(t, v)
    for k, v in panel.EXTRA_EFFICACY.items():
        EFFICACY_PRIOR.setdefault(k, v)


AFFINITY_SD = 0.5     # log10 units assumed on every prior pKi
LOGP_SD = 0.3


def panel_coverage() -> dict:
    """How many annotated ligands each target has, and which are unmodelled.

    Coverage is uneven by construction.  A target with fewer than three ligands
    cannot support a model and is reported here rather than quietly dropped, so
    that a gap in the panel is visible as a gap.
    """
    counts: dict[str, int] = {}
    for rec in AFFINITY_PRIOR.values():
        for t in rec["pKi"]:
            counts[t] = counts.get(t, 0) + 1
    modelled = {t: n for t, n in counts.items() if n >= 3}
    return {
        "targets_declared": len(TARGETS),
        "targets_with_data": len(counts),
        "targets_modelled": len(modelled),
        "targets_unmodelled": sorted(set(TARGETS) - set(modelled)),
        "ligands": len(AFFINITY_PRIOR),
        "measurements": sum(counts.values()),
        "ligands_per_target": dict(sorted(counts.items(),
                                          key=lambda kv: -kv[1])),
    }


def affinity_rows() -> list[dict]:
    rows = []
    for name, rec in AFFINITY_PRIOR.items():
        for tgt, pki in rec["pKi"].items():
            rows.append(
                {"name": name, "smiles": rec["smiles"], "target": tgt,
                 "pKi": float(pki), "source": "literature_consensus_prior",
                 "evidence": "nominal", "sd": AFFINITY_SD}
            )
    return rows


def load_affinity_csv(path: str | Path) -> list[dict]:
    """Load user-curated affinity data; these rows override the built-in prior."""
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                pki = float(r["pKi"])
            except (KeyError, TypeError, ValueError):
                ki = r.get("Ki_nM")
                if not ki:
                    continue
                pki = 9.0 - math.log10(max(float(ki), 1e-6))
            rows.append(
                {"name": r["name"], "smiles": r["smiles"],
                 "target": r["target"], "pKi": pki,
                 "source": r.get("source", str(path)),
                 "evidence": "measured",
                 "sd": float(r.get("sd", 0.2))}
            )
    return rows


# ---------------------------------------------------------------------------
# functional efficacy prior
# ---------------------------------------------------------------------------

#: Intrinsic efficacy on the operational (Black-Leff) scale.  tau is the
#: transducer ratio for a *fully occupied* receptor pool: tau >> 1 is a full
#: agonist, tau ~ 0.3-3 a partial agonist, tau = 0 a neutral antagonist, and a
#: negative value denotes inverse agonism against constitutive activity.
#:
#: Efficacy is the single weakest inferable property in the whole platform:
#: structure predicts binding far better than it predicts what binding does.
#: Entries here are classifications from pharmacological literature, and any
#: novel compound's efficacy is reported with explicitly low confidence.
EFFICACY_PRIOR: dict[tuple[str, str], float] = {
    # Enzyme and channel-subunit inhibitors: tau = 0, the convention here for
    # an occupancy whose effect is loss of the target's function.
    ("ibuprofen", "COX1"): 0.0, ("ibuprofen", "COX2"): 0.0,
    ("indomethacin", "COX1"): 0.0, ("indomethacin", "COX2"): 0.0,
    ("paracetamol", "COX1"): 0.0, ("paracetamol", "COX2"): 0.0,
    ("celecoxib", "COX2"): 0.0, ("celecoxib", "COX1"): 0.0,
    ("aspirin", "COX1"): 0.0, ("aspirin", "COX2"): 0.0,
    ("naproxen", "COX1"): 0.0, ("naproxen", "COX2"): 0.0,
    ("diclofenac", "COX1"): 0.0, ("diclofenac", "COX2"): 0.0,
    ("gabapentin", "CACNA2D1"): 0.0, ("pregabalin", "CACNA2D1"): 0.0,
    # A barbiturate is a positive modulator that becomes a direct agonist as
    # occupancy rises, which is the whole clinical difference from a
    # benzodiazepine, so its transducer ratio is high rather than zero.
    ("pentobarbital", "GABAA_BARB"): 3.0,
    ("U-50488", "KOR"): 8.0, ("U-50488", "MOR"): 0.0,
    ("GABA", "CACNA2D1"): 0.0, ("vigabatrin", "CACNA2D1"): 0.0,
    ("phenobarbital", "GABAA_BARB"): 2.0,
    ("amobarbital", "GABAA_BARB"): 2.5,
    ("thiopental", "GABAA_BARB"): 3.5,
    ("barbituric acid", "GABAA_BARB"): 0.0,
    ("adenosine", "A1R"): 10.0, ("adenosine", "A2A"): 10.0,
    ("NECA", "A1R"): 10.0, ("NECA", "A2A"): 10.0,
    ("CGS-21680", "A2A"): 9.0, ("CGS-21680", "A1R"): 4.0,
    ("caffeine", "A1R"): 0.0, ("caffeine", "A2A"): 0.0,
    ("theophylline", "A1R"): 0.0, ("theophylline", "A2A"): 0.0,
    ("istradefylline", "A2A"): 0.0, ("istradefylline", "A1R"): 0.0,
    ("SCH-58261", "A2A"): 0.0, ("SCH-58261", "A1R"): 0.0,
    ("DPCPX", "A1R"): 0.0, ("DPCPX", "A2A"): 0.0,
    ("dopamine", "D1"): 10.0, ("dopamine", "D2"): 10.0, ("dopamine", "D3"): 10.0,
    ("apomorphine", "D1"): 3.0, ("apomorphine", "D2"): 6.0,
    ("quinpirole", "D2"): 8.0, ("quinpirole", "D3"): 10.0,
    ("ropinirole", "D2"): 6.0, ("ropinirole", "D3"): 8.0,
    ("pramipexole", "D2"): 6.0, ("pramipexole", "D3"): 9.0,
    ("SKF-81297", "D1"): 9.0,
    ("haloperidol", "D2"): -0.25, ("haloperidol", "D1"): 0.0,
    ("haloperidol", "D3"): -0.2, ("haloperidol", "5HT2A"): 0.0,
    ("haloperidol", "A1A"): 0.0, ("haloperidol", "hERG"): -1.0,
    ("chlorpromazine", "D2"): -0.2, ("chlorpromazine", "5HT2A"): -0.1,
    ("chlorpromazine", "H1"): -0.1, ("chlorpromazine", "A1A"): 0.0,
    ("chlorpromazine", "M1"): 0.0, ("chlorpromazine", "D1"): 0.0,
    ("clozapine", "D2"): -0.1, ("clozapine", "5HT2A"): -0.3,
    ("clozapine", "H1"): -0.3, ("clozapine", "M1"): 0.2,
    ("clozapine", "5HT1A"): 0.5, ("clozapine", "A1A"): 0.0,
    ("clozapine", "D1"): 0.0, ("clozapine", "D3"): 0.0,
    ("olanzapine", "D2"): -0.1, ("olanzapine", "5HT2A"): -0.2,
    ("olanzapine", "H1"): -0.2, ("olanzapine", "M1"): 0.0,
    ("olanzapine", "D1"): 0.0, ("olanzapine", "A1A"): 0.0,
    ("risperidone", "D2"): 0.0, ("risperidone", "5HT2A"): -0.2,
    ("risperidone", "A1A"): 0.0, ("risperidone", "H1"): 0.0,
    ("risperidone", "M1"): 0.0,
    ("quetiapine", "D2"): 0.0, ("quetiapine", "5HT2A"): -0.1,
    ("quetiapine", "H1"): -0.2, ("quetiapine", "A1A"): 0.0,
    ("quetiapine", "M1"): 0.0,
    ("aripiprazole", "D2"): 0.6, ("aripiprazole", "D3"): 0.5,
    ("aripiprazole", "5HT1A"): 1.2, ("aripiprazole", "5HT2A"): -0.1,
    ("aripiprazole", "A1A"): 0.0, ("aripiprazole", "H1"): 0.0,
    ("ziprasidone", "D2"): 0.0, ("ziprasidone", "5HT2A"): -0.2,
    ("ziprasidone", "5HT1A"): 1.0, ("ziprasidone", "A1A"): 0.0,
    ("ziprasidone", "H1"): 0.0,
    ("sulpiride", "D2"): -0.1, ("sulpiride", "D3"): 0.0,
    ("raclopride", "D2"): -0.1, ("raclopride", "D3"): 0.0,
    ("SCH-23390", "D1"): -0.3, ("SCH-23390", "D2"): 0.0,
    ("SCH-23390", "5HT2A"): 0.0,
    ("ketanserin", "5HT2A"): -0.2, ("ketanserin", "A1A"): 0.0,
    ("ketanserin", "H1"): 0.0, ("ketanserin", "D2"): 0.0,
    ("8-OH-DPAT", "5HT1A"): 9.0, ("8-OH-DPAT", "5HT2A"): 0.0,
    ("8-OH-DPAT", "D2"): 0.0,
    ("buspirone", "5HT1A"): 2.0, ("buspirone", "D2"): 0.2,
    ("buspirone", "A1A"): 0.0,
    ("serotonin", "5HT1A"): 10.0, ("serotonin", "5HT2A"): 10.0,
    ("prazosin", "A1A"): -0.2, ("prazosin", "5HT2A"): 0.0,
    ("prazosin", "D2"): 0.0,
    ("diphenhydramine", "H1"): -0.2, ("diphenhydramine", "M1"): 0.0,
    ("scopolamine", "M1"): -0.2,
    ("terfenadine", "H1"): -0.2, ("terfenadine", "hERG"): -1.0,
    ("cisapride", "hERG"): -1.0,
    # transporter inhibitors: tau = 0 on the GPCR scale; their action is
    # uptake blockade, handled by the transporter model, not by tau.
    ("cocaine", "DAT"): 0.0, ("cocaine", "SERT"): 0.0, ("cocaine", "NET"): 0.0,
    ("cocaine", "M1"): 0.0,
    ("methylphenidate", "DAT"): 0.0, ("methylphenidate", "NET"): 0.0,
    ("methylphenidate", "SERT"): 0.0,
    ("GBR-12909", "DAT"): 0.0, ("GBR-12909", "SERT"): 0.0,
    ("GBR-12909", "NET"): 0.0,
    ("fluoxetine", "SERT"): 0.0, ("fluoxetine", "NET"): 0.0,
    ("fluoxetine", "DAT"): 0.0, ("fluoxetine", "5HT2A"): -0.1,
    ("citalopram", "SERT"): 0.0, ("citalopram", "NET"): 0.0,
    ("citalopram", "H1"): 0.0,
    ("paroxetine", "SERT"): 0.0, ("paroxetine", "NET"): 0.0,
    ("paroxetine", "M1"): 0.0,
    ("imipramine", "SERT"): 0.0, ("imipramine", "NET"): 0.0,
    ("imipramine", "H1"): 0.0, ("imipramine", "M1"): 0.0,
    ("imipramine", "A1A"): 0.0,
    ("desipramine", "NET"): 0.0, ("desipramine", "SERT"): 0.0,
    ("desipramine", "H1"): 0.0, ("desipramine", "M1"): 0.0,
    ("atomoxetine", "NET"): 0.0, ("atomoxetine", "SERT"): 0.0,
    ("atomoxetine", "DAT"): 0.0,
    ("reboxetine", "NET"): 0.0, ("reboxetine", "SERT"): 0.0,
    ("bupropion", "DAT"): 0.0, ("bupropion", "NET"): 0.0,
    ("amphetamine", "DAT"): 0.0, ("amphetamine", "NET"): 0.0,
    ("amphetamine", "SERT"): 0.0,
}

#: Compounds that are substrates of a monoamine transporter and therefore act
#: as releasers (reverse transport) rather than pure uptake blockers.  This is
#: a mechanistic class distinction that binding affinity alone cannot express.
RELEASER_PRIOR: dict[str, dict[str, float]] = {
    # name -> transporter -> releasing efficacy (0 = pure blocker, 1 = full substrate)
    "amphetamine": {"DAT": 1.0, "NET": 1.0, "SERT": 0.15},
    "methamphetamine": {"DAT": 1.0, "NET": 0.9, "SERT": 0.25},
    "cocaine": {"DAT": 0.0, "NET": 0.0, "SERT": 0.0},
    "methylphenidate": {"DAT": 0.0, "NET": 0.0},
    "GBR-12909": {"DAT": 0.0},
    "fluoxetine": {"SERT": 0.0},
    "citalopram": {"SERT": 0.0},
    "paroxetine": {"SERT": 0.0},
    "imipramine": {"SERT": 0.0, "NET": 0.0},
    "desipramine": {"NET": 0.0},
    "atomoxetine": {"NET": 0.0},
    "reboxetine": {"NET": 0.0},
    "bupropion": {"DAT": 0.0, "NET": 0.0},
    # Annotated because their release potencies are measured below, and an
    # efficacy guessed by a structural rule alongside a measured potency would
    # be the weaker half deciding the result.  Fenfluramine's zero at the
    # dopamine transporter is a measurement, not an omission: it releases no
    # dopamine up to 10 uM.
    "MDMA": {"SERT": 1.0, "NET": 1.0, "DAT": 0.9},
    "fenfluramine": {"SERT": 1.0, "NET": 0.8, "DAT": 0.0},
}


#: Measured potency for *releasing* a transmitter, EC50 in nM, from the rat
#: brain synaptosome release assay.
#:
#: This is a different quantity from the binding constant, and conflating them
#: was a real error in this model rather than a refinement of one.  Binding
#: affinity at a monoamine transporter describes *uptake inhibition*: the
#: concentration at which a ligand occupies the carrier and stops it carrying.
#: Releasing is a transport cycle the substrate has to be carried through, and
#: it has its own concentration-response, which for the amphetamines lies one
#: to two orders of magnitude below the binding constant.  Driving reverse
#: transport from binding occupancy therefore puts the whole releaser class in
#: the wrong regime: at any dose that produces a behavioural effect, release is
#: already saturated, and an occupancy of thirty-six per cent against
#: sixty-six is a difference the pharmacology does not have.
#:
#: The practical consequence is that these numbers *remove* a free parameter
#: rather than adding one.  With the drive saturated, a releaser's regional
#: pattern has to come from the clearance physiology of each terminal field,
#: which is measured independently, instead of from the ratio of two
#: dissociation constants.
#:
#: ``Evidence.MEASURED``: these are reported EC50 values from the Rothman and
#: Baumann rat synaptosome series, not consensus estimates.  Dopamine release
#: is assayed in caudate, noradrenaline in hypothalamus and serotonin in whole
#: brain or cortex, and the figures are for the isomer named.  A compound
#: absent from this table has no measured release potency, which the engine
#: reports as such rather than filling in: a potency inferred from a
#: structural neighbour would be exactly the invention the applicability gate
#: exists to refuse.
RELEASE_EC50_nM: dict[str, dict[str, float]] = {
    # name -> transporter -> EC50 for release, nM
    "amphetamine": {"DAT": 24.8, "NET": 7.2, "SERT": 1765.0},
    "methamphetamine": {"DAT": 24.0, "NET": 12.0, "SERT": 736.0},
    "MDMA": {"DAT": 142.0, "NET": 110.0, "SERT": 70.8},
    # (+/-)-fenfluramine: a serotonin releaser with a noradrenaline component
    # and no dopamine release at all up to 10 uM, which is the cleanest
    # selectivity contrast in the set and the one a binding-driven drive
    # cannot reproduce.
    "fenfluramine": {"SERT": 51.7, "NET": 302.0, "DAT": 10000.0},
}


#: Experimental pKa of the strongest basic centre, for *checking* the
#: rule-based pKa prediction rather than for fitting it.
#:
#: These are literature-consensus values for well-characterised drugs
#: (``Evidence.NOMINAL`` in the sense used throughout this package: a
#: consensus figure, not a primary source).  They exist so the pKa model can
#: be scored, and nothing in the prediction path is fitted to them: the
#: substituent increments in ``chem._INDUCTIVE_BETA`` come from the published
#: rule-based scheme instead.  Fitting them here and scoring them here would
#: make the error meaningless, and pKa feeds logD, the free fraction and every
#: partition coefficient, so that error has to stay honest.
#:
#: Caffeine is in the table because it is the model's worst case and dropping
#: it would flatter the summary: its basic centre is an imidazole nitrogen
#: cross-conjugated to two amide carbonyls, which the attenuated-increment
#: scheme under-corrects by several log units.
PKA_BASE_REFERENCE: dict[str, float] = {
    "amphetamine": 9.9,
    "amisulpride": 9.1,
    "atenolol": 9.6,
    "caffeine": 0.6,
    "clozapine": 7.6,
    "cocaine": 8.6,
    "diazepam": 3.4,
    "donepezil": 8.9,
    "fluoxetine": 9.8,
    "haloperidol": 8.3,
    "ketamine": 7.5,
    "loperamide": 8.6,
    "morphine": 8.2,
    "nicotine": 8.0,
    "olanzapine": 7.4,
    "quetiapine": 6.8,
    "risperidone": 8.2,
    "sulpiride": 9.0,
}

#: Simple amines with no drug-like substitution, which anchor the parent
#: classes the increments are applied to.  A scheme that gets these wrong is
#: wrong at the root rather than at the correction.
PKA_BASE_ANCHORS: dict[str, tuple[str, float]] = {
    "ethylamine": ("CCN", 10.7),
    "diethylamine": ("CCNCC", 10.8),
    "triethylamine": ("CCN(CC)CC", 10.7),
    "benzylamine": ("NCc1ccccc1", 9.3),
    "2-aminoethanol": ("NCCO", 9.5),
    "aniline": ("Nc1ccccc1", 4.6),
    "pyridine": ("c1ccncc1", 5.2),
}


# The extended panel is merged last, once every primary table above exists.
_merge_panel()
