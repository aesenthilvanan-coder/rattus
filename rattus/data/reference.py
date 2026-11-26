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

#: fraction unbound in rat plasma, measured values where available
FU_PLASMA_REFERENCE: dict[str, float] = {
    "haloperidol": 0.08, "clozapine": 0.05, "olanzapine": 0.07,
    "risperidone": 0.10, "sulpiride": 0.60, "raclopride": 0.30,
    "amphetamine": 0.80, "cocaine": 0.10, "fluoxetine": 0.05,
    "imipramine": 0.09, "citalopram": 0.20, "caffeine": 0.70,
    "quinpirole": 0.70, "SCH-23390": 0.25, "diazepam": 0.04,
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
