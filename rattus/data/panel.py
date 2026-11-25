"""Extended target panel.

Same provenance rules as ``reference.py``: every affinity here is a
literature-consensus approximation tagged ``Evidence.NOMINAL`` with an assumed
spread of 0.5 log units, entered to give the molecular engine a calibration
prior across a wide target space.  They are not a curated primary-source
dataset.

Breadth matters for a different reason than depth.  A model with twelve targets
cannot discover that a novel molecule's dose-limiting problem is somewhere the
designer did not think to look; the point of a wide panel is that the
applicability-domain gate then reports a target as *not assessable* rather than
silently absent.  Coverage is uneven and deliberately visible: a target with
fewer than three annotated ligands gets no model at all and is reported as
unmodelled.
"""

from __future__ import annotations

from .reference import Target

# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------

EXTRA_TARGETS: dict[str, Target] = {
    # --- serotonin receptor subtypes ---------------------------------------
    "5HT1B": Target("5HT1B", "Htr1b", "aminergic GPCR", "Gi",
                    {"dorsal_striatum": 12.0, "substantia_nigra": 10.0,
                     "hippocampus": 8.0, "raphe": 15.0}),
    "5HT1D": Target("5HT1D", "Htr1d", "aminergic GPCR", "Gi",
                    {"dorsal_striatum": 4.0, "raphe": 6.0}),
    "5HT2C": Target("5HT2C", "Htr2c", "aminergic GPCR", "Gq",
                    {"nucleus_accumbens": 14.0, "prefrontal_cortex": 10.0,
                     "substantia_nigra": 8.0, "hypothalamus": 12.0,
                     "choroid_plexus": 40.0}),
    "5HT3": Target("5HT3", "Htr3a", "ligand-gated cation channel", "channel",
                   {"brainstem": 14.0, "hippocampus": 6.0, "gut": 20.0}),
    "5HT6": Target("5HT6", "Htr6", "aminergic GPCR", "Gs",
                   {"dorsal_striatum": 16.0, "nucleus_accumbens": 12.0,
                    "hippocampus": 8.0}),
    "5HT7": Target("5HT7", "Htr7", "aminergic GPCR", "Gs",
                   {"hypothalamus": 14.0, "thalamus": 10.0,
                    "hippocampus": 8.0, "prefrontal_cortex": 6.0}),
    # --- dopamine receptor subtypes ----------------------------------------
    "D4": Target("D4", "Drd4", "aminergic GPCR", "Gi",
                 {"prefrontal_cortex": 6.0, "amygdala": 5.0, "retina": 8.0}),
    "D5": Target("D5", "Drd5", "aminergic GPCR", "Gs",
                 {"hippocampus": 5.0, "prefrontal_cortex": 4.0}),
    # --- adrenergic ---------------------------------------------------------
    "A1B": Target("A1B", "Adra1b", "aminergic GPCR", "Gq",
                  {"prefrontal_cortex": 8.0, "vasculature": 18.0,
                   "liver": 10.0}),
    "A2A_adr": Target("A2A_adr", "Adra2a", "aminergic GPCR", "Gi",
                      {"prefrontal_cortex": 14.0, "locus_coeruleus": 25.0,
                       "brainstem": 12.0, "vasculature": 10.0}),
    "B1": Target("B1", "Adrb1", "aminergic GPCR", "Gs",
                 {"heart": 30.0, "kidney": 8.0, "prefrontal_cortex": 4.0}),
    "B2": Target("B2", "Adrb2", "aminergic GPCR", "Gs",
                 {"lung": 25.0, "vasculature": 14.0, "skeletal_muscle": 10.0}),
    # --- muscarinic subtypes ------------------------------------------------
    "M2": Target("M2", "Chrm2", "aminergic GPCR", "Gi",
                 {"heart": 35.0, "brainstem": 12.0, "prefrontal_cortex": 8.0,
                  "dorsal_striatum": 6.0}),
    "M3": Target("M3", "Chrm3", "aminergic GPCR", "Gq",
                 {"gut": 25.0, "lung": 18.0, "salivary_gland": 30.0,
                  "vasculature": 8.0}),
    "M4": Target("M4", "Chrm4", "aminergic GPCR", "Gi",
                 {"dorsal_striatum": 28.0, "nucleus_accumbens": 20.0,
                  "prefrontal_cortex": 6.0}),
    "M5": Target("M5", "Chrm5", "aminergic GPCR", "Gq",
                 {"substantia_nigra": 6.0, "vta": 6.0, "hippocampus": 3.0}),
    # --- histamine ----------------------------------------------------------
    "H2": Target("H2", "Hrh2", "aminergic GPCR", "Gs",
                 {"stomach": 30.0, "heart": 10.0, "prefrontal_cortex": 5.0}),
    "H3": Target("H3", "Hrh3", "aminergic GPCR", "Gi",
                 {"dorsal_striatum": 18.0, "prefrontal_cortex": 14.0,
                  "hypothalamus": 16.0}),
    # --- opioid -------------------------------------------------------------
    "MOR": Target("MOR", "Oprm1", "peptide GPCR", "Gi",
                  {"brainstem": 20.0, "nucleus_accumbens": 16.0,
                   "dorsal_striatum": 12.0, "vta": 14.0, "gut": 10.0,
                   "spinal_cord": 18.0}),
    "KOR": Target("KOR", "Oprk1", "peptide GPCR", "Gi",
                  {"nucleus_accumbens": 14.0, "dorsal_striatum": 10.0,
                   "hypothalamus": 10.0, "spinal_cord": 12.0}),
    "DOR": Target("DOR", "Oprd1", "peptide GPCR", "Gi",
                  {"dorsal_striatum": 12.0, "prefrontal_cortex": 10.0,
                   "spinal_cord": 8.0}),
    # --- glutamate ----------------------------------------------------------
    "NMDA": Target("NMDA", "Grin1", "ligand-gated cation channel", "channel",
                   {"prefrontal_cortex": 30.0, "hippocampus": 35.0,
                    "dorsal_striatum": 25.0, "motor_cortex": 28.0},
                   note="open-channel (PCP) site"),
    "mGluR5": Target("mGluR5", "Grm5", "class C GPCR", "Gq",
                     {"dorsal_striatum": 24.0, "hippocampus": 20.0,
                      "prefrontal_cortex": 18.0}),
    # --- inhibitory ---------------------------------------------------------
    "GABAA_BZ": Target("GABAA_BZ", "Gabra1", "ligand-gated chloride channel",
                       "channel",
                       {"prefrontal_cortex": 30.0, "motor_cortex": 28.0,
                        "hippocampus": 26.0, "cerebellum": 32.0,
                        "thalamus": 24.0},
                       note="benzodiazepine allosteric site"),
    # --- nicotinic ----------------------------------------------------------
    "nAChR_a4b2": Target("nAChR_a4b2", "Chrna4", "ligand-gated cation channel",
                         "channel",
                         {"vta": 12.0, "thalamus": 16.0,
                          "prefrontal_cortex": 10.0}),
    "nAChR_a7": Target("nAChR_a7", "Chrna7", "ligand-gated cation channel",
                       "channel",
                       {"hippocampus": 14.0, "prefrontal_cortex": 10.0}),
    # --- cannabinoid --------------------------------------------------------
    "CB1": Target("CB1", "Cnr1", "lipid GPCR", "Gi",
                  {"dorsal_striatum": 30.0, "hippocampus": 28.0,
                   "cerebellum": 34.0, "prefrontal_cortex": 20.0}),
    # --- orexin -------------------------------------------------------------
    "OX1": Target("OX1", "Hcrtr1", "peptide GPCR", "Gq",
                  {"hypothalamus": 14.0, "locus_coeruleus": 12.0}),
    "OX2": Target("OX2", "Hcrtr2", "peptide GPCR", "Gq",
                  {"hypothalamus": 16.0, "brainstem": 10.0}),
    # --- sigma --------------------------------------------------------------
    "SIGMA1": Target("SIGMA1", "Sigmar1", "chaperone", "channel",
                     {"prefrontal_cortex": 14.0, "brainstem": 10.0,
                      "liver": 20.0}),
    # --- enzymes ------------------------------------------------------------
    "MAO_A": Target("MAO_A", "Maoa", "enzyme", "enzyme",
                    {"liver": 40.0, "gut": 30.0, "brainstem": 20.0,
                     "prefrontal_cortex": 14.0}),
    "MAO_B": Target("MAO_B", "Maob", "enzyme", "enzyme",
                    {"dorsal_striatum": 22.0, "liver": 30.0,
                     "prefrontal_cortex": 14.0}),
    "COMT": Target("COMT", "Comt", "enzyme", "enzyme",
                   {"liver": 50.0, "kidney": 30.0,
                    "prefrontal_cortex": 18.0}),
    "ACHE": Target("ACHE", "Ache", "enzyme", "enzyme",
                   {"dorsal_striatum": 40.0, "skeletal_muscle": 35.0,
                    "prefrontal_cortex": 20.0}),
    # --- cardiac ion channels ----------------------------------------------
    "Nav1.5": Target("Nav1.5", "Scn5a", "voltage-gated sodium channel",
                     "channel", {"heart": 30.0}),
    "Cav1.2": Target("Cav1.2", "Cacna1c", "voltage-gated calcium channel",
                     "channel", {"heart": 28.0, "vasculature": 20.0,
                                 "dorsal_striatum": 10.0}),
    # --- adenosine ----------------------------------------------------------
    "A2B": Target("A2B", "Adora2b", "adenosine GPCR", "Gs",
                  {"gut": 10.0, "vasculature": 8.0, "lung": 10.0}),
    "A3": Target("A3", "Adora3", "adenosine GPCR", "Gi",
                 {"lung": 8.0, "spleen": 10.0}),
}


# ---------------------------------------------------------------------------
# reference ligands for the extended panel
# ---------------------------------------------------------------------------

EXTRA_AFFINITY: dict[str, dict] = {
    # --- serotonergic tools -------------------------------------------------
    "sumatriptan": {
        "smiles": "CNS(=O)(=O)Cc1ccc2[nH]cc(CCN(C)C)c2c1",
        "pKi": {"5HT1B": 8.3, "5HT1D": 8.5, "5HT1A": 6.4},
    },
    "SB-224289": {
        "smiles": "CN1CCN(CC1)c1ccc2c(c1)C(=O)N(C2)C1CCN(CC1)C(=O)c1ccccc1",
        "pKi": {"5HT1B": 8.4, "5HT1D": 6.3},
    },
    "methysergide": {
        "smiles": "CNC(=O)C1CN(C)C2Cc3c[nH]c4cccc(c34)C2=C1",
        "pKi": {"5HT1B": 8.0, "5HT2A": 8.3, "5HT2C": 8.6, "5HT1A": 7.2,
                "5HT1D": 8.3, "5HT7": 8.0},
    },
    "ritanserin": {
        "smiles": "O=C1N(CCN2CCC(=C(c3ccc(F)cc3)c3ccc(F)cc3)CC2)c2ccccc2N1C",
        "pKi": {"5HT2A": 9.3, "5HT2C": 8.5, "H1": 7.9, "D2": 6.4},
    },
    "SB-242084": {
        "smiles": "CC(C)c1nc(no1)-c1ccc(cc1)N1CCN(CC1)C(=O)Nc1cccc(Cl)c1",
        "pKi": {"5HT2C": 9.0, "5HT2A": 6.8},
    },
    "mesulergine": {
        "smiles": "CCN(C)S(=O)(=O)NC1CN(C)C2Cc3c[nH]c4cccc(c34)C2C1",
        "pKi": {"5HT2C": 8.9, "5HT2A": 7.3, "D2": 7.0},
    },
    "mCPP": {
        "smiles": "Clc1cccc(c1)N1CCNCC1",
        "pKi": {"5HT2C": 7.5, "5HT2A": 6.3, "5HT3": 6.0, "5HT1B": 7.0,
                "5HT1A": 6.0},
    },
    "ondansetron": {
        "smiles": "Cc1nccn1CC1CCc2c(C1=O)c1ccccc1n2C",
        "pKi": {"5HT3": 8.6},
    },
    "granisetron": {
        "smiles": "Cn1c(nn1)-c1cccc2c1[nH]c(=O)n2C1CC2CCCC(C1)N2C",
        "pKi": {"5HT3": 9.5},
    },
    "tropisetron": {
        "smiles": "O=C(OC1CC2CCC(C1)N2C)c1c[nH]c2ccccc12",
        "pKi": {"5HT3": 9.0, "5HT6": 6.0},
    },
    "SB-271046": {
        "smiles": "COc1ccc(cc1)S(=O)(=O)Nc1cc(ccc1Cl)S(=O)(=O)c1cccnc1",
        "pKi": {"5HT6": 8.9},
    },
    "SB-269970": {
        "smiles": "CC1CCN(C1)CC1CCN(CC1)S(=O)(=O)c1cccc(O)c1",
        "pKi": {"5HT7": 8.9},
    },
    "amisulpride": {
        "smiles": "CCN1CCCC1CNC(=O)c1cc(S(=O)(=O)CC)c(N)cc1OC",
        "pKi": {"D2": 8.3, "D3": 8.3, "5HT7": 7.1},
    },
    # --- dopaminergic -------------------------------------------------------
    "L-745870": {
        "smiles": "Clc1cccc2c1cnn2CCN1CCN(CC1)Cc1ccccn1",
        "pKi": {"D4": 9.3, "D2": 6.0, "D3": 6.2},
    },
    # --- adrenergic ---------------------------------------------------------
    "yohimbine": {
        "smiles": "COC(=O)C1C(O)CCC2CN3CCc4c([nH]c5ccccc45)C3CC12",
        "pKi": {"A2A_adr": 8.6, "A1A": 6.2, "5HT1A": 7.0},
    },
    "clonidine": {
        "smiles": "Clc1cccc(Cl)c1NC1=NCCN1",
        "pKi": {"A2A_adr": 8.3, "A1A": 5.5},
    },
    "idazoxan": {
        "smiles": "C1OC2CCCCC2OC1C1=NCCN1",
        "pKi": {"A2A_adr": 8.2, "A1A": 6.0},
    },
    "mirtazapine": {
        "smiles": "CN1CCN2c3ncccc3Cc3ccccc3C2C1",
        "pKi": {"A2A_adr": 7.5, "H1": 9.3, "5HT2A": 8.1, "5HT2C": 8.1,
                "5HT3": 7.8},
    },
    "propranolol": {
        "smiles": "CC(C)NCC(O)COc1cccc2ccccc12",
        "pKi": {"B1": 8.8, "B2": 9.0, "5HT1A": 6.5},
    },
    "metoprolol": {
        "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
        "pKi": {"B1": 7.3, "B2": 5.9},
    },
    "atenolol_b": {
        "smiles": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
        "pKi": {"B1": 6.5, "B2": 5.3},
    },
    "isoprenaline": {
        "smiles": "CC(C)NCC(O)c1ccc(O)c(O)c1",
        "pKi": {"B1": 7.0, "B2": 7.5, "A1A": 4.5},
    },
    "salbutamol": {
        "smiles": "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
        "pKi": {"B2": 6.0, "B1": 5.0},
    },
    "phenylephrine": {
        "smiles": "CNCC(O)c1cccc(O)c1",
        "pKi": {"A1A": 5.6, "A1B": 5.6, "A2A_adr": 4.8},
    },
    # --- muscarinic ---------------------------------------------------------
    "atropine": {
        "smiles": "CN1C2CC(CC1C1OC21)OC(=O)C(CO)c1ccccc1",
        "pKi": {"M1": 9.2, "M2": 9.2, "M3": 9.3, "M4": 9.2, "M5": 9.0},
    },
    "AF-DX-116": {
        "smiles": "O=C1N(CC(=O)N2CCN(CC2)CC)c2ccccc2Nc2ncccc21",
        "pKi": {"M2": 7.0, "M1": 6.3, "M3": 5.9},
    },
    "darifenacin": {
        "smiles": "NC(=O)C(c1ccccc1)(c1ccccc1)C1CCN(CCc2ccc3OCCc3c2)C1",
        "pKi": {"M3": 8.9, "M1": 8.2, "M2": 7.4, "M5": 8.0},
    },
    "pirenzepine": {
        "smiles": "O=C1N(CC(=O)N2CCN(C)CC2)c2ccccc2Nc2ncccc21",
        "pKi": {"M1": 7.9, "M2": 6.3, "M3": 6.8, "M4": 7.1},
    },
    # --- histamine ----------------------------------------------------------
    "ranitidine": {
        "smiles": "CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1",
        "pKi": {"H2": 7.2, "H1": 4.5},
    },
    "cimetidine": {
        "smiles": "CN=C(NCCSCc1nc[nH]c1C)NC#N",
        "pKi": {"H2": 6.3, "H1": 4.3},
    },
    "thioperamide": {
        "smiles": "S=C(NC1CCCCC1)Nc1cc[nH]c1",
        "pKi": {"H3": 8.3, "H1": 5.0},
    },
    "pitolisant": {
        "smiles": "Clc1ccc(cc1)CCCOCCCN1CCCCC1",
        "pKi": {"H3": 8.0},
    },
    # --- opioid -------------------------------------------------------------
    "morphine": {
        "smiles": "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
        "pKi": {"MOR": 8.8, "KOR": 6.9, "DOR": 6.5},
    },
    "naloxone": {
        "smiles": "C=CCN1CCC23c4c5ccc(O)c4OC2C(=O)CCC3(O)C1C5",
        "pKi": {"MOR": 9.0, "KOR": 7.9, "DOR": 7.5},
    },
    "naltrexone": {
        "smiles": "OC12CCC(=O)C3Oc4c(O)ccc5c4C31CCN(CC1CC1)C2C5",
        "pKi": {"MOR": 9.3, "KOR": 8.5, "DOR": 7.8},
    },
    "fentanyl": {
        "smiles": "CCC(=O)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1",
        "pKi": {"MOR": 8.9, "KOR": 6.0, "DOR": 6.3},
    },
    "buprenorphine": {
        "smiles": "COC1(C(C)(C)C)CC2C3Oc4c(O)ccc5c4C26CCN(CC2CC2)C(C3)C5(CC1)O6",
        "pKi": {"MOR": 9.5, "KOR": 8.0, "DOR": 8.2},
    },
    "U-69593": {
        "smiles": "O=C(Cc1ccccc1)N(C)C1CCCCC1N1CCOCC1",
        "pKi": {"KOR": 8.9, "MOR": 6.0, "DOR": 5.5},
    },
    "nor-binaltorphimine": {
        "smiles": "OC12CCC3Oc4c(O)ccc5c4C11CCN(CC4CC4)C3C5(C1)Nc1c2[nH]c2ccccc12",
        "pKi": {"KOR": 9.6, "MOR": 8.0, "DOR": 7.3},
    },
    "naltrindole": {
        "smiles": "Oc1ccc2CC3N(CC4CC4)CCC45C3(O)Oc1c24Cc1c5[nH]c2ccccc12",
        "pKi": {"DOR": 9.7, "MOR": 7.5, "KOR": 7.4},
    },
    "SNC80": {
        "smiles": "C=CCN1CCN(Cc2ccccc2)CC1Cc1ccc(N)cc1",
        "pKi": {"DOR": 8.5, "MOR": 6.0},
    },
    # --- glutamatergic ------------------------------------------------------
    "ketamine": {
        "smiles": "CNC1(c2ccccc2Cl)CCCCC1=O",
        "pKi": {"NMDA": 6.8, "SIGMA1": 5.5, "DAT": 5.0, "NET": 5.3},
    },
    "dizocilpine": {
        "smiles": "CC12CCCC(N)C1c1ccccc1C2",
        "pKi": {"NMDA": 8.5},
    },
    "phencyclidine": {
        "smiles": "C1CCN(CC1)C1(c2ccccc2)CCCCC1",
        "pKi": {"NMDA": 7.7, "DAT": 6.0, "SIGMA1": 6.3},
    },
    "memantine": {
        "smiles": "CC12CC3CC(C)(C1)CC(N)(C3)C2",
        "pKi": {"NMDA": 6.0, "nAChR_a7": 5.5},
    },
    "dextromethorphan": {
        "smiles": "COc1ccc2CC3N(C)CCC4(CCCCC34)c2c1",
        "pKi": {"NMDA": 5.5, "SIGMA1": 6.5, "SERT": 6.0},
    },
    "MPEP": {
        "smiles": "Cc1cccc(c1)C#Cc1ccccn1",
        "pKi": {"mGluR5": 7.7},
    },
    "MTEP": {
        "smiles": "Cc1ncc(s1)C#Cc1cccnc1",
        "pKi": {"mGluR5": 8.2},
    },
    "fenobam": {
        "smiles": "O=C(Nc1cccc(Cl)c1)NC1=NC(=O)N(C)C1",
        "pKi": {"mGluR5": 7.5},
    },
    # --- GABAergic ----------------------------------------------------------
    "diazepam": {
        "smiles": "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1",
        "pKi": {"GABAA_BZ": 8.4},
    },
    "flumazenil": {
        "smiles": "CCOC(=O)c1nnc2n1-c1ccc(F)cc1C(=O)N2C",
        "pKi": {"GABAA_BZ": 9.0},
    },
    "zolpidem": {
        "smiles": "Cc1ccc(cc1)-c1nc2ccc(C)cn2c1CC(=O)N(C)C",
        "pKi": {"GABAA_BZ": 8.3},
    },
    "midazolam": {
        "smiles": "Cc1ncc2n1-c1ccc(Cl)cc1C(=NC2)c1ccccc1F",
        "pKi": {"GABAA_BZ": 8.6},
    },
    "clonazepam": {
        "smiles": "O=C1CN=C(c2ccccc2Cl)c2cc([N+](=O)[O-])ccc2N1",
        "pKi": {"GABAA_BZ": 9.2},
    },
    # --- nicotinic ----------------------------------------------------------
    "nicotine": {
        "smiles": "CN1CCCC1c1cccnc1",
        "pKi": {"nAChR_a4b2": 8.0, "nAChR_a7": 5.3},
    },
    "varenicline": {
        "smiles": "C1NCC2c3cc4nccnc4cc3C1C2",
        "pKi": {"nAChR_a4b2": 8.7, "nAChR_a7": 6.5, "5HT3": 6.5},
    },
    "cytisine": {
        "smiles": "O=c1cccc2n1CC1CNCC2C1",
        "pKi": {"nAChR_a4b2": 9.0, "nAChR_a7": 5.5},
    },
    "methyllycaconitine": {
        "smiles": "CCN1CC2(COC)CCC(OC)C34C2C(OC(=O)c2ccccc2NC(=O)CC(C)C)C(O)(C13)C1(O)CC(OC)C(C4)C1O",
        "pKi": {"nAChR_a7": 8.3, "nAChR_a4b2": 5.5},
    },
    "PNU-282987": {
        "smiles": "Clc1ccc(cc1)C(=O)NC1CN2CCC1CC2",
        "pKi": {"nAChR_a7": 7.8},
    },
    # --- cannabinoid --------------------------------------------------------
    "rimonabant": {
        "smiles": "Clc1ccc(cc1)-c1nn(-c1ccc(Cl)cc1Cl)c(C)c1C(=O)NN1CCCCC1",
        "pKi": {"CB1": 9.2},
    },
    "WIN-55212-2": {
        "smiles": "COc1cccc2c1c(C(=O)c1ccc3ccccc3c1)c(n2CCN1CCOCC1)C",
        "pKi": {"CB1": 8.4},
    },
    "CP-55940": {
        "smiles": "CCCCCCC(C)(C)c1cc(O)c(C2CCC(O)CC2CCCO)c(O)c1",
        "pKi": {"CB1": 9.0},
    },
    "AM251": {
        "smiles": "Ic1ccc(cc1)-c1nn(-c1ccc(Cl)cc1Cl)c(C)c1C(=O)NN1CCCCC1",
        "pKi": {"CB1": 9.0},
    },
    # --- orexin -------------------------------------------------------------
    "suvorexant": {
        "smiles": "Cc1nnc(n1)-c1ccc(cc1)N1CCN(CC1C)C(=O)c1cc2ccccc2[nH]1",
        "pKi": {"OX1": 8.7, "OX2": 9.1},
    },
    "almorexant": {
        "smiles": "COc1ccc(cc1)C(CNC(C)C)N1CCc2cc(ccc2C1C)C(F)(F)F",
        "pKi": {"OX1": 8.5, "OX2": 8.7},
    },
    "SB-334867": {
        "smiles": "Cc1nc2ccccc2n1C(=O)Nc1ccc(cc1)-c1ccccn1",
        "pKi": {"OX1": 7.4, "OX2": 5.9},
    },
    # --- sigma --------------------------------------------------------------
    "BD-1047": {
        "smiles": "CN(C)CCN(C)CCc1cc(Cl)cc(Cl)c1",
        "pKi": {"SIGMA1": 8.0},
    },
    "PRE-084": {
        "smiles": "O=C(OCCN1CCOCC1)C1(c2ccccc2)CCCCC1",
        "pKi": {"SIGMA1": 7.3},
    },
    "fluvoxamine": {
        "smiles": "COCCCCC(=NOCCN)c1ccc(cc1)C(F)(F)F",
        "pKi": {"SIGMA1": 7.6, "SERT": 8.8, "NET": 5.5},
    },
    # --- enzymes ------------------------------------------------------------
    "clorgyline": {
        "smiles": "C#CCN(C)CCCOc1ccc(Cl)cc1Cl",
        "pKi": {"MAO_A": 9.0, "MAO_B": 6.0},
    },
    "moclobemide": {
        "smiles": "Clc1ccc(cc1)C(=O)NCCN1CCOCC1",
        "pKi": {"MAO_A": 6.0, "MAO_B": 4.5},
    },
    "harmine": {
        "smiles": "COc1ccc2[nH]c3c(C)nccc3c2c1",
        "pKi": {"MAO_A": 8.0, "MAO_B": 5.0},
    },
    "selegiline": {
        "smiles": "C#CCN(C)C(C)Cc1ccccc1",
        "pKi": {"MAO_B": 8.3, "MAO_A": 6.0},
    },
    "rasagiline": {
        "smiles": "C#CCNC1CCc2ccccc21",
        "pKi": {"MAO_B": 8.5, "MAO_A": 6.3},
    },
    "pargyline": {
        "smiles": "C#CCN(C)Cc1ccccc1",
        "pKi": {"MAO_B": 7.0, "MAO_A": 6.0},
    },
    "safinamide": {
        "smiles": "CC(NC(N)=O)Cc1ccc(OCc2cccc(F)c2)cc1",
        "pKi": {"MAO_B": 7.6, "MAO_A": 5.0},
    },
    "tolcapone": {
        "smiles": "Cc1ccc(cc1)C(=O)c1cc(c(O)c(O)c1)[N+](=O)[O-]",
        "pKi": {"COMT": 8.6},
    },
    "entacapone": {
        "smiles": "CCN(CC)C(=O)C(=Cc1cc(c(O)c(O)c1)[N+](=O)[O-])C#N",
        "pKi": {"COMT": 8.0},
    },
    "nitecapone": {
        "smiles": "CC(=O)C(=Cc1cc(c(O)c(O)c1)[N+](=O)[O-])C(C)=O",
        "pKi": {"COMT": 7.5},
    },
    "donepezil": {
        "smiles": "COc1cc2CC(CC3CCN(Cc4ccccc4)CC3)C(=O)c2cc1OC",
        "pKi": {"ACHE": 8.6, "SIGMA1": 7.2},
    },
    "physostigmine": {
        "smiles": "CN1C2CC(OC(=O)Nc3ccccc3)c3cc(ccc3N2C)C1",
        "pKi": {"ACHE": 8.0},
    },
    "rivastigmine": {
        "smiles": "CCN(C)C(=O)Oc1cccc(c1)C(C)N(C)C",
        "pKi": {"ACHE": 7.0},
    },
    "tacrine": {
        "smiles": "Nc1c2CCCCc2nc2ccccc12",
        "pKi": {"ACHE": 7.3, "M1": 5.0},
    },
    # --- cardiac channels ---------------------------------------------------
    "lidocaine": {
        "smiles": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
        "pKi": {"Nav1.5": 4.8},
    },
    "flecainide": {
        "smiles": "OCC1CCCN1CNC(=O)c1cc(OCC(F)(F)F)ccc1OCC(F)(F)F",
        "pKi": {"Nav1.5": 6.0, "hERG": 6.0},
    },
    "quinidine": {
        "smiles": "C=CC1CN2CCC1CC2C(O)c1ccnc2ccc(OC)cc12",
        "pKi": {"Nav1.5": 5.3, "hERG": 6.5, "A1A": 6.5},
    },
    "bupivacaine": {
        "smiles": "CCCCN1CCCCC1C(=O)Nc1c(C)cccc1C",
        "pKi": {"Nav1.5": 5.5},
    },
    "verapamil": {
        "smiles": "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC",
        "pKi": {"Cav1.2": 7.0, "hERG": 6.5},
    },
    "nifedipine": {
        "smiles": "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]",
        "pKi": {"Cav1.2": 8.5},
    },
    "diltiazem": {
        "smiles": "COc1ccc(cc1)C1Sc2ccccc2N(CCN(C)C)C(=O)C1OC(C)=O",
        "pKi": {"Cav1.2": 6.8, "hERG": 5.3},
    },
    "amlodipine": {
        "smiles": "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl",
        "pKi": {"Cav1.2": 8.0},
    },
    # --- adenosine, extended -----------------------------------------------
    "MRS-1754": {
        "smiles": "CCCn1c(=O)c2[nH]c(nc2n(CCC)c1=O)-c1ccc(OCC(=O)Nc2ccccc2)cc1",
        "pKi": {"A2B": 8.7, "A1R": 6.0, "A2A": 6.3},
    },
    "MRS-1220": {
        "smiles": "O=C(Nc1nc2ccccc2n2nc(-c3ccccc3)nc12)c1ccccc1",
        "pKi": {"A3": 9.4, "A1R": 7.0, "A2A": 7.4},
    },
    "IB-MECA": {
        "smiles": "CNC(=O)C1OC(n2cnc3c(NCc4ccc(I)cc4)ncnc32)C(O)C1O",
        "pKi": {"A3": 8.5, "A1R": 7.0, "A2A": 6.5},
    },
}


# ---------------------------------------------------------------------------
# functional efficacy for the extended panel
# ---------------------------------------------------------------------------

EXTRA_EFFICACY: dict[tuple[str, str], float] = {
    # serotonergic
    ("sumatriptan", "5HT1B"): 8.0, ("sumatriptan", "5HT1D"): 8.0,
    ("sumatriptan", "5HT1A"): 4.0,
    ("SB-224289", "5HT1B"): -0.2, ("SB-224289", "5HT1D"): 0.0,
    ("methysergide", "5HT2A"): -0.1, ("methysergide", "5HT2C"): -0.1,
    ("methysergide", "5HT1B"): 0.5, ("methysergide", "5HT1A"): 1.0,
    ("methysergide", "5HT1D"): 0.5, ("methysergide", "5HT7"): 0.0,
    ("ritanserin", "5HT2A"): -0.2, ("ritanserin", "5HT2C"): -0.3,
    ("ritanserin", "H1"): -0.1, ("ritanserin", "D2"): 0.0,
    ("SB-242084", "5HT2C"): -0.3, ("SB-242084", "5HT2A"): 0.0,
    ("mesulergine", "5HT2C"): -0.3, ("mesulergine", "5HT2A"): -0.1,
    ("mesulergine", "D2"): 3.0,
    ("mCPP", "5HT2C"): 6.0, ("mCPP", "5HT2A"): 1.5, ("mCPP", "5HT1B"): 4.0,
    ("mCPP", "5HT3"): -1.0, ("mCPP", "5HT1A"): 1.0,
    ("ondansetron", "5HT3"): -1.0,
    ("granisetron", "5HT3"): -1.0,
    ("tropisetron", "5HT3"): -1.0, ("tropisetron", "5HT6"): 0.0,
    ("SB-271046", "5HT6"): -0.1,
    ("SB-269970", "5HT7"): -0.2,
    ("amisulpride", "D2"): -0.1, ("amisulpride", "D3"): 0.0,
    ("amisulpride", "5HT7"): -0.1,
    ("serotonin", "5HT1B"): 10.0, ("serotonin", "5HT1D"): 10.0,
    ("serotonin", "5HT2C"): 10.0, ("serotonin", "5HT3"): 0.0,
    ("serotonin", "5HT6"): 10.0, ("serotonin", "5HT7"): 10.0,
    # dopaminergic
    ("L-745870", "D4"): -0.2, ("L-745870", "D2"): 0.0, ("L-745870", "D3"): 0.0,
    ("clozapine", "D4"): -0.1, ("clozapine", "5HT2C"): -0.3,
    ("clozapine", "5HT6"): -0.1, ("clozapine", "5HT7"): -0.2,
    ("clozapine", "M2"): 0.0, ("clozapine", "M3"): 0.0, ("clozapine", "M4"): 0.3,
    ("clozapine", "H2"): 0.0,
    ("haloperidol", "D4"): -0.2, ("haloperidol", "SIGMA1"): 0.0,
    ("olanzapine", "D4"): -0.1, ("olanzapine", "M4"): 0.0,
    ("dopamine", "D4"): 10.0, ("dopamine", "D5"): 10.0,
    ("SCH-23390", "D5"): -0.2, ("SKF-81297", "D5"): 8.0,
    ("risperidone", "5HT7"): -0.1,
    ("amitriptyline", "5HT6"): 0.0,
    # adrenergic
    ("yohimbine", "A2A_adr"): -0.2, ("yohimbine", "A1A"): 0.0,
    ("yohimbine", "5HT1A"): 0.5,
    ("clonidine", "A2A_adr"): 7.0, ("clonidine", "A1A"): 0.5,
    ("idazoxan", "A2A_adr"): -0.2, ("idazoxan", "A1A"): 0.0,
    ("mirtazapine", "A2A_adr"): -0.2, ("mirtazapine", "H1"): -0.3,
    ("mirtazapine", "5HT2A"): -0.2, ("mirtazapine", "5HT2C"): -0.2,
    ("mirtazapine", "5HT3"): -1.0,
    ("propranolol", "B1"): -0.2, ("propranolol", "B2"): -0.2,
    ("propranolol", "5HT1A"): 0.0,
    ("metoprolol", "B1"): -0.1, ("metoprolol", "B2"): 0.0,
    ("atenolol_b", "B1"): -0.1, ("atenolol_b", "B2"): 0.0,
    ("isoprenaline", "B1"): 10.0, ("isoprenaline", "B2"): 10.0,
    ("isoprenaline", "A1A"): 0.5,
    ("salbutamol", "B2"): 6.0, ("salbutamol", "B1"): 1.0,
    ("phenylephrine", "A1A"): 9.0, ("phenylephrine", "A1B"): 9.0,
    ("phenylephrine", "A2A_adr"): 1.0,
    ("norepinephrine", "A1B"): 10.0, ("norepinephrine", "A2A_adr"): 10.0,
    ("norepinephrine", "B1"): 10.0, ("norepinephrine", "B2"): 8.0,
    ("prazosin", "A1B"): -0.2,
    ("chlorpromazine", "A1B"): 0.0,
    # muscarinic
    ("atropine", "M1"): -0.2, ("atropine", "M2"): -0.2, ("atropine", "M3"): -0.2,
    ("atropine", "M4"): -0.2, ("atropine", "M5"): -0.2,
    ("scopolamine", "M2"): -0.2, ("scopolamine", "M3"): -0.2,
    ("scopolamine", "M4"): -0.2, ("scopolamine", "M5"): -0.2,
    ("AF-DX-116", "M2"): -0.1, ("AF-DX-116", "M1"): 0.0, ("AF-DX-116", "M3"): 0.0,
    ("darifenacin", "M3"): -0.2, ("darifenacin", "M1"): 0.0,
    ("darifenacin", "M2"): 0.0, ("darifenacin", "M5"): 0.0,
    ("pirenzepine", "M1"): -0.2, ("pirenzepine", "M2"): 0.0,
    ("pirenzepine", "M3"): 0.0, ("pirenzepine", "M4"): 0.0,
    ("acetylcholine", "M2"): 12.0, ("acetylcholine", "M3"): 12.0,
    ("acetylcholine", "M4"): 12.0, ("acetylcholine", "M5"): 12.0,
    # histamine
    ("ranitidine", "H2"): -0.1, ("ranitidine", "H1"): 0.0,
    ("cimetidine", "H2"): -0.1, ("cimetidine", "H1"): 0.0,
    ("thioperamide", "H3"): -0.3, ("thioperamide", "H1"): 0.0,
    ("pitolisant", "H3"): -0.4,
    ("histamine", "H1"): 12.0, ("histamine", "H2"): 12.0,
    ("histamine", "H3"): 12.0,
    ("clobenpropit", "H3"): -0.2, ("clobenpropit", "H2"): 0.0,
    ("epinephrine", "A1A"): 10.0, ("epinephrine", "A1B"): 10.0,
    ("epinephrine", "A2A_adr"): 10.0, ("epinephrine", "B1"): 10.0,
    ("epinephrine", "B2"): 10.0,
    ("acetylcholine", "nAChR_a4b2"): 10.0, ("acetylcholine", "nAChR_a7"): 10.0,
    ("norepinephrine", "NET"): 0.0,
    ("amitriptyline", "SERT"): 0.0, ("amitriptyline", "NET"): 0.0,
    ("amitriptyline", "H1"): -0.2, ("amitriptyline", "M1"): 0.0,
    ("amitriptyline", "5HT2A"): -0.1, ("amitriptyline", "5HT2C"): -0.1,
    ("amitriptyline", "A1A"): 0.0, ("amitriptyline", "A1B"): 0.0,
    ("mianserin", "5HT2A"): -0.2, ("mianserin", "5HT2C"): -0.2,
    ("mianserin", "H1"): -0.3, ("mianserin", "A2A_adr"): -0.2,
    ("mianserin", "5HT6"): 0.0, ("mianserin", "5HT3"): -1.0,
    ("mianserin", "5HT7"): 0.0,
    ("sertraline", "SERT"): 0.0, ("sertraline", "DAT"): 0.0,
    ("sertraline", "NET"): 0.0, ("sertraline", "SIGMA1"): 0.0,
    # opioid
    ("morphine", "MOR"): 8.0, ("morphine", "KOR"): 2.0, ("morphine", "DOR"): 2.0,
    ("fentanyl", "MOR"): 12.0, ("fentanyl", "KOR"): 1.0, ("fentanyl", "DOR"): 1.0,
    ("naloxone", "MOR"): -0.1, ("naloxone", "KOR"): -0.1,
    ("naloxone", "DOR"): -0.1,
    ("naltrexone", "MOR"): -0.2, ("naltrexone", "KOR"): -0.1,
    ("naltrexone", "DOR"): -0.1,
    ("buprenorphine", "MOR"): 0.8, ("buprenorphine", "KOR"): -0.2,
    ("buprenorphine", "DOR"): 0.0,
    ("U-69593", "KOR"): 9.0, ("U-69593", "MOR"): 0.0, ("U-69593", "DOR"): 0.0,
    ("nor-binaltorphimine", "KOR"): -0.2,
    ("nor-binaltorphimine", "MOR"): 0.0, ("nor-binaltorphimine", "DOR"): 0.0,
    ("naltrindole", "DOR"): -0.2, ("naltrindole", "MOR"): 0.0,
    ("naltrindole", "KOR"): 0.0,
    ("SNC80", "DOR"): 8.0, ("SNC80", "MOR"): 0.5,
    # glutamatergic and GABAergic: channel blockers and allosteric modulators
    ("ketamine", "NMDA"): -1.0, ("ketamine", "SIGMA1"): 0.0,
    ("dizocilpine", "NMDA"): -1.0,
    ("phencyclidine", "NMDA"): -1.0, ("phencyclidine", "SIGMA1"): 0.0,
    ("memantine", "NMDA"): -1.0, ("memantine", "nAChR_a7"): -1.0,
    ("dextromethorphan", "NMDA"): -1.0, ("dextromethorphan", "SIGMA1"): 0.0,
    ("MPEP", "mGluR5"): -0.2, ("MTEP", "mGluR5"): -0.2,
    ("fenobam", "mGluR5"): -0.2,
    ("diazepam", "GABAA_BZ"): 2.0, ("flumazenil", "GABAA_BZ"): 0.0,
    ("zolpidem", "GABAA_BZ"): 1.8, ("midazolam", "GABAA_BZ"): 2.2,
    ("clonazepam", "GABAA_BZ"): 2.5,
    # nicotinic
    ("nicotine", "nAChR_a4b2"): 8.0, ("nicotine", "nAChR_a7"): 3.0,
    ("varenicline", "nAChR_a4b2"): 4.0, ("varenicline", "nAChR_a7"): 6.0,
    ("varenicline", "5HT3"): -1.0,
    ("cytisine", "nAChR_a4b2"): 3.0, ("cytisine", "nAChR_a7"): 2.0,
    ("methyllycaconitine", "nAChR_a7"): -1.0,
    ("methyllycaconitine", "nAChR_a4b2"): -1.0,
    ("PNU-282987", "nAChR_a7"): 8.0,
    # cannabinoid
    ("rimonabant", "CB1"): -0.3, ("AM251", "CB1"): -0.3,
    ("WIN-55212-2", "CB1"): 9.0, ("CP-55940", "CB1"): 10.0,
    # orexin
    ("suvorexant", "OX1"): -0.1, ("suvorexant", "OX2"): -0.1,
    ("almorexant", "OX1"): -0.1, ("almorexant", "OX2"): -0.1,
    ("SB-334867", "OX1"): -0.1, ("SB-334867", "OX2"): 0.0,
    # sigma and enzymes: tau has no meaning for an enzyme, recorded as 0
    ("BD-1047", "SIGMA1"): 0.0, ("PRE-084", "SIGMA1"): 0.0,
    ("fluvoxamine", "SIGMA1"): 0.0, ("fluvoxamine", "SERT"): 0.0,
    ("fluvoxamine", "NET"): 0.0,
    ("clorgyline", "MAO_A"): 0.0, ("clorgyline", "MAO_B"): 0.0,
    ("moclobemide", "MAO_A"): 0.0, ("moclobemide", "MAO_B"): 0.0,
    ("harmine", "MAO_A"): 0.0, ("harmine", "MAO_B"): 0.0,
    ("selegiline", "MAO_B"): 0.0, ("selegiline", "MAO_A"): 0.0,
    ("rasagiline", "MAO_B"): 0.0, ("rasagiline", "MAO_A"): 0.0,
    ("pargyline", "MAO_B"): 0.0, ("pargyline", "MAO_A"): 0.0,
    ("safinamide", "MAO_B"): 0.0, ("safinamide", "MAO_A"): 0.0,
    ("tolcapone", "COMT"): 0.0, ("entacapone", "COMT"): 0.0,
    ("nitecapone", "COMT"): 0.0,
    ("donepezil", "ACHE"): 0.0, ("donepezil", "SIGMA1"): 0.0,
    ("physostigmine", "ACHE"): 0.0, ("rivastigmine", "ACHE"): 0.0,
    ("tacrine", "ACHE"): 0.0, ("tacrine", "M1"): 0.0,
    # cardiac channels
    ("lidocaine", "Nav1.5"): -1.0, ("flecainide", "Nav1.5"): -1.0,
    ("flecainide", "hERG"): -1.0, ("quinidine", "Nav1.5"): -1.0,
    ("quinidine", "hERG"): -1.0, ("quinidine", "A1A"): 0.0,
    ("bupivacaine", "Nav1.5"): -1.0,
    ("verapamil", "Cav1.2"): -1.0, ("verapamil", "hERG"): -1.0,
    ("nifedipine", "Cav1.2"): -1.0, ("diltiazem", "Cav1.2"): -1.0,
    ("diltiazem", "hERG"): -1.0, ("amlodipine", "Cav1.2"): -1.0,
    # adenosine, extended
    ("MRS-1754", "A2B"): -0.1, ("MRS-1754", "A1R"): 0.0,
    ("MRS-1754", "A2A"): 0.0,
    ("MRS-1220", "A3"): -0.1, ("MRS-1220", "A1R"): 0.0,
    ("MRS-1220", "A2A"): 0.0,
    ("IB-MECA", "A3"): 9.0, ("IB-MECA", "A1R"): 4.0, ("IB-MECA", "A2A"): 3.0,
    ("adenosine", "A2B"): 10.0, ("adenosine", "A3"): 10.0,
    ("NECA", "A2B"): 10.0, ("NECA", "A3"): 10.0,
}

# ---------------------------------------------------------------------------
# additional targets for ligands that are already in the primary table
# ---------------------------------------------------------------------------

#: Cross-panel coverage.  Merging these raises every declared target above the
#: three-ligand minimum needed to fit a model, so the panel has no target that
#: is declared but silently unusable.
PANEL_ADDITIONS: dict[str, dict] = {
    "clozapine": {"5HT6": 8.0, "5HT7": 8.0, "5HT2C": 8.1, "D4": 8.1,
                  "M2": 7.3, "M3": 6.8, "M4": 7.9, "M5": 7.1, "H2": 6.0,
                  "A1B": 7.8, "A2A_adr": 7.0, "5HT1B": 6.3},
    "olanzapine": {"5HT6": 7.3, "5HT2C": 7.8, "D4": 7.5, "M2": 7.3,
                   "M3": 7.5, "M4": 7.6, "M5": 7.3, "A1B": 7.2, "5HT7": 6.8},
    "risperidone": {"5HT7": 8.4, "5HT2C": 7.5, "A2A_adr": 7.5, "A1B": 8.0,
                    "D4": 7.5, "5HT1B": 7.4, "5HT1D": 7.6},
    "haloperidol": {"D4": 8.5, "SIGMA1": 8.0, "A1B": 7.9},
    "chlorpromazine": {"A1B": 8.2, "5HT2C": 7.5, "H2": 5.5, "M2": 6.3,
                       "M3": 6.5, "M4": 6.8, "M5": 6.0},
    "quetiapine": {"5HT7": 7.0, "A2A_adr": 7.0, "H2": 5.5, "M4": 5.0},
    "aripiprazole": {"5HT7": 8.0, "5HT2C": 7.0, "D4": 7.6, "5HT1D": 7.9},
    "ziprasidone": {"5HT7": 8.7, "5HT1D": 8.0, "5HT2C": 8.0, "D4": 7.5},
    "imipramine": {"5HT2C": 6.3, "M2": 6.0, "A1B": 7.5, "SIGMA1": 6.0},
    "desipramine": {"A1B": 7.0, "SIGMA1": 5.5, "5HT2C": 5.5},
    "diphenhydramine": {"H2": 4.5, "M2": 6.0, "M3": 6.2, "M4": 6.3, "M5": 6.0},
    "scopolamine": {"M2": 9.2, "M3": 9.3, "M4": 9.3, "M5": 9.0},
    "dopamine": {"D4": 6.5, "D5": 5.6},
    "SCH-23390": {"D5": 9.2},
    "SKF-81297": {"D5": 7.9},
    "prazosin": {"A1B": 9.4, "A2A_adr": 6.0},
    "histamine": {"H2": 4.5, "H3": 7.8},
    "adenosine": {"A2B": 5.0, "A3": 6.5},
    "NECA": {"A2B": 6.5, "A3": 7.0},
    "caffeine": {"A2B": 4.4, "A3": 4.0},
    "theophylline": {"A2B": 4.7, "A3": 3.9},
    "istradefylline": {"A2B": 5.5, "A3": 5.0},
    "cocaine": {"SIGMA1": 5.5},
    "fluoxetine": {"5HT2C": 6.5, "SIGMA1": 6.5},
    "serotonin": {"5HT1B": 8.0, "5HT1D": 8.0, "5HT2C": 7.5, "5HT3": 6.3,
                  "5HT6": 7.0, "5HT7": 8.5},
    "norepinephrine": {"A1B": 6.0, "A2A_adr": 6.5, "B1": 5.8, "B2": 5.3},
    "acetylcholine": {"M2": 5.0, "M3": 4.8, "M4": 5.1, "M5": 4.9,
                      "nAChR_a4b2": 6.0, "nAChR_a7": 5.0},
}

#: ligands introduced only to raise coverage on the extended panel
COVERAGE_LIGANDS: dict[str, dict] = {
    "amitriptyline": {
        "smiles": "CN(C)CCC=C1c2ccccc2CCc2ccccc21",
        "pKi": {"SERT": 8.0, "NET": 7.8, "H1": 9.0, "M1": 7.0, "5HT2A": 7.5,
                "5HT6": 7.5, "5HT2C": 7.0, "A1A": 7.5, "A1B": 7.3},
    },
    "mianserin": {
        "smiles": "CN1CCN2c3ccccc3Cc3ccccc3C2C1",
        "pKi": {"5HT2A": 8.6, "5HT2C": 8.1, "H1": 8.9, "A2A_adr": 7.5,
                "5HT6": 7.4, "5HT3": 7.0, "5HT7": 7.5},
    },
    "histamine": {
        "smiles": "NCCc1c[nH]cn1",
        "pKi": {"H1": 5.3, "H2": 4.5, "H3": 7.8},
    },
    "clobenpropit": {
        "smiles": "Clc1ccc(CNC(=S)NCCc2c[nH]cn2)cc1",
        "pKi": {"H3": 9.0, "H2": 5.0},
    },
    "acetylcholine": {
        "smiles": "CC(=O)OCC[N+](C)(C)C",
        "pKi": {"M1": 5.0, "M2": 5.0, "M3": 4.8, "M4": 5.1, "M5": 4.9,
                "nAChR_a4b2": 6.0, "nAChR_a7": 5.0},
    },
    "norepinephrine": {
        "smiles": "NCC(O)c1ccc(O)c(O)c1",
        "pKi": {"A1A": 6.0, "A1B": 6.0, "A2A_adr": 6.5, "B1": 5.8, "B2": 5.3,
                "NET": 6.5},
    },
    "epinephrine": {
        "smiles": "CNCC(O)c1ccc(O)c(O)c1",
        "pKi": {"A1A": 6.0, "A1B": 6.1, "A2A_adr": 6.8, "B1": 6.3, "B2": 6.5},
    },
    "sertraline": {
        "smiles": "CNC1CCc2ccccc2C1c1ccc(Cl)c(Cl)c1",
        "pKi": {"SERT": 9.5, "DAT": 6.5, "NET": 6.5, "SIGMA1": 7.5},
    },
}

#: anatomical sites introduced by the extended panel, and the PBPK tissue each
#: one is perfused from
EXTRA_SITE_TO_TISSUE = {
    "choroid_plexus": "brain", "locus_coeruleus": "brain",
    "cerebellum": "brain", "amygdala": "brain", "spinal_cord": "brain",
    "retina": "brain",
    "lung": "plasma", "stomach": "gut", "salivary_gland": "plasma",
    "skeletal_muscle": "muscle", "spleen": "plasma",
}


# ---------------------------------------------------------------------------
# regional receptor densities
# ---------------------------------------------------------------------------

#: Additional (target -> site -> nM of binding sites) entries.  Nominal
#: order-of-magnitude figures in the same sense as everything else in this
#: module.  Their purpose is structural: a cell population's drug sensitivity
#: has to come from the receptors that population actually expresses at its own
#: anatomical site, so the density map is what makes two populations in the
#: same region respond differently to the same compound.
REGIONAL_DENSITIES: dict[str, dict[str, float]] = {
    "D1": {"somatosensory_cortex": 4.0, "cingulate_cortex": 6.0,
           "insular_cortex": 5.0, "entopeduncular_nucleus": 3.0,
           "globus_pallidus": 3.0, "ventral_pallidum": 5.0, "amygdala": 4.0,
           "hippocampus": 3.0, "thalamus": 2.0, "spinal_cord": 1.0},
    "D2": {"globus_pallidus": 6.0, "entopeduncular_nucleus": 4.0,
           "ventral_pallidum": 6.0, "amygdala": 4.0, "hippocampus": 2.0,
           "thalamus": 2.0, "somatosensory_cortex": 2.0,
           "cingulate_cortex": 3.0, "brainstem": 2.0, "spinal_cord": 1.0,
           "locus_coeruleus": 2.0},
    "D3": {"ventral_pallidum": 4.0, "amygdala": 2.0, "hippocampus": 1.0,
           "lateral_habenula": 2.0},
    "D4": {"hippocampus": 4.0, "cingulate_cortex": 5.0, "thalamus": 3.0},
    "D5": {"dorsal_striatum": 3.0, "nucleus_accumbens": 3.0, "thalamus": 3.0},
    "5HT1A": {"amygdala": 12.0, "septum": 14.0, "cingulate_cortex": 12.0,
              "somatosensory_cortex": 8.0, "hypothalamus": 8.0,
              "brainstem": 6.0, "spinal_cord": 6.0, "insular_cortex": 10.0,
              "lateral_habenula": 6.0},
    "5HT1B": {"globus_pallidus": 14.0, "entopeduncular_nucleus": 10.0,
              "ventral_pallidum": 8.0, "spinal_cord": 6.0,
              "nucleus_accumbens": 8.0},
    "5HT1D": {"globus_pallidus": 4.0, "substantia_nigra": 4.0},
    "5HT2A": {"cingulate_cortex": 16.0, "somatosensory_cortex": 14.0,
              "insular_cortex": 12.0, "amygdala": 8.0, "hippocampus": 6.0,
              "brainstem": 6.0, "spinal_cord": 6.0, "thalamus": 6.0,
              "nucleus_accumbens": 6.0, "globus_pallidus": 4.0},
    "5HT2C": {"amygdala": 8.0, "septum": 8.0, "lateral_habenula": 10.0,
              "ventral_pallidum": 6.0, "dorsal_striatum": 4.0,
              "cingulate_cortex": 8.0, "vta": 6.0},
    "5HT3": {"amygdala": 6.0, "nucleus_accumbens": 6.0, "spinal_cord": 8.0,
             "vta": 5.0},
    "5HT6": {"cingulate_cortex": 8.0, "amygdala": 5.0,
             "somatosensory_cortex": 6.0},
    "5HT7": {"amygdala": 8.0, "raphe": 8.0, "septum": 8.0,
             "lateral_habenula": 6.0, "cingulate_cortex": 6.0,
             "spinal_cord": 4.0},
    "A1A": {"amygdala": 6.0, "hypothalamus": 8.0, "brainstem": 8.0,
            "spinal_cord": 6.0, "cingulate_cortex": 6.0,
            "somatosensory_cortex": 6.0, "thalamus": 8.0,
            "locus_coeruleus": 6.0},
    "A1B": {"cingulate_cortex": 6.0, "hippocampus": 6.0, "thalamus": 6.0,
            "amygdala": 5.0, "somatosensory_cortex": 6.0},
    "A2A_adr": {"amygdala": 10.0, "septum": 8.0, "bnst": 10.0,
                "spinal_cord": 8.0, "cingulate_cortex": 10.0,
                "somatosensory_cortex": 10.0, "hypothalamus": 12.0,
                "nucleus_accumbens": 6.0, "insular_cortex": 8.0},
    "B1": {"cingulate_cortex": 4.0, "hippocampus": 6.0, "cerebellum": 8.0,
           "thalamus": 4.0, "somatosensory_cortex": 4.0},
    "B2": {"cerebellum": 10.0, "hippocampus": 4.0, "cingulate_cortex": 3.0},
    "M1": {"cingulate_cortex": 20.0, "somatosensory_cortex": 18.0,
           "insular_cortex": 16.0, "amygdala": 14.0, "septum": 12.0,
           "nucleus_accumbens": 18.0},
    "M2": {"thalamus": 10.0, "hippocampus": 10.0, "septum": 14.0,
           "cerebellum": 4.0, "spinal_cord": 8.0, "cingulate_cortex": 8.0,
           "somatosensory_cortex": 8.0, "nucleus_accumbens": 5.0},
    "M3": {"brainstem": 6.0, "hypothalamus": 6.0, "cingulate_cortex": 4.0},
    "M4": {"cingulate_cortex": 6.0, "hippocampus": 6.0,
           "somatosensory_cortex": 5.0},
    "M5": {"dorsal_striatum": 2.0, "nucleus_accumbens": 2.0},
    "H1": {"cingulate_cortex": 10.0, "somatosensory_cortex": 8.0,
           "amygdala": 8.0, "thalamus": 10.0, "cerebellum": 6.0,
           "hippocampus": 8.0, "insular_cortex": 8.0, "brainstem": 6.0},
    "H2": {"cingulate_cortex": 5.0, "dorsal_striatum": 6.0,
           "hippocampus": 4.0, "nucleus_accumbens": 5.0},
    "H3": {"nucleus_accumbens": 14.0, "cingulate_cortex": 10.0,
           "amygdala": 8.0, "substantia_nigra": 8.0,
           "somatosensory_cortex": 8.0},
    "A2A": {"ventral_pallidum": 10.0, "entopeduncular_nucleus": 6.0,
            "globus_pallidus": 8.0, "lateral_habenula": 4.0},
    "A1R": {"amygdala": 16.0, "thalamus": 18.0, "cerebellum": 20.0,
            "brainstem": 12.0, "spinal_cord": 14.0,
            "somatosensory_cortex": 16.0, "cingulate_cortex": 16.0,
            "nucleus_accumbens": 10.0, "septum": 12.0,
            "insular_cortex": 14.0, "locus_coeruleus": 10.0,
            "hypothalamus": 10.0, "vta": 8.0, "substantia_nigra": 8.0,
            "raphe": 8.0, "globus_pallidus": 8.0},
    "A2B": {"brainstem": 4.0, "hypothalamus": 3.0},
    "A3": {"hippocampus": 3.0, "thalamus": 3.0},
    "MOR": {"amygdala": 16.0, "thalamus": 14.0, "hippocampus": 8.0,
            "cingulate_cortex": 10.0, "locus_coeruleus": 18.0,
            "ventral_pallidum": 12.0, "septum": 8.0, "bnst": 8.0,
            "insular_cortex": 10.0, "substantia_nigra": 8.0},
    "KOR": {"ventral_pallidum": 10.0, "amygdala": 10.0, "bnst": 12.0,
            "brainstem": 8.0, "prefrontal_cortex": 6.0,
            "cingulate_cortex": 6.0, "vta": 8.0, "lateral_habenula": 6.0},
    "DOR": {"amygdala": 8.0, "hippocampus": 8.0, "cingulate_cortex": 8.0,
            "somatosensory_cortex": 8.0, "nucleus_accumbens": 8.0,
            "ventral_pallidum": 6.0},
    "NMDA": {"amygdala": 28.0, "cingulate_cortex": 30.0,
             "somatosensory_cortex": 30.0, "nucleus_accumbens": 24.0,
             "thalamus": 20.0, "cerebellum": 20.0, "spinal_cord": 24.0,
             "lateral_habenula": 20.0, "subthalamic_nucleus": 24.0,
             "substantia_nigra": 18.0, "globus_pallidus": 18.0, "vta": 18.0,
             "septum": 20.0, "insular_cortex": 26.0, "brainstem": 16.0,
             "entopeduncular_nucleus": 18.0, "ventral_pallidum": 18.0,
             "hypothalamus": 16.0, "bnst": 18.0, "raphe": 14.0,
             "locus_coeruleus": 14.0},
    "mGluR5": {"nucleus_accumbens": 22.0, "amygdala": 18.0,
               "cingulate_cortex": 18.0, "somatosensory_cortex": 18.0,
               "lateral_habenula": 12.0, "septum": 14.0,
               "insular_cortex": 16.0},
    "GABAA_BZ": {"amygdala": 24.0, "dorsal_striatum": 14.0,
                 "nucleus_accumbens": 16.0, "globus_pallidus": 18.0,
                 "substantia_nigra": 20.0, "spinal_cord": 20.0,
                 "brainstem": 16.0, "hypothalamus": 14.0, "septum": 18.0,
                 "bnst": 16.0, "lateral_habenula": 14.0,
                 "entopeduncular_nucleus": 18.0,
                 "subthalamic_nucleus": 16.0, "vta": 16.0, "raphe": 14.0,
                 "locus_coeruleus": 14.0, "ventral_pallidum": 16.0,
                 "cingulate_cortex": 28.0, "somatosensory_cortex": 28.0,
                 "insular_cortex": 26.0},
    "nAChR_a4b2": {"dorsal_striatum": 8.0, "substantia_nigra": 10.0,
                   "locus_coeruleus": 8.0, "cingulate_cortex": 10.0,
                   "somatosensory_cortex": 8.0, "hippocampus": 6.0,
                   "amygdala": 6.0, "raphe": 6.0, "nucleus_accumbens": 6.0},
    "nAChR_a7": {"cingulate_cortex": 10.0, "somatosensory_cortex": 8.0,
                 "amygdala": 8.0, "hypothalamus": 6.0,
                 "nucleus_accumbens": 6.0},
    "CB1": {"nucleus_accumbens": 26.0, "amygdala": 24.0,
            "globus_pallidus": 28.0, "substantia_nigra": 26.0,
            "entopeduncular_nucleus": 24.0, "cingulate_cortex": 20.0,
            "somatosensory_cortex": 18.0, "hypothalamus": 14.0,
            "brainstem": 10.0, "spinal_cord": 12.0, "ventral_pallidum": 20.0,
            "insular_cortex": 18.0, "septum": 16.0, "vta": 12.0},
    "OX1": {"vta": 8.0, "raphe": 8.0, "bnst": 6.0, "amygdala": 6.0,
            "prefrontal_cortex": 6.0, "dorsal_striatum": 2.0},
    "OX2": {"vta": 8.0, "raphe": 8.0, "locus_coeruleus": 6.0,
            "amygdala": 6.0, "cingulate_cortex": 5.0},
    "SIGMA1": {"hippocampus": 12.0, "cingulate_cortex": 12.0,
               "amygdala": 10.0, "hypothalamus": 10.0,
               "dorsal_striatum": 10.0, "spinal_cord": 10.0},
    "MAO_A": {"hypothalamus": 18.0, "dorsal_striatum": 16.0,
              "amygdala": 14.0, "nucleus_accumbens": 14.0, "raphe": 20.0,
              "locus_coeruleus": 20.0, "hippocampus": 14.0,
              "cingulate_cortex": 14.0},
    "MAO_B": {"hippocampus": 16.0, "brainstem": 18.0, "amygdala": 14.0,
              "nucleus_accumbens": 18.0, "cingulate_cortex": 14.0,
              "hypothalamus": 16.0, "raphe": 16.0},
    "COMT": {"dorsal_striatum": 14.0, "hippocampus": 12.0,
             "nucleus_accumbens": 12.0, "cingulate_cortex": 16.0},
    "ACHE": {"nucleus_accumbens": 30.0, "cingulate_cortex": 18.0,
             "hippocampus": 20.0, "spinal_cord": 24.0, "brainstem": 20.0,
             "somatosensory_cortex": 18.0, "thalamus": 16.0,
             "amygdala": 14.0},
    "Cav1.2": {"cingulate_cortex": 10.0, "hippocampus": 12.0,
               "somatosensory_cortex": 10.0, "thalamus": 8.0,
               "nucleus_accumbens": 8.0},
}

#: Entries completing the wiring of the population catalogue.  Kept separate so
#: that it is clear which densities exist because a population needs them.
COMPLETION_DENSITIES: dict[str, dict[str, float]] = {
    "5HT1A": {"motor_cortex": 8.0},
    "5HT2A": {"hypothalamus": 8.0, "substantia_nigra": 6.0},
    "A1A": {"hippocampus": 6.0, "motor_cortex": 6.0, "raphe": 8.0},
    "A1R": {"entopeduncular_nucleus": 8.0, "lateral_habenula": 10.0},
    "A2A": {"hypothalamus": 6.0},
    "A2A_adr": {"motor_cortex": 8.0},
    "B1": {"motor_cortex": 4.0},
    "B2": {"heart": 10.0, "spleen": 8.0},
    "CB1": {"bnst": 16.0, "motor_cortex": 20.0},
    "D1": {"retina": 8.0, "substantia_nigra": 4.0},
    "D2": {"gut": 4.0, "lateral_habenula": 3.0, "motor_cortex": 5.0},
    "D3": {"substantia_nigra": 4.0, "vta": 5.0},
    "DOR": {"gut": 8.0},
    "H1": {"motor_cortex": 8.0},
    "M1": {"motor_cortex": 18.0},
    "M3": {"stomach": 20.0},
    "MAO_A": {"kidney": 25.0, "spleen": 15.0},
    "MOR": {"hypothalamus": 12.0},
    "mGluR5": {"bnst": 14.0, "motor_cortex": 18.0},
}


#: Whether a ligand-gated or voltage-gated channel is excitatory or inhibitory
#: at the cell level.  Combined with the sign of the ligand's modulation, this
#: determines the direction of the effect on excitability: potentiating an
#: inhibitory channel and blocking an excitatory one both reduce it, which is
#: why a benzodiazepine and an NMDA antagonist can look alike behaviourally
#: while acting on opposite proteins.
CHANNEL_POLARITY: dict[str, float] = {
    "NMDA": 1.0,
    "GABAA_BZ": -1.0,
    "nAChR_a4b2": 1.0,
    "nAChR_a7": 1.0,
    "5HT3": 1.0,
    "Cav1.2": 1.0,
    "Nav1.5": 1.0,
    "hERG": -1.0,
    "SIGMA1": 0.3,
}
