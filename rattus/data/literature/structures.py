"""Structures for the corpus compounds, so the twin can actually dose them.

The scorecard needs a SMILES string for every compound it is going to score,
and it must get it from the same place a never-tested molecule would come
from: the structure, not a name lookup into the pharmacology.  So this module
holds only structures.  Nothing about what a compound does.

``EXTRA_STRUCTURES`` covers the corpus compounds that have in vivo data but no
row in the binding reference tables, which is the normal situation for a
compound included for its physiology (atenolol, ibuprofen, gabapentin) rather
than for its receptor profile.  Those compounds are the most useful ones in
the corpus for exactly that reason: the model has to reach them through
predicted pharmacology with no affinity prior to lean on.

``UNSTRUCTURED`` lists corpus compounds that have no molecular graph the
platform can process.  Lithium is the clear case: the active species is an
ion with no organic skeleton, so descriptor and fingerprint machinery built
for small organic molecules has nothing to work on.  The scorecard reports
those endpoints as out of scope rather than scoring them, because a model
that cannot represent the intervention cannot be credited or blamed for the
result.
"""

from __future__ import annotations

from ..reference import AFFINITY_PRIOR

EXTRA_STRUCTURES: dict[str, str] = {
    # stimulants and releasers
    "methamphetamine": "CNC(C)Cc1ccccc1",
    "phentermine": "CC(C)(N)Cc1ccccc1",
    "fenfluramine": "CCNC(C)Cc1cccc(C(F)(F)F)c1",
    "MDMA": "CC(NC)Cc1ccc2OCOc2c1",
    "modafinil": "NC(=O)CS(=O)C(c1ccccc1)c1ccccc1",
    "nomifensine": "CN1Cc2c(N)cccc2C(c2ccccc2)C1",
    # serotonergic agonists and antagonists
    "DOI": "CC(N)Cc1cc(OC)c(I)cc1OC",
    "LSD": "CCN(CC)C(=O)C1C=C2c3cccc4[nH]cc(c34)CC2N(C)C1",
    "psilocin": "CN(C)CCc1c[nH]c2cccc(O)c12",
    "WAY-100635": "COc1ccccc1N1CCN(CCN(C(=O)C2CCCCC2)c2ccccn2)CC1",
    # dopaminergic
    "SKF-38393": "Oc1cc2c(cc1O)C(c1ccccc1)CNCC2",
    "eticlopride": "CCN1CCCC1CNC(=O)c1c(OC)c(Cl)cc(CC)c1O",
    "L-DOPA": "NC(Cc1ccc(O)c(O)c1)C(=O)O",
    # glutamatergic
    "MK-801": "CC12c3ccccc3CC(c3ccccc31)N2",
    # opioids and analgesics
    "tramadol": "COc1cccc(C2(O)CCCCC2CN(C)C)c1",
    "U-50488": "CN(C)C1CCCCC1N(Cc1ccccc1)C(=O)Cc1ccc(Cl)cc1Cl",
    "loperamide": "CN(C)C(=O)C(c1ccccc1)(c1ccccc1)CCN1CCC(O)(c2ccc(Cl)cc2)CC1",
    "ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "indomethacin": "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "gabapentin": "NCC1(CC(=O)O)CCCCC1",
    "pregabalin": "CC(C)CC(CN)CC(=O)O",
    "duloxetine": "CNCCC(Oc1cccc2ccccc12)c1cccs1",
    # sedatives and anticonvulsants
    "alprazolam": "Cc1nnc2n1-c1ccc(Cl)cc1C(c1ccccc1)=NC2",
    "pentobarbital": "CCCC(C)C1(CC)C(=O)NC(=O)NC1=O",
    "valproate": "CCCC(CCC)C(=O)O",
    # peripheral and negative controls
    "atenolol": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
    "dofetilide": "CN(CCOc1ccc(NS(C)(=O)=O)cc1)CCc1ccc(NS(C)(=O)=O)cc1",
    "venlafaxine": "COc1ccc(C(CN(C)C)C2(O)CCCCC2)cc1",
    "harmaline": "CC1=NCCc2c1[nH]c1cc(OC)ccc21",
    "THC": "CCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)=CC21",
}

#: Corpus compounds with no processable molecular graph, and why.
UNSTRUCTURED: dict[str, str] = {
    "lithium": "the active species is a monatomic cation; the descriptor and "
               "fingerprint machinery is defined for small organic molecules "
               "and has no graph to work on",
    "vehicle": "the control condition, not a compound",
}


def structures() -> dict[str, str]:
    """Name -> SMILES for every corpus compound that has a structure.

    Binding-table structures win over the extras when both exist, so that the
    structure used to predict pharmacology is the same one the affinity prior
    was keyed to and a mismatch cannot appear between them.
    """
    out = dict(EXTRA_STRUCTURES)
    for name, rec in AFFINITY_PRIOR.items():
        smiles = rec.get("smiles")
        if smiles:
            out[name] = smiles
    return out


STRUCTURES = structures()
